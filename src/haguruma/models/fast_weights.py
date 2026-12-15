"""M3 Fast Weights (W_fast) local plasticity module (T-M3-01).

Implements Constitution INV-4 (Cockpit Protection & Two-Stage Plasticity) and
RISK-02 defense for SyncCTMModel / RecurrentCoreModel without mutating a single
parameter or source line of the frozen base core:

  - Base core weights remain strictly frozen (requires_grad=False).
  - ``FastWeightAdapter``: thin rank-r low-rank operator ``W_fast = alpha * (A @ B)``
    with asymmetric zero-init (A = 0, B = scaled orthonormal basis), guaranteeing
    bit-exact equivalence to the base model before any surprise occurs while
    yielding non-zero gradients on A from update step 1.
  - ``DualFastWeightAdapter``: two-scale local plasticity proven on SyncCTMModel:
      1. ``core`` (default rank=2, [ANS]-scoped via ``DeltaWHook``, ||W_core||_F <= 0.30):
         gently bends the continuous latent trajectory ``(a_t -> z_t -> S_t)`` without
         causing recurrent parity oscillation across adaptive-halting ticks.
      2. ``readout`` (default rank=2, residual linear map ``h_out + W_out(h_out)``
         before frozen ``model.coda``, ||W_out||_F <= 2.0): executes a single-shot,
         tick-count-invariant rule operator cleanly in synchrony-readout space.
    Total trainable parameters: only 1,024 (0.19% of the 533,416-param SyncCTMModel).
  - Exact O(D * r^2) Frobenius norm sphere projection enforces ||W_fast||_F <= max_norm
    after every update step to prevent tanh saturation and catastrophic forgetting.
  - Exposes ``as_low_rank_pair()`` / ``as_low_rank_pairs()`` and
    ``compute_delta_w_geometry()`` for direct hand-off to M4 GearSmith
    (Hypernetwork / sleep distillation) and Platonic weight-space geometry analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class FastWeightsConfig:
    """Immutable configuration for a single rank-r FastWeightAdapter."""

    d_model: int = 128
    rank: int = 2
    alpha: float = 1.0
    max_norm: float = 0.30
    decay: float = 0.98
    init_b_scale: float | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.rank < 1 or self.rank > self.d_model:
            raise ValueError(f"rank must satisfy 1 <= rank <= d_model, got {self.rank}")
        if self.alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.max_norm <= 0.0:
            raise ValueError(f"max_norm must be > 0, got {self.max_norm}")
        if not (0.0 < self.decay <= 1.0):
            raise ValueError(f"decay must lie in (0, 1], got {self.decay}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FastWeightsConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class FastWeightAdapter(nn.Module):
    """Thin low-rank Fast Weights module compatible with ``DeltaWHook``.

    Computes ``delta_h(u) = alpha * ((u @ B^T) @ A^T)`` where ``A`` has shape
    ``(d_model, rank)`` and ``B`` has shape ``(rank, d_model)``.
    """

    def __init__(self, config: FastWeightsConfig | None = None) -> None:
        super().__init__()
        self.config = config or FastWeightsConfig()
        self.d_model = int(self.config.d_model)
        self.rank = int(self.config.rank)
        self.alpha = float(self.config.alpha)
        self.max_norm = float(self.config.max_norm)
        self.decay = float(self.config.decay)

        self.A = nn.Parameter(torch.zeros(self.d_model, self.rank))
        self.B = nn.Parameter(torch.empty(self.rank, self.d_model))
        self._update_count: int = 0
        self.reset(seed=self.config.seed)

    @property
    def update_count(self) -> int:
        return self._update_count

    def reset(self, seed: int | None = None) -> None:
        """Reset W_fast to exact zero delta (A=0, B=scaled orthonormal basis)."""
        use_seed = self.config.seed if seed is None else int(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(use_seed)

        # Deterministic orthonormal basis in R^{rank x d_model} via QR on CPU
        raw = torch.randn((self.d_model, self.rank), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw, mode="reduced")  # (d_model, rank)
        b_scale = (
            float(self.config.init_b_scale)
            if self.config.init_b_scale is not None
            else 1.0 / math.sqrt(float(self.rank))
        )
        b_init = (q.transpose(0, 1) * b_scale).to(device=self.B.device, dtype=self.B.dtype)

        with torch.no_grad():
            self.A.zero_()
            self.B.copy_(b_init)
        self._update_count = 0

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Apply parallel low-rank delta to activation ``u (..., D)``."""
        mid = F.linear(u, self.B)
        out = F.linear(mid, self.A)
        if self.alpha != 1.0:
            out = out * self.alpha
        return out

    def make_ans_hook(
        self,
        attention_mask: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Build a ``DeltaWHook`` callable scoped to the [ANS] (last valid) token slot.

        Restricting core Delta-W to the readout [ANS] position prevents memorizing
        arbitrary prompt tokens while still steering the recurrent thought trajectory.
        """
        if attention_mask is not None:
            last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        else:
            last_idx = None

        def _hook(u: torch.Tensor) -> torch.Tensor:
            if u.ndim == 2:
                return self.forward(u)
            out_u = torch.zeros_like(u)
            if last_idx is not None and last_idx.numel() == u.size(0):
                b_idx = torch.arange(u.size(0), device=u.device)
                idx = last_idx.to(device=u.device)
                out_u[b_idx, idx] = self.forward(u[b_idx, idx])
            else:
                out_u[:, -1] = self.forward(u[:, -1])
            return out_u

        return _hook

    def as_low_rank_pair(self, *, detach: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(A_eff, B_eff)`` matching the 2D ``DeltaWHook`` & M4 GearSmith contract."""
        if detach:
            a_eff = self.A.detach().clone() * self.alpha
            b_eff = self.B.detach().clone()
            return a_eff, b_eff
        return self.A * self.alpha, self.B

    def effective_matrix(self) -> torch.Tensor:
        """Materialize ``W_eff = alpha * (A @ B)`` of shape ``(D, D)`` for diagnostics."""
        return (self.A @ self.B) * self.alpha

    def effective_frobenius_norm(self) -> torch.Tensor:
        """Compute exact ``||alpha * A @ B||_F`` in O(D * r^2) without forming D x D."""
        ata = self.A.transpose(0, 1) @ self.A  # (r, r)
        bbt = self.B @ self.B.transpose(0, 1)  # (r, r)
        sq_norm = (ata * bbt).sum().clamp(min=0.0)
        return torch.sqrt(sq_norm) * abs(self.alpha)

    def norm_value(self) -> float:
        """Return scalar Python float of exact ``||W_fast||_F``."""
        with torch.no_grad():
            return float(self.effective_frobenius_norm().item())

    def apply_decay(self, decay: float | None = None) -> float:
        """Scale ``W_eff`` by ``decay`` (applied to A so B's basis stays well-conditioned)."""
        d = self.decay if decay is None else float(decay)
        if not (0.0 < d <= 1.0):
            raise ValueError(f"decay must lie in (0, 1], got {d}")
        with torch.no_grad():
            self.A.mul_(d)
            return float(self.effective_frobenius_norm().item())

    def project_norm(self, max_norm: float | None = None) -> float:
        """Project ``W_eff`` onto the Frobenius ball ``||W_eff||_F <= max_norm`` (RISK-02)."""
        limit = self.max_norm if max_norm is None else float(max_norm)
        if limit <= 0.0:
            raise ValueError(f"max_norm must be > 0, got {limit}")
        with torch.no_grad():
            cur_norm = float(self.effective_frobenius_norm().item())
            if cur_norm > limit and cur_norm > 1e-12:
                ratio = limit / cur_norm
                factor = math.sqrt(ratio)
                self.A.mul_(factor)
                self.B.mul_(factor)
                cur_norm = float(self.effective_frobenius_norm().item())
            return cur_norm

    def snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Capture detached parameter snapshot for trust-region regularization or rollback."""
        return self.A.detach().clone(), self.B.detach().clone()

    def restore(self, snap: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Restore parameters from a snapshot."""
        a_snap, b_snap = snap
        with torch.no_grad():
            self.A.copy_(a_snap.to(device=self.A.device, dtype=self.A.dtype))
            self.B.copy_(b_snap.to(device=self.B.device, dtype=self.B.dtype))

    def mark_updated(self, n_steps: int = 1) -> None:
        self._update_count += int(n_steps)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class DualFastWeightsConfig:
    """Two-scale Fast Weights configuration (core trajectory + readout operator)."""

    d_model: int = 128
    core_rank: int = 2
    readout_rank: int = 2
    core_max_norm: float = 0.30
    readout_max_norm: float = 2.0
    core_alpha: float = 1.0
    readout_alpha: float = 1.0
    decay: float = 0.98
    ans_only_core: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.core_rank < 1 or self.core_rank > self.d_model:
            raise ValueError(f"core_rank must satisfy 1 <= core_rank <= d_model, got {self.core_rank}")
        if self.readout_rank < 1 or self.readout_rank > self.d_model:
            raise ValueError(
                f"readout_rank must satisfy 1 <= readout_rank <= d_model, got {self.readout_rank}"
            )
        if self.core_max_norm <= 0.0 or self.readout_max_norm <= 0.0:
            raise ValueError("core_max_norm and readout_max_norm must be > 0")
        if not (0.0 < self.decay <= 1.0):
            raise ValueError(f"decay must lie in (0, 1], got {self.decay}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DualFastWeightsConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class DualFastWeightAdapter(nn.Module):
    """Two-scale local plasticity adapter combining ``W_fast_core`` and ``W_fast_readout``.

    - ``core`` plugs into ``SyncCTMModel(..., delta_w=adapter.core_hook(mask))`` to gently
      bend the recurrent continuous thought trajectory ``(a_t -> z_t -> S_t)``.
    - ``readout`` adds a linear homogeneous low-rank delta ``h_out + W_out(h_out)`` right
      before the frozen ``model.coda`` without introducing recurrent tick parity oscillation.
    """

    def __init__(self, config: DualFastWeightsConfig | None = None) -> None:
        super().__init__()
        self.config = config or DualFastWeightsConfig()
        self.d_model = int(self.config.d_model)
        self.core = FastWeightAdapter(
            FastWeightsConfig(
                d_model=self.config.d_model,
                rank=self.config.core_rank,
                alpha=self.config.core_alpha,
                max_norm=self.config.core_max_norm,
                decay=self.config.decay,
                seed=self.config.seed,
            )
        )
        self.readout = FastWeightAdapter(
            FastWeightsConfig(
                d_model=self.config.d_model,
                rank=self.config.readout_rank,
                alpha=self.config.readout_alpha,
                max_norm=self.config.readout_max_norm,
                decay=self.config.decay,
                seed=self.config.seed + 95,
            )
        )

    @property
    def update_count(self) -> int:
        return max(self.core.update_count, self.readout.update_count)

    def reset(self, seed: int | None = None) -> None:
        """Reset both core and readout W_fast to exact zero delta."""
        base_seed = self.config.seed if seed is None else int(seed)
        self.core.reset(seed=base_seed)
        self.readout.reset(seed=base_seed + 95)

    def core_hook(
        self,
        attention_mask: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return ``DeltaWHook`` callable for ``SyncCTMModel.forward(..., delta_w=...)``."""
        if self.config.ans_only_core:
            return self.core.make_ans_hook(attention_mask)
        return self.core

    def apply_readout(self, h_out: torch.Tensor) -> torch.Tensor:
        """Apply residual low-rank readout transform ``h_out + W_fast_readout(h_out)``."""
        return h_out + self.readout(h_out)

    def core_norm(self) -> float:
        return self.core.norm_value()

    def readout_norm(self) -> float:
        return self.readout.norm_value()

    def norm_value(self) -> float:
        """Return combined Frobenius norm ``sqrt(||W_core||_F^2 + ||W_out||_F^2)``."""
        c = self.core.norm_value()
        r = self.readout.norm_value()
        return math.sqrt(c * c + r * r)

    def max_total_norm(self) -> float:
        c = self.core.max_norm
        r = self.readout.max_norm
        return math.sqrt(c * c + r * r)

    def apply_decay(self, decay: float | None = None) -> float:
        self.core.apply_decay(decay)
        self.readout.apply_decay(decay)
        return self.norm_value()

    def project_norm(self) -> tuple[float, float]:
        """Project core and readout adapters onto their respective Frobenius balls (RISK-02)."""
        c_norm = self.core.project_norm()
        r_norm = self.readout.project_norm()
        return c_norm, r_norm

    def mark_updated(self, n_steps: int = 1) -> None:
        self.core.mark_updated(n_steps)
        self.readout.mark_updated(n_steps)

    def snapshot(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        return self.core.snapshot(), self.readout.snapshot()

    def restore(
        self,
        snap: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.core.restore(snap[0])
        self.readout.restore(snap[1])

    def as_low_rank_pairs(
        self, *, detach: bool = True
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Export M4 GearSmith-compatible low-rank pairs for both core and readout."""
        return {
            "core": self.core.as_low_rank_pair(detach=detach),
            "readout": self.readout.as_low_rank_pair(detach=detach),
        }

    def combined_effective_matrix(self) -> torch.Tensor:
        """Stack ``[W_core; W_readout]`` of shape ``(2*D, D)`` for geometric comparison."""
        return torch.cat([self.core.effective_matrix(), self.readout.effective_matrix()], dim=0)

    def count_parameters(self, trainable_only: bool = True) -> int:
        return self.core.count_parameters(trainable_only) + self.readout.count_parameters(
            trainable_only
        )


def freeze_model_parameters(model: nn.Module) -> None:
    """Enforce INV-4: freeze every parameter of the base model and switch to eval mode."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)


def model_weights_sha256(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of all base model parameters (INV-4 audit)."""
    hasher = hashlib.sha256()
    with torch.no_grad():
        for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            hasher.update(name.encode("utf-8"))
            arr = param.detach().to(device="cpu").contiguous().numpy()
            hasher.update(str(arr.shape).encode("utf-8"))
            hasher.update(str(arr.dtype).encode("utf-8"))
            hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _materialize_delta_tensor(
    val: torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    if isinstance(val, Mapping):
        parts = [
            (pair[0].detach().float() @ pair[1].detach().float()).cpu()
            for _, pair in sorted(val.items(), key=lambda kv: kv[0])
        ]
        return torch.cat(parts, dim=0)
    if isinstance(val, tuple):
        return (val[0].detach().float() @ val[1].detach().float()).cpu()
    return val.detach().float().cpu()


def compute_delta_w_geometry(
    named_deltas: Mapping[
        str,
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    ],
) -> dict[str, Any]:
    """Analyze geometric structure of converged W_fast operators across rule mutations.

    Bridges M3 online adaptation to M4 GearSmith (Hypernetwork / Weight Diffusion)
    and future Platonic weight-space representation analysis:
      - Exact Frobenius norms
      - Spectral effective rank: exp(H(sigma / sum(sigma)))
      - Pairwise Frobenius cosine similarity across rule mutations
    """
    names = list(named_deltas.keys())
    mats: dict[str, torch.Tensor] = {}
    frob_norms: dict[str, float] = {}
    eff_ranks: dict[str, float] = {}
    top_singular: dict[str, float] = {}

    with torch.no_grad():
        for name in names:
            mat = _materialize_delta_tensor(named_deltas[name])
            mats[name] = mat
            fnorm = float(torch.linalg.norm(mat, ord="fro").item())
            frob_norms[name] = round(fnorm, 6)
            if fnorm <= 1e-12:
                eff_ranks[name] = 0.0
                top_singular[name] = 0.0
            else:
                sv = torch.linalg.svdvals(mat)
                sv_pos = sv[sv > 1e-10]
                top_singular[name] = (
                    round(float(sv_pos[0].item()), 6) if sv_pos.numel() else 0.0
                )
                if sv_pos.numel() == 0:
                    eff_ranks[name] = 0.0
                else:
                    p = sv_pos / sv_pos.sum().clamp(min=1e-12)
                    ent = float((-(p * torch.log(p.clamp(min=1e-12))).sum()).item())
                    eff_ranks[name] = round(float(math.exp(ent)), 4)

        cos_matrix: dict[str, dict[str, float]] = {}
        off_diag_abs: list[float] = []
        for ni in names:
            cos_matrix[ni] = {}
            vi = mats[ni].reshape(-1)
            ni_norm = float(torch.linalg.norm(vi).item())
            for nj in names:
                vj = mats[nj].reshape(-1)
                nj_norm = float(torch.linalg.norm(vj).item())
                if ni_norm <= 1e-12 or nj_norm <= 1e-12:
                    c = 0.0
                else:
                    c = float(torch.dot(vi, vj).item() / (ni_norm * nj_norm))
                cos_matrix[ni][nj] = round(c, 4)
                if ni != nj:
                    off_diag_abs.append(abs(c))

    return {
        "rules": names,
        "frobenius_norms": frob_norms,
        "top_singular_values": top_singular,
        "effective_ranks": eff_ranks,
        "pairwise_cosine_similarity": cos_matrix,
        "mean_abs_offdiag_cosine": round(
            sum(off_diag_abs) / len(off_diag_abs), 4
        )
        if off_diag_abs
        else 0.0,
    }
