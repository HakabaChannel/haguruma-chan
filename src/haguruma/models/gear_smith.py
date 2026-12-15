"""M4 GearSmith Hypernetwork — One-Shot ΔW Forging & GearBank Synthesis (T-M4-01).

Implements the Stage 1 M4 Hypernetwork ("歯車鍛冶屋") strictly within the CPU-first
micro-model budget (INV-1, ~100k params) and cockpit protection contract (INV-4 / RISK-02):

  1. ``ContextEncoder`` (Input Contract):
     Encodes a variable-length set of rule-blind probe observations
     ``(z_task, signed prediction error, sign-invariant error magnitude, reality-wall stats)``
     into a fixed context vector ``z_ctx in R^{B x d_ctx}`` using permutation-invariant
     surprise-weighted pooling and a low-dimensional task-domain bottleneck (preventing
     overfitting to individual probe questions). Never receives rule name labels.
     Also includes a zero-surprise structural safety gate: when all probes report
     zero surprise (standard world), the gate closes smoothly to 0 so ``||ΔW|| == 0``
     is structurally guaranteed on unseen standard tasks (INV-4).

  2. ``GearBank`` x ``GearRouter`` (Unified Continuous / Sparse / Binary Synthesis):
     Maintains ``K`` learnable rank-1 dual basis gears
     ``{(u_k^core, v_k^core), (u_k^out, v_k^out)}_{k=1}^K``.
     Given ``z_ctx``, ``GearRouter`` predicts synthesis codes ``c in R^{B x K}`` and
     smooth layer scales. Switching ``code_mode`` between:
       - ``"continuous"`` (M4 main path: smooth gated Hypernetwork)
       - ``"sparse_topk"`` (top-k active gear selection)
       - ``"binary_ste"`` (straight-through discrete {-1, 0, +1} or {0, 1} gear codes)
     requires zero structural modification.

  3. ``ForgedGear`` (Output Contract):
     Bundles ``core_pair = (A_core, B_core)``, ``readout_pair = (A_out, B_out)``,
     ``gear_codes``, and exact Frobenius ``norms`` guaranteed within RISK-02 bounds
     (``||W_core||_F <= core_max_norm``, ``||W_out||_F <= readout_max_norm``) via
     differentiable O(D * K^2) sphere projection. Plugs directly into
     ``SyncCTMModel(..., delta_w=forged.core_hook(mask))`` and composes additively
     with awake ``DualFastWeightAdapter`` (``W_fast``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.env.gearlang import SCHEMA_VERSION, TaskType, VOCAB_SIZE

CodeMode = Literal["continuous", "sparse_topk", "binary_ste"]
BinaryMode = Literal["signed", "unsigned"]
CoreApplyMode = Literal["ans_only", "all_tokens"]

# Canonical reality-wall error codes mapped to a fixed 6-slot one-hot layout.
_ERROR_CODE_SLOTS: tuple[str | None, ...] = (
    None,
    "SYNTAX_ERR",
    "LOGIC_CONTRADICTION",
    "WALL_COLLISION",
    "WRONG_STATE",
    "OTHER",
)
WALL_STATS_DIM: int = 12  # [ok, surprise, certainty, is_logic, is_code, norm_tick] + 6 error slots
_SURPRISE_STAT_OFFSET: int = 1  # index of ``surprise`` inside wall_stats


def _encode_error_code_onehot(error_code: str | None) -> list[float]:
    vec = [0.0] * len(_ERROR_CODE_SLOTS)
    if error_code is None:
        vec[0] = 1.0
    elif error_code == "SYNTAX_ERR":
        vec[1] = 1.0
    elif error_code == "LOGIC_CONTRADICTION":
        vec[2] = 1.0
    elif error_code == "WALL_COLLISION":
        vec[3] = 1.0
    elif error_code == "WRONG_STATE":
        vec[4] = 1.0
    else:
        vec[5] = 1.0
    return vec


def exact_low_rank_frobenius_norm(
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    *,
    eps: float = 0.0,
) -> torch.Tensor:
    """Compute exact ``||A @ B||_F`` in O(D * r^2) without forming D x D.

    Supports both 2D ``(D, r), (r, D)`` (returns scalar tensor) and
    3D ``(B, D, r), (B, r, D)`` (returns tensor of shape ``(B,)``).
    """
    if a_mat.ndim == 2 and b_mat.ndim == 2:
        ata = a_mat.transpose(0, 1) @ a_mat  # (r, r)
        bbt = b_mat @ b_mat.transpose(0, 1)  # (r, r)
        sq = (ata * bbt).sum().clamp(min=0.0)
        return torch.sqrt(sq + eps)
    if a_mat.ndim == 3 and b_mat.ndim == 3:
        ata = torch.bmm(a_mat.transpose(1, 2), a_mat)  # (B, r, r)
        bbt = torch.bmm(b_mat, b_mat.transpose(1, 2))  # (B, r, r)
        sq = (ata * bbt).sum(dim=(1, 2)).clamp(min=0.0)
        return torch.sqrt(sq + eps)
    raise ValueError(
        f"a_mat and b_mat must both be 2D or both 3D, got {a_mat.shape} and {b_mat.shape}"
    )


def apply_low_rank_pair(
    u: torch.Tensor,
    pair: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Apply ``(A, B)`` low-rank linear map to ``u`` (supports 2D/3D ``u`` and 2D/3D ``pair``)."""
    a_mat, b_mat = pair
    if a_mat.ndim == 2 and b_mat.ndim == 2:
        return F.linear(F.linear(u, b_mat), a_mat)
    if a_mat.ndim == 3 and b_mat.ndim == 3:
        if u.ndim == 3:
            mid = torch.bmm(u, b_mat.transpose(1, 2))
            return torch.bmm(mid, a_mat.transpose(1, 2))
        if u.ndim == 2:
            mid = torch.bmm(u.unsqueeze(1), b_mat.transpose(1, 2))
            return torch.bmm(mid, a_mat.transpose(1, 2)).squeeze(1)
        raise ValueError(f"Unsupported tensor rank u.ndim={u.ndim} for 3D low-rank pair")
    raise ValueError(f"Incompatible low-rank pair shapes: {a_mat.shape}, {b_mat.shape}")


@dataclass(frozen=True)
class GearSmithConfig:
    """Immutable configuration for the M4 GearSmith Hypernetwork."""

    schema_version: str = SCHEMA_VERSION
    d_model: int = 128
    d_ctx: int = 96
    n_gears: int = 16
    vocab_size: int = VOCAB_SIZE
    core_max_norm: float = 0.30
    readout_max_norm: float = 2.0
    ans_only_core: bool = True
    core_apply_mode: CoreApplyMode | None = None
    split_layer_heads: bool = False
    code_mode: CodeMode = "continuous"
    top_k: int = 4
    binary_mode: BinaryMode = "signed"
    binary_threshold: float = 0.08
    probe_hidden: int = 96
    router_hidden: int = 96
    task_bottleneck_dim: int = 16
    task_dropout: float = 0.20
    surprise_gate_scale: float = 0.15
    init_router_scale: float = 0.02
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model < 1 or self.d_ctx < 1:
            raise ValueError("d_model and d_ctx must be >= 1")
        if self.n_gears < 1 or self.n_gears > self.d_model:
            raise ValueError(
                f"n_gears must satisfy 1 <= n_gears <= d_model, got {self.n_gears}"
            )
        if self.vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {self.vocab_size}")
        if self.core_max_norm <= 0.0 or self.readout_max_norm <= 0.0:
            raise ValueError("core_max_norm and readout_max_norm must be > 0")
        if self.code_mode not in ("continuous", "sparse_topk", "binary_ste"):
            raise ValueError(f"Unsupported code_mode: {self.code_mode!r}")
        if self.top_k < 1 or self.top_k > self.n_gears:
            raise ValueError(f"top_k must satisfy 1 <= top_k <= n_gears, got {self.top_k}")
        if self.binary_mode not in ("signed", "unsigned"):
            raise ValueError(f"Unsupported binary_mode: {self.binary_mode!r}")
        if not (0.0 <= self.binary_threshold < 1.0):
            raise ValueError("binary_threshold must lie in [0, 1)")
        if self.core_apply_mode is not None:
            if self.core_apply_mode not in ("ans_only", "all_tokens"):
                raise ValueError(f"Unsupported core_apply_mode: {self.core_apply_mode!r}")
            object.__setattr__(self, "ans_only_core", self.core_apply_mode == "ans_only")
        else:
            object.__setattr__(
                self, "core_apply_mode", "ans_only" if self.ans_only_core else "all_tokens"
            )

    @property
    def probe_feature_dim(self) -> int:
        # Layout: [z_task (D), err_sig (V), err_abs (V), wall_stats (12)]
        return self.d_model + 2 * self.vocab_size + WALL_STATS_DIM

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GearSmithConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class ProbeObservation:
    """Single rule-blind probe experience fed to ``ContextEncoder``.

    Contains ZERO rule-name labels; relies strictly on base model representations
    and deterministic reality-wall feedback (INV-3).
    """

    z_task: torch.Tensor  # (D,)
    h_base: torch.Tensor  # (D,) kept for diagnostics; excluded from overfit-prone encoder input
    err_sig: torch.Tensor  # (V,) signed prediction residual / surprise direction
    wall_stats: torch.Tensor  # (WALL_STATS_DIM,)

    def to_feature_vector(self) -> torch.Tensor:
        """Pack into ``[z_task (D), err_sig (V), abs(err_sig) (V), wall_stats (12)]``.

        Including ``abs(err_sig)`` ensures symmetric rule inversions (e.g. T->F on probe 1
        and F->T on probe 2) reinforce rather than cancel out under set pooling.
        """
        err = self.err_sig.detach().float().reshape(-1)
        return torch.cat(
            [
                self.z_task.detach().float().reshape(-1),
                err,
                err.abs(),
                self.wall_stats.detach().float().reshape(-1),
            ],
            dim=0,
        )


def build_probe_observation(
    *,
    z_task: torch.Tensor,
    h_base: torch.Tensor,
    base_logits: torch.Tensor,
    task_type: TaskType,
    target_mask: Sequence[bool],
    ok: bool,
    surprise: float,
    certainty: float,
    halt_tick: int,
    error_code: str | None,
    max_ticks: int = 16,
    observed_target_ids: Sequence[int] | None = None,
    vocab_size: int = VOCAB_SIZE,
) -> ProbeObservation:
    """Construct a rule-blind ``ProbeObservation`` from base inference + reality wall.

    - When ``observed_target_ids`` is provided (``observation`` regime after an attempt),
      ``err_sig`` encodes the active-slot residual ``one_hot(y_obs) - softmax(logits_base)``
      gated by ``surprise > 0`` (zero residual when the reality wall reports ``ok``).
    - When ``observed_target_ids`` is ``None`` (pure ``surprise_only`` regime),
      ``err_sig`` never touches gold tokens and encodes ``-surprise * softmax(logits_base)``.
    """
    with torch.no_grad():
        logits_2d = base_logits.detach().float().cpu()
        if logits_2d.ndim == 3:
            logits_2d = logits_2d[0]
        probs = F.softmax(logits_2d, dim=-1)  # (L_OUT, V)

        active_slots = [i for i, active in enumerate(target_mask) if active]
        if not active_slots:
            active_slots = [0]

        err_sig = torch.zeros(vocab_size, dtype=torch.float32)
        s_val = float(surprise)
        if observed_target_ids is not None:
            if (not ok) or s_val > 0.0:
                for slot_idx in active_slots:
                    obs_id = int(observed_target_ids[slot_idx])
                    one_hot = torch.zeros(vocab_size, dtype=torch.float32)
                    if 0 <= obs_id < vocab_size:
                        one_hot[obs_id] = 1.0
                    err_sig += one_hot - probs[slot_idx]
                err_sig = err_sig / float(len(active_slots))
        else:
            # Pure surprise_only signal: repel confidently predicted wrong distribution
            if s_val > 0.0:
                mean_p = probs[active_slots].mean(dim=0)
                err_sig = -s_val * mean_p

        stats_list = [
            1.0 if ok else 0.0,
            s_val,
            float(certainty),
            1.0 if task_type == TaskType.LOGIC else 0.0,
            1.0 if task_type == TaskType.CODE else 0.0,
            min(1.0, float(halt_tick) / float(max(1, max_ticks))),
            *_encode_error_code_onehot(error_code),
        ]
        wall_stats = torch.tensor(stats_list, dtype=torch.float32)

        return ProbeObservation(
            z_task=z_task.detach().float().cpu().reshape(-1),
            h_base=h_base.detach().float().cpu().reshape(-1),
            err_sig=err_sig,
            wall_stats=wall_stats,
        )


def stack_probe_observations(
    probes: Sequence[ProbeObservation],
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Pack a sequence of ``ProbeObservation`` into ``(1, M, probe_dim)``."""
    if not probes:
        raise ValueError("probes must be non-empty")
    feats = torch.stack([p.to_feature_vector() for p in probes], dim=0)  # (M, F)
    return feats.unsqueeze(0).to(device=device)


@dataclass
class ForgedGear:
    """Output contract of ``GearSmith.forge(z_ctx)`` (dual low-rank ΔW + codes + norms).

    Directly compatible with ``SyncCTMModel(..., delta_w=forged.core_hook(mask))``
    and additive composition with M3 ``DualFastWeightAdapter`` (``W_fast``).
    """

    core_pair: tuple[torch.Tensor, torch.Tensor]
    readout_pair: tuple[torch.Tensor, torch.Tensor]
    gear_codes: torch.Tensor  # (B, K) or (K,)
    norms: dict[str, float]
    code_mode: CodeMode = "continuous"
    ans_only_core: bool = True
    core_codes: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def _pair_for_batch(
        self,
        pair: tuple[torch.Tensor, torch.Tensor],
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_mat, b_mat = pair
        if a_mat.ndim == 2:
            return a_mat, b_mat
        if a_mat.size(0) == 1 and batch_size > 1:
            return a_mat[0], b_mat[0]
        if a_mat.size(0) != batch_size:
            raise ValueError(
                f"ForgedGear batch size ({a_mat.size(0)}) != input batch size ({batch_size})"
            )
        return a_mat, b_mat

    def apply_core(self, u: torch.Tensor) -> torch.Tensor:
        """Apply forged core low-rank map ``ΔW_core(u)`` without modifying residual."""
        pair = self._pair_for_batch(self.core_pair, u.size(0))
        return apply_low_rank_pair(u, pair)

    def core_hook(
        self,
        attention_mask: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Build a ``DeltaWHook`` callable matching M3 ``DualFastWeightAdapter.core_hook``."""
        if not self.ans_only_core:
            def _all_tokens_hook(u: torch.Tensor) -> torch.Tensor:
                ac, bc = self._pair_for_batch(self.core_pair, u.size(0))
                if float(ac.detach().abs().max().item()) == 0.0 or float(bc.detach().abs().max().item()) == 0.0:
                    return torch.zeros_like(u)
                delta = apply_low_rank_pair(u, (ac, bc))
                if attention_mask is not None and delta.ndim == 3 and attention_mask.shape[:2] == delta.shape[:2]:
                    delta = delta * attention_mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                return delta

            return _all_tokens_hook

        last_idx = (
            (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
            if attention_mask is not None
            else None
        )

        def _hook(u: torch.Tensor) -> torch.Tensor:
            if u.ndim == 2:
                return self.apply_core(u)
            bsz = u.size(0)
            out_u = torch.zeros_like(u)
            if last_idx is not None and last_idx.numel() == bsz:
                b_idx = torch.arange(bsz, device=u.device)
                idx = last_idx.to(device=u.device)
                u_ans = u[b_idx, idx]  # (B, D)
                out_u[b_idx, idx] = self.apply_core(u_ans)
            else:
                out_u[:, -1] = self.apply_core(u[:, -1])
            return out_u

        return _hook

    def apply_readout_delta(self, h_out: torch.Tensor) -> torch.Tensor:
        """Return forged readout delta ``ΔW_out(h_out)`` (without the identity skip)."""
        pair = self._pair_for_batch(self.readout_pair, h_out.size(0))
        return apply_low_rank_pair(h_out, pair)

    def apply_readout(self, h_out: torch.Tensor) -> torch.Tensor:
        """Apply residual forged readout ``h_out + ΔW_out(h_out)`` before frozen Coda."""
        return h_out + self.apply_readout_delta(h_out)

    def effective_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize ``(W_core, W_readout)`` of shape ``(D, D)`` or ``(B, D, D)``."""
        ac, bc = self.core_pair
        ar, br = self.readout_pair
        if ac.ndim == 2:
            return ac @ bc, ar @ br
        return torch.bmm(ac, bc), torch.bmm(ar, br)

    def as_low_rank_pairs(
        self,
        *,
        detach: bool = True,
        batch_index: int = 0,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Export 2D ``{"core": (A, B), "readout": (A, B)}`` compatible with M3 diagnostics."""
        ac, bc = self.core_pair
        ar, br = self.readout_pair
        if ac.ndim == 3:
            ac, bc = ac[batch_index], bc[batch_index]
            ar, br = ar[batch_index], br[batch_index]
        if detach:
            return {
                "core": (ac.detach().clone(), bc.detach().clone()),
                "readout": (ar.detach().clone(), br.detach().clone()),
            }
        return {"core": (ac, bc), "readout": (ar, br)}

    def detach(self) -> "ForgedGear":
        """Return a detached inference-only copy."""
        return ForgedGear(
            core_pair=(self.core_pair[0].detach().clone(), self.core_pair[1].detach().clone()),
            readout_pair=(
                self.readout_pair[0].detach().clone(),
                self.readout_pair[1].detach().clone(),
            ),
            gear_codes=self.gear_codes.detach().clone(),
            norms=dict(self.norms),
            code_mode=self.code_mode,
            ans_only_core=self.ans_only_core,
            core_codes=(
                self.core_codes.detach().clone() if self.core_codes is not None else None
            ),
            metadata=dict(self.metadata),
        )

    def codes_list(self, batch_index: int = 0) -> list[float]:
        """Return rounded Python float list of ``gear_codes`` for JSON / HTML export."""
        c = self.gear_codes.detach().cpu()
        if c.ndim == 2:
            c = c[batch_index]
        return [round(float(v), 4) for v in c.tolist()]

    def core_codes_list(self, batch_index: int = 0) -> list[float]:
        """Return rounded Python float list of core synthesis codes."""
        src_c = self.core_codes if self.core_codes is not None else self.gear_codes
        c = src_c.detach().cpu()
        if c.ndim == 2:
            c = c[batch_index]
        return [round(float(v), 4) for v in c.tolist()]

    def layer_norms(self) -> dict[str, float]:
        """Return lightweight dict of ``core_norm``, ``readout_norm``, and ``total_norm``."""
        return {
            "core_norm": float(self.norms.get("core_norm", 0.0)),
            "readout_norm": float(self.norms.get("readout_norm", 0.0)),
            "total_norm": float(self.norms.get("total_norm", 0.0)),
        }

    def without_readout(self) -> "ForgedGear":
        """Return a differentiable view with ``readout_pair`` zeroed (IDEA-06 core-only replay)."""
        ar, br = self.readout_pair
        return ForgedGear(
            core_pair=self.core_pair,
            readout_pair=(torch.zeros_like(ar), torch.zeros_like(br)),
            gear_codes=self.gear_codes,
            norms={**self.norms, "readout_norm": 0.0, "total_norm": float(self.norms.get("core_norm", 0.0))},
            code_mode=self.code_mode,
            ans_only_core=self.ans_only_core,
            core_codes=self.core_codes,
            metadata=dict(self.metadata),
        )


class ContextEncoder(nn.Module):
    """Two-stream permutation-invariant probe encoder preventing single-item overfitting.

    Stream 1 (Primary): Reality-wall error signature ``[err_sig, abs(err_sig), wall_stats]``
    Stream 2 (Regularized Bottleneck): Task embedding ``z_task -> task_bottleneck_dim``
    """

    def __init__(self, config: GearSmithConfig) -> None:
        super().__init__()
        self.config = config
        self.probe_dim = config.probe_feature_dim
        self.d_model = config.d_model
        self.vocab_size = config.vocab_size
        self.d_ctx = config.d_ctx

        signal_dim = 2 * self.vocab_size + WALL_STATS_DIM
        self.signal_mlp = nn.Sequential(
            nn.LayerNorm(signal_dim),
            nn.Linear(signal_dim, config.probe_hidden),
            nn.SiLU(),
            nn.Linear(config.probe_hidden, config.probe_hidden),
        )
        self.task_bottleneck = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(config.task_dropout),
            nn.Linear(self.d_model, config.task_bottleneck_dim),
            nn.SiLU(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(config.probe_hidden + config.task_bottleneck_dim, self.d_ctx),
            nn.SiLU(),
            nn.Linear(self.d_ctx, self.d_ctx),
        )
        # Learnable surprise-aware attention pooling over variable-length probe sets
        self.pool_score = nn.Linear(self.d_ctx, 1)

        # Fallback path when m=0 (zero-probe pure z_task forging)
        self.task_only_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_ctx),
            nn.SiLU(),
            nn.Linear(self.d_ctx, self.d_ctx),
        )
        self.out_norm = nn.LayerNorm(self.d_ctx)

    def extract_surprise_gate(
        self,
        probe_features: torch.Tensor,
        probe_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute structural zero-surprise gate ``in [0, 1]`` of shape ``(B, 1)``.

        When every probe reports ``surprise == 0`` (standard world), this returns
        exact ``0.0``, preventing hallucinated gears on unseen standard tasks (INV-4).
        """
        feats = probe_features.unsqueeze(1) if probe_features.ndim == 2 else probe_features
        surp_idx = self.d_model + 2 * self.vocab_size + _SURPRISE_STAT_OFFSET
        surp = feats[..., surp_idx]  # (B, M)
        if probe_mask is not None:
            m = probe_mask.to(dtype=surp.dtype)
            mean_surp = (surp * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(
                min=1.0
            )
            max_surp = surp.masked_fill(~probe_mask.bool(), 0.0).max(dim=1, keepdim=True).values
        else:
            mean_surp = surp.mean(dim=1, keepdim=True)
            max_surp = surp.max(dim=1, keepdim=True).values
        eff_surp = 0.5 * (mean_surp + max_surp)
        scale = max(1e-4, float(self.config.surprise_gate_scale))
        return (eff_surp / scale).clamp(min=0.0, max=1.0)

    def forward(
        self,
        probe_features: torch.Tensor | None = None,
        *,
        probe_mask: torch.Tensor | None = None,
        z_task: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``probe_features (B, M, F)`` or ``(B, F)`` into ``z_ctx (B, d_ctx)``."""
        if probe_features is not None:
            if probe_features.ndim == 2:
                feats = probe_features.unsqueeze(1)  # (B, 1, F)
            elif probe_features.ndim == 3:
                feats = probe_features
            else:
                raise ValueError(
                    f"probe_features must be 2D or 3D, got shape {tuple(probe_features.shape)}"
                )
            if feats.size(-1) != self.probe_dim:
                raise ValueError(
                    f"probe_features last dim ({feats.size(-1)}) != expected ({self.probe_dim})"
                )

            z_t = feats[..., : self.d_model]
            sig = feats[..., self.d_model :]
            h_sig = self.signal_mlp(sig)
            h_task = self.task_bottleneck(z_t)
            h = self.fuse_proj(torch.cat([h_sig, h_task], dim=-1))  # (B, M, d_ctx)

            if feats.size(1) == 1:
                pooled = h[:, 0, :]
            else:
                # Pool with surprise-biased permutation-invariant attention
                surp_idx = self.d_model + 2 * self.vocab_size + _SURPRISE_STAT_OFFSET
                surp = feats[..., surp_idx]  # (B, M)
                scores = self.pool_score(h).squeeze(-1) + 2.0 * surp
                if probe_mask is not None:
                    scores = scores.masked_fill(~probe_mask.bool(), -1e9)
                weights = F.softmax(scores, dim=-1).unsqueeze(-1)
                pooled = (h * weights).sum(dim=1)
            return self.out_norm(pooled)

        if z_task is not None:
            if z_task.ndim == 1:
                z_task = z_task.unsqueeze(0)
            return self.out_norm(self.task_only_proj(z_task))

        raise ValueError("Either probe_features or z_task must be provided to ContextEncoder")


class GearBank(nn.Module):
    """Learnable bank of ``K`` dual rank-1 basis gears ``(core, readout)``.

    Synthesizes low-rank pairs ``(A, B)`` directly from synthesis codes ``c (B, K)``
    with exact O(D * K^2) differentiable RISK-02 Frobenius norm projection.
    """

    def __init__(self, config: GearSmithConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_gears = config.n_gears
        self.core_max_norm = float(config.core_max_norm)
        self.readout_max_norm = float(config.readout_max_norm)

        self.core_u = nn.Parameter(torch.empty(self.d_model, self.n_gears))
        self.core_v = nn.Parameter(torch.empty(self.n_gears, self.d_model))
        self.readout_u = nn.Parameter(torch.empty(self.d_model, self.n_gears))
        self.readout_v = nn.Parameter(torch.empty(self.n_gears, self.d_model))
        self.reset_parameters(seed=config.seed)

    def reset_parameters(self, seed: int | None = None) -> None:
        """Initialize basis gears as deterministic orthonormal directions."""
        use_seed = self.config.seed if seed is None else int(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(use_seed)

        def _orthonormal_pair(scale: float) -> tuple[torch.Tensor, torch.Tensor]:
            raw_u = torch.randn((self.d_model, self.n_gears), generator=gen, dtype=torch.float32)
            raw_v = torch.randn((self.d_model, self.n_gears), generator=gen, dtype=torch.float32)
            qu, _ = torch.linalg.qr(raw_u, mode="reduced")  # (D, K)
            qv, _ = torch.linalg.qr(raw_v, mode="reduced")  # (D, K)
            return qu * scale, qv.transpose(0, 1) * scale

        c_scale = math.sqrt(self.core_max_norm / max(1.0, math.sqrt(float(self.n_gears))))
        r_scale = math.sqrt(self.readout_max_norm / max(1.0, math.sqrt(float(self.n_gears))))
        cu, cv = _orthonormal_pair(c_scale)
        ru, rv = _orthonormal_pair(r_scale)

        with torch.no_grad():
            self.core_u.copy_(cu.to(device=self.core_u.device, dtype=self.core_u.dtype))
            self.core_v.copy_(cv.to(device=self.core_v.device, dtype=self.core_v.dtype))
            self.readout_u.copy_(ru.to(device=self.readout_u.device, dtype=self.readout_u.dtype))
            self.readout_v.copy_(rv.to(device=self.readout_v.device, dtype=self.readout_v.dtype))

    @staticmethod
    def _project_batch_pair(
        a_mat: torch.Tensor,
        b_mat: torch.Tensor,
        max_norm: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable Frobenius ball projection ``||A @ B||_F <= max_norm``."""
        norms = exact_low_rank_frobenius_norm(a_mat, b_mat, eps=1e-12)  # (B,)
        ratio = (max_norm / norms.clamp(min=1e-12)).clamp(max=1.0)
        a_proj = a_mat * ratio.view(-1, 1, 1)
        norms_after = exact_low_rank_frobenius_norm(a_proj, b_mat, eps=0.0)
        return a_proj, b_mat, norms_after

    def synthesize(
        self,
        gear_codes: torch.Tensor,
        core_scale: torch.Tensor,
        readout_scale: torch.Tensor,
        *,
        core_codes: torch.Tensor | None = None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Synthesize bounded ``(core_pair, readout_pair)`` from synthesis codes ``(B, K)``."""
        bsz = gear_codes.size(0)
        eff_core_codes = gear_codes if core_codes is None else core_codes
        c_core = eff_core_codes * core_scale  # (B, K)
        c_read = gear_codes * readout_scale  # (B, K)

        a_core = self.core_u.unsqueeze(0) * c_core.unsqueeze(1)
        b_core = self.core_v.unsqueeze(0).expand(bsz, -1, -1)
        a_core, b_core, core_norms = self._project_batch_pair(
            a_core, b_core, self.core_max_norm
        )

        a_read = self.readout_u.unsqueeze(0) * c_read.unsqueeze(1)
        b_read = self.readout_v.unsqueeze(0).expand(bsz, -1, -1)
        a_read, b_read, read_norms = self._project_batch_pair(
            a_read, b_read, self.readout_max_norm
        )
        return (a_core, b_core), (a_read, b_read), core_norms, read_norms


def _apply_code_mode(
    raw_codes: torch.Tensor,
    *,
    code_mode: CodeMode,
    top_k: int,
    binary_mode: BinaryMode,
    binary_threshold: float,
) -> torch.Tensor:
    """Transform continuous pre-codes ``(-1, 1)`` according to ``code_mode``."""
    if code_mode == "continuous":
        return raw_codes

    if code_mode == "sparse_topk":
        k = min(int(top_k), raw_codes.size(-1))
        _, top_idx = torch.topk(raw_codes.abs(), k=k, dim=-1)
        mask = torch.zeros_like(raw_codes)
        mask.scatter_(-1, top_idx, 1.0)
        return raw_codes * mask

    if code_mode == "binary_ste":
        if binary_mode == "unsigned":
            probs = 0.5 * (raw_codes + 1.0)
            hard = (probs >= (0.5 + 0.5 * binary_threshold)).to(raw_codes.dtype)
            return probs + (hard - probs).detach()
        hard = torch.zeros_like(raw_codes)
        hard = torch.where(raw_codes >= binary_threshold, torch.ones_like(raw_codes), hard)
        hard = torch.where(raw_codes <= -binary_threshold, -torch.ones_like(raw_codes), hard)
        return raw_codes + (hard - raw_codes).detach()

    raise ValueError(f"Unsupported code_mode: {code_mode!r}")


class GearRouter(nn.Module):
    """Maps context vector ``z_ctx (B, d_ctx)`` to gear synthesis codes and layer scales."""

    def __init__(self, config: GearSmithConfig) -> None:
        super().__init__()
        self.config = config
        self.net = nn.Sequential(
            nn.LayerNorm(config.d_ctx),
            nn.Linear(config.d_ctx, config.router_hidden),
            nn.SiLU(),
            nn.Linear(config.router_hidden, config.router_hidden),
            nn.SiLU(),
        )
        self.code_head = nn.Linear(config.router_hidden, config.n_gears)
        self.gate_head = nn.Linear(config.router_hidden, 1)
        self.scale_head = nn.Linear(config.router_hidden, 2)
        self.split_layer_heads = bool(config.split_layer_heads)
        if self.split_layer_heads:
            self.core_code_head = nn.Linear(config.router_hidden, config.n_gears)
            self.core_gate_head = nn.Linear(config.router_hidden, 1)
        else:
            self.core_code_head = None
            self.core_gate_head = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_std = float(self.config.init_router_scale)
        nn.init.normal_(self.code_head.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.code_head.bias)
        nn.init.normal_(self.gate_head.weight, mean=0.0, std=init_std)
        # sigmoid(-3.5) ~= 0.029 -> untrained Day 1 starts safely near zero (INV-4)
        nn.init.constant_(self.gate_head.bias, -3.5)
        nn.init.normal_(self.scale_head.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.scale_head.bias)
        if self.split_layer_heads:
            assert self.core_code_head is not None and self.core_gate_head is not None
            nn.init.normal_(self.core_code_head.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.core_code_head.bias)
            nn.init.normal_(self.core_gate_head.weight, mean=0.0, std=init_std)
            nn.init.constant_(self.core_gate_head.bias, -3.5)

    def forward(
        self,
        z_ctx: torch.Tensor,
        *,
        surprise_gate: torch.Tensor | None = None,
        code_mode: CodeMode | None = None,
        top_k: int | None = None,
        binary_mode: BinaryMode | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(z_ctx)
        gate = torch.sigmoid(self.gate_head(h))  # (B, 1)
        if surprise_gate is not None:
            gate = gate * surprise_gate.to(device=gate.device, dtype=gate.dtype)

        raw_codes = torch.tanh(self.code_head(h)) * gate  # (B, K) in (-1, 1)

        eff_mode: CodeMode = self.config.code_mode if code_mode is None else code_mode
        eff_topk = self.config.top_k if top_k is None else int(top_k)
        eff_bin: BinaryMode = (
            self.config.binary_mode if binary_mode is None else binary_mode
        )
        codes = _apply_code_mode(
            raw_codes,
            code_mode=eff_mode,
            top_k=eff_topk,
            binary_mode=eff_bin,
            binary_threshold=self.config.binary_threshold,
        )
        if surprise_gate is not None:
            # Ensure zero-surprise standard world emits exact 0 even under unsigned binary_ste
            codes = codes * surprise_gate.to(device=codes.device, dtype=codes.dtype)

        scales = F.softplus(self.scale_head(h) + 0.55)  # (B, 2)
        core_scale = scales[:, 0:1]
        readout_scale = scales[:, 1:2]
        return codes, core_scale, readout_scale

    def forward_layered(
        self,
        z_ctx: torch.Tensor,
        *,
        surprise_gate: torch.Tensor | None = None,
        code_mode: CodeMode | None = None,
        top_k: int | None = None,
        binary_mode: BinaryMode | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(readout_codes, core_codes, core_scale, readout_scale)``."""
        if not self.split_layer_heads:
            codes, core_scale, readout_scale = self.forward(
                z_ctx,
                surprise_gate=surprise_gate,
                code_mode=code_mode,
                top_k=top_k,
                binary_mode=binary_mode,
            )
            return codes, codes, core_scale, readout_scale

        assert self.core_code_head is not None and self.core_gate_head is not None
        h = self.net(z_ctx)
        eff_mode: CodeMode = self.config.code_mode if code_mode is None else code_mode
        eff_topk = self.config.top_k if top_k is None else int(top_k)
        eff_bin: BinaryMode = (
            self.config.binary_mode if binary_mode is None else binary_mode
        )

        r_gate = torch.sigmoid(self.gate_head(h))
        c_gate = torch.sigmoid(self.core_gate_head(h))
        if surprise_gate is not None:
            sg = surprise_gate.to(device=h.device, dtype=h.dtype)
            r_gate = r_gate * sg
            c_gate = c_gate * sg

        raw_r = torch.tanh(self.code_head(h)) * r_gate
        raw_c = torch.tanh(self.core_code_head(h)) * c_gate

        r_codes = _apply_code_mode(
            raw_r,
            code_mode=eff_mode,
            top_k=eff_topk,
            binary_mode=eff_bin,
            binary_threshold=self.config.binary_threshold,
        )
        c_codes = _apply_code_mode(
            raw_c,
            code_mode=eff_mode,
            top_k=eff_topk,
            binary_mode=eff_bin,
            binary_threshold=self.config.binary_threshold,
        )
        if surprise_gate is not None:
            sg = surprise_gate.to(device=h.device, dtype=h.dtype)
            r_codes = r_codes * sg
            c_codes = c_codes * sg

        scales = F.softplus(self.scale_head(h) + 0.55)  # (B, 2)
        core_scale = scales[:, 0:1]
        readout_scale = scales[:, 1:2]
        return r_codes, c_codes, core_scale, readout_scale


class GearSmith(nn.Module):
    """M4 Hypernetwork ("歯車鍛冶屋") forging dual low-rank ΔW in one forward pass."""

    def __init__(self, config: GearSmithConfig | None = None) -> None:
        super().__init__()
        self.config = config or GearSmithConfig()
        torch.manual_seed(self.config.seed)
        self.context_encoder = ContextEncoder(self.config)
        self.router = GearRouter(self.config)
        self.gear_bank = GearBank(self.config)

    def encode_context(
        self,
        probe_features: torch.Tensor | None = None,
        *,
        probe_mask: torch.Tensor | None = None,
        z_task: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode probe observations (or ``z_task`` fallback) into ``z_ctx (B, d_ctx)``."""
        return self.context_encoder(
            probe_features,
            probe_mask=probe_mask,
            z_task=z_task,
        )

    def forge(
        self,
        z_ctx: torch.Tensor,
        *,
        surprise_gate: torch.Tensor | None = None,
        code_mode: CodeMode | None = None,
        top_k: int | None = None,
        binary_mode: BinaryMode | None = None,
        squeeze_single: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> ForgedGear:
        """Forge a ``ForgedGear`` bundle from ``z_ctx`` in a single forward pass."""
        was_1d = z_ctx.ndim == 1
        ctx_in = z_ctx.unsqueeze(0) if was_1d else z_ctx
        if ctx_in.ndim != 2 or ctx_in.size(-1) != self.config.d_ctx:
            raise ValueError(
                f"z_ctx must have shape (B, {self.config.d_ctx}) or ({self.config.d_ctx},), "
                f"got {tuple(z_ctx.shape)}"
            )

        eff_mode: CodeMode = self.config.code_mode if code_mode is None else code_mode
        codes, core_codes, core_scale, readout_scale = self.router.forward_layered(
            ctx_in,
            surprise_gate=surprise_gate,
            code_mode=eff_mode,
            top_k=top_k,
            binary_mode=binary_mode,
        )
        core_pair, readout_pair, core_norms, read_norms = self.gear_bank.synthesize(
            codes, core_scale, readout_scale, core_codes=core_codes
        )

        with torch.no_grad():
            c_max = float(core_norms.max().item())
            r_max = float(read_norms.max().item())
            c_mean = float(core_norms.mean().item())
            r_mean = float(read_norms.mean().item())
            total_mean = math.sqrt(c_mean * c_mean + r_mean * r_mean)
            within = (
                c_max <= self.config.core_max_norm + 1e-4
                and r_max <= self.config.readout_max_norm + 1e-4
            )
            norms_dict = {
                "core_norm": round(c_mean, 6),
                "readout_norm": round(r_mean, 6),
                "total_norm": round(total_mean, 6),
                "core_norm_max": round(c_max, 6),
                "readout_norm_max": round(r_max, 6),
                "core_max_norm": float(self.config.core_max_norm),
                "readout_max_norm": float(self.config.readout_max_norm),
                "within_bounds": bool(within),
            }

        if (was_1d or squeeze_single) and ctx_in.size(0) == 1:
            core_pair = (core_pair[0][0], core_pair[1][0])
            readout_pair = (readout_pair[0][0], readout_pair[1][0])

        return ForgedGear(
            core_pair=core_pair,
            readout_pair=readout_pair,
            gear_codes=codes,
            norms=norms_dict,
            code_mode=eff_mode,
            ans_only_core=self.config.ans_only_core,
            core_codes=core_codes if self.config.split_layer_heads else None,
            metadata=dict(metadata) if metadata is not None else {},
        )

    def forge_from_probes(
        self,
        probes: Sequence[ProbeObservation] | torch.Tensor,
        *,
        probe_mask: torch.Tensor | None = None,
        code_mode: CodeMode | None = None,
        squeeze_single: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> ForgedGear:
        """End-to-end one-shot forging from ``ProbeObservation`` list or tensor."""
        device = next(self.parameters()).device
        if isinstance(probes, torch.Tensor):
            feats = probes.to(device=device)
        else:
            feats = stack_probe_observations(probes, device=device)
        z_ctx = self.encode_context(feats, probe_mask=probe_mask)
        s_gate = self.context_encoder.extract_surprise_gate(feats, probe_mask=probe_mask)
        return self.forge(
            z_ctx,
            surprise_gate=s_gate,
            code_mode=code_mode,
            squeeze_single=squeeze_single,
            metadata=metadata,
        )

    def forward(
        self,
        probe_features: torch.Tensor | None = None,
        *,
        probe_mask: torch.Tensor | None = None,
        z_task: torch.Tensor | None = None,
        code_mode: CodeMode | None = None,
    ) -> ForgedGear:
        z_ctx = self.encode_context(
            probe_features,
            probe_mask=probe_mask,
            z_task=z_task,
        )
        s_gate = (
            self.context_encoder.extract_surprise_gate(probe_features, probe_mask=probe_mask)
            if probe_features is not None
            else None
        )
        return self.forge(
            z_ctx,
            surprise_gate=s_gate,
            code_mode=code_mode,
            squeeze_single=False,
        )

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def to_checkpoint(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_type": "gear_smith",
            "schema_version": self.config.schema_version,
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = dict(extra)
        return payload

    @classmethod
    def from_checkpoint(
        cls,
        payload: Mapping[str, Any] | str | Path,
        *,
        map_location: str = "cpu",
    ) -> "GearSmith":
        if isinstance(payload, (str, Path)):
            payload = torch.load(payload, map_location=map_location, weights_only=False)
        cfg = GearSmithConfig.from_dict(payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(map_location)
        return model
