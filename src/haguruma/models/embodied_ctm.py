"""M7 Embodied Synchronized Continuous Thought Machine (EmbodiedSyncCTM) + Hybrid Credit Assignment.

Combines:
- Thin linear prelude `Linear(68, D=48) + LayerNorm` over 68-dim sensor + M6 latent context:
    [obs (28), action_prev (4), z_world_16 (16), r1_clamped_16 (16), surp_4 (4)]
- Bounded Pre-LN shared recurrent vector core (RISK-01 Lyapunov stable) with M8-compatible
  `delta_w: DeltaWHook = None` via `apply_delta_w`
- Per-neuron Private Neuron-Level Model (`PrivateNeuronLevelModel`, D=48, M=8)
- 8x8 Decayed Synchrony Matrix (`DecayedSynchronyModule`, D=48, G=8 -> triu_dim=36)
- Learned Epistemic Certainty `C_t in (0, 1)` trained via continuous CTM 2-point loss
  (sharing exact `(x0, t_flow)` across all ticks) for input-agnostic adaptive tick stretching
- Hybrid Credit Assignment (AC-2):
    1) Conditioned on M6 `z_ctx`
    2) Inference-time H=8 Latent-Rollout MPC via frozen M6 `LatentWorldModel`
    3) Differentiable PyTorch `latent_gradient_refine(wm, z_t, chunk, obs)` backpropagating
       through `wm.rollout_latent -> wm.decode_pose`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.models.flow_action_head import (
    ACTION_DIM,
    ACTION_HORIZON,
    CHUNK_DIM,
    FlowActionConfig,
    FlowActionHead,
    MSEActionHead,
    _export_linear,
    _export_ln,
    export_flow_weights_dict,
    export_mse_weights_dict,
)
from haguruma.models.latent_world import LatentWorldModel, _round_list
from haguruma.models.recurrent_core import DeltaWHook, apply_delta_w
from haguruma.models.sync_ctm import (
    DecayedSynchronyModule,
    PrivateNeuronLevelModel,
    SyncCodaReadout,
)

EMBODIED_CTM_SCHEMA_VERSION = "embodied_ctm_v1"
RAW_OBS_DIM = 28
WORLD_LATENT_DIM = 16
SURP_DIM = 4
Z_CTX_DIM = WORLD_LATENT_DIM + WORLD_LATENT_DIM + SURP_DIM  # 36
EMBODIED_INPUT_DIM = RAW_OBS_DIM + ACTION_DIM + Z_CTX_DIM  # 68

TERRAIN_SCAN_OFFSETS: tuple[float, ...] = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.2)


def extract_z_ctx_np(
    z_world: np.ndarray | Sequence[float],
    r1: np.ndarray | Sequence[float],
    surp: dict[str, float] | np.ndarray | Sequence[float],
    *,
    r1_clip: float = 4.0,
) -> np.ndarray:
    """Build 36-dim M6 world-context vector `[z_world_16, r1_clamped_16, surp_4]` (float32)."""
    zw = np.asarray(z_world, dtype=np.float32)
    r1_arr = np.clip(np.asarray(r1, dtype=np.float32), -float(r1_clip), float(r1_clip))
    if isinstance(surp, dict):
        s1 = max(0.0, float(surp.get("s_1", 0.0)))
        s3 = max(0.0, float(surp.get("s_3", 0.0)))
        z1 = float(surp.get("z_1", 0.0))
        zs = float(surp.get("z_score", 0.0))
        surp4 = np.array(
            [
                math.log1p(s1),
                math.log1p(s3),
                max(-1.0, min(4.0, z1 / 5.0)),
                max(-1.0, min(4.0, zs / 5.0)),
            ],
            dtype=np.float32,
        )
        if zw.ndim > 1:
            surp4 = np.broadcast_to(surp4, (*zw.shape[:-1], SURP_DIM)).copy()
    else:
        surp4 = np.asarray(surp, dtype=np.float32)
    return np.concatenate([zw, r1_arr, surp4], axis=-1).astype(np.float32, copy=False)


def extract_z_ctx_torch(
    z_world: torch.Tensor,
    r1: torch.Tensor,
    surp: dict[str, torch.Tensor] | torch.Tensor,
    *,
    r1_clip: float = 4.0,
) -> torch.Tensor:
    """Differentiable PyTorch 36-dim `[z_world_16, r1_clamped_16, surp_4]` builder."""
    zw = z_world.to(torch.float32)
    r1_c = r1.to(torch.float32).clamp(-float(r1_clip), float(r1_clip))
    if isinstance(surp, dict):
        s1 = torch.log1p(surp["s_1"].to(torch.float32).clamp(min=0.0))
        s3 = torch.log1p(surp["s_3"].to(torch.float32).clamp(min=0.0))
        z1 = (surp["z_1"].to(torch.float32) / 5.0).clamp(-1.0, 4.0)
        zs = (surp["z_score"].to(torch.float32) / 5.0).clamp(-1.0, 4.0)
        surp4 = torch.stack([s1, s3, z1, zs], dim=-1)
    else:
        surp4 = surp.to(torch.float32)
    return torch.cat([zw, r1_c, surp4], dim=-1)


def build_embodied_input_68_np(
    obs: np.ndarray | Sequence[float],
    action_prev: np.ndarray | Sequence[float],
    z_ctx: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Concatenate `(obs_28, action_prev_4, z_ctx_36)` into 68-dim EmbodiedSyncCTM input."""
    o = np.asarray(obs, dtype=np.float32)
    a = np.clip(np.asarray(action_prev, dtype=np.float32), -1.0, 1.0)
    zc = np.asarray(z_ctx, dtype=np.float32)
    out = np.concatenate([o, a, zc], axis=-1).astype(np.float32, copy=False)
    if out.shape[-1] != EMBODIED_INPUT_DIM:
        raise ValueError(f"Expected 68-dim embodied input, got shape {out.shape}")
    return out


def build_embodied_input_68_torch(
    obs: torch.Tensor,
    action_prev: torch.Tensor,
    z_ctx: torch.Tensor,
) -> torch.Tensor:
    """PyTorch version of 68-dim `[obs_28, action_prev_4, z_ctx_36]` builder."""
    out = torch.cat(
        [
            obs.to(torch.float32),
            action_prev.to(torch.float32).clamp(-1.0, 1.0),
            z_ctx.to(torch.float32),
        ],
        dim=-1,
    )
    if out.shape[-1] != EMBODIED_INPUT_DIM:
        raise ValueError(f"Expected 68-dim embodied input, got shape {tuple(out.shape)}")
    return out


@dataclass(frozen=True)
class EmbodiedSyncCTMConfig:
    """Configuration for M7 EmbodiedSyncCTM (`D=48`, `8x8` synchrony, thin linear prelude)."""

    schema_version: str = EMBODIED_CTM_SCHEMA_VERSION
    input_dim: int = EMBODIED_INPUT_DIM
    d_model: int = 48
    d_ff: int = 96
    leak: float = 0.22
    bound_scale: float = 1.5
    history_len: int = 8
    nlm_hidden: int = 6
    n_sync_groups: int = 8
    sync_ctrl_scale: float = 0.14
    sync_ctrl_bound: float = 1.0
    sync_out_scale: float = 0.25
    default_train_ticks: int = 8
    default_max_ticks: int = 8
    default_min_halt_ticks: int = 2
    default_certainty_threshold: float = 0.80
    default_halt_patience: int = 2
    cond_stability_tol: float = 0.55

    def __post_init__(self) -> None:
        if self.d_model % self.n_sync_groups != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_sync_groups ({self.n_sync_groups})"
            )
        if not (0.0 < self.leak < 1.0):
            raise ValueError(f"leak must be in (0, 1), got {self.leak}")
        if self.bound_scale <= 0.0:
            raise ValueError("bound_scale must be > 0")
        if self.default_min_halt_ticks < 1 or self.default_halt_patience < 1:
            raise ValueError("min_halt_ticks and halt_patience must be >= 1")

    @property
    def sync_triu_dim(self) -> int:
        return (self.n_sync_groups * (self.n_sync_groups + 1)) // 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmbodiedSyncCTMConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _compute_sync_entropy_torch(s_mat: torch.Tensor, triu_rows: torch.Tensor, triu_cols: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy (bits) of normalized squared upper-triangular synchrony energies."""
    vals = s_mat[..., triu_rows, triu_cols]
    energy = vals * vals + 1e-12
    probs = energy / energy.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return -(probs * torch.log2(probs.clamp(min=1e-12))).sum(dim=-1)


@dataclass
class TwoPhaseTickGateSpec:
    """Two-phase tick gate (<150 params) owned by M8 adapters (0 params on EmbodiedSyncCTM).

    Conditioned on phase (`tick <= 3` vs `tick > 3`) and causal `prev_s_vec` (36-dim).
    Sigmoid-bounded with tanh-clamped synchrony modulation to prevent per-tick oscillation (RISK-14).
    """

    phase_bias: torch.Tensor        # (2, 2) -> [early(t<=3), late(t>3)] x [stage1, stage2]
    s_proj_w: torch.Tensor          # (2, 36)
    s_proj_b: torch.Tensor          # (2,)
    flow_couple_bias: torch.Tensor  # () or (1,)
    flow_s_proj_w: torch.Tensor     # (1, 36)
    flow_s_proj_b: torch.Tensor     # (1,)
    s_scale: float = 0.5
    flow_scale_max: float = 1.5

    def eval_tick_gates_torch(
        self,
        tick: int,
        prev_s_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        phase_idx = 0 if int(tick) <= 3 else 1
        pb = self.phase_bias[phase_idx].to(device=prev_s_vec.device, dtype=prev_s_vec.dtype)
        s_term = float(self.s_scale) * torch.tanh(
            F.linear(
                prev_s_vec,
                self.s_proj_w.to(device=prev_s_vec.device, dtype=prev_s_vec.dtype),
                self.s_proj_b.to(device=prev_s_vec.device, dtype=prev_s_vec.dtype),
            )
        )
        gates = torch.sigmoid(pb.unsqueeze(0) + s_term)
        return gates[:, 0:1], gates[:, 1:2]

    def eval_flow_couple_torch(self, s_vec: torch.Tensor) -> torch.Tensor:
        sv = s_vec.unsqueeze(0) if s_vec.ndim == 1 else s_vec
        fb = self.flow_couple_bias.to(device=sv.device, dtype=sv.dtype).reshape(())
        s_term = float(self.s_scale) * torch.tanh(
            F.linear(
                sv,
                self.flow_s_proj_w.to(device=sv.device, dtype=sv.dtype),
                self.flow_s_proj_b.to(device=sv.device, dtype=sv.dtype),
            ).squeeze(-1)
        )
        couple = float(self.flow_scale_max) * torch.sigmoid(fb + s_term)
        return couple.squeeze(0) if s_vec.ndim == 1 else couple

    def to_np_dict(self) -> dict[str, Any]:
        return {
            "phase_bias": self.phase_bias.detach().cpu().numpy().astype(np.float32, copy=True),
            "s_proj_wt": self.s_proj_w.detach().cpu().numpy().T.astype(np.float32, copy=True),
            "s_proj_b": self.s_proj_b.detach().cpu().numpy().astype(np.float32, copy=True),
            "flow_bias": float(self.flow_couple_bias.detach().reshape(()).item()),
            "flow_s_wt": self.flow_s_proj_w.detach().cpu().numpy().T.astype(np.float32, copy=True),
            "flow_s_b": self.flow_s_proj_b.detach().cpu().numpy().astype(np.float32, copy=True),
            "s_scale": float(self.s_scale),
            "flow_scale_max": float(self.flow_scale_max),
        }


def _apply_sparse_atoms_torch(
    u: torch.Tensor,
    atom_u: torch.Tensor | None,
    atom_v: torch.Tensor | None,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    if atom_u is None or atom_v is None or weights is None:
        return torch.zeros_like(u)
    if atom_u.numel() == 0 or atom_v.numel() == 0 or weights.numel() == 0:
        return torch.zeros_like(u)
    au = atom_u.to(device=u.device, dtype=u.dtype)
    av = atom_v.to(device=u.device, dtype=u.dtype)
    w = weights.to(device=u.device, dtype=u.dtype)
    dots = F.linear(u, av)  # (..., s)
    if w.ndim == 1:
        scaled = dots * w
    elif w.ndim == 2:
        if dots.ndim == 2:
            scaled = dots * w
        elif dots.ndim == 3:
            scaled = dots * w.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported dots rank {dots.ndim} for 2D weights")
    else:
        raise ValueError(f"Unsupported sparse weights rank {w.ndim}")
    return torch.matmul(scaled, au)


@dataclass
class EmbodiedDeltaW:
    """Structured non-commutative M8 delta-W container (CTM fc1/fc2 + Flow block2 + 2-phase gate + W_fast)."""

    fc1_u: torch.Tensor | None = None
    fc1_v: torch.Tensor | None = None
    fc2_u: torch.Tensor | None = None
    fc2_v: torch.Tensor | None = None
    flow_u: torch.Tensor | None = None
    flow_v: torch.Tensor | None = None

    stage1_weights: torch.Tensor | None = None
    stage2_weights: torch.Tensor | None = None
    flow_weights: torch.Tensor | None = None

    idx: tuple[int, ...] = ()
    signs: tuple[int, ...] = ()
    order_flag: int = 0
    gain: float = 1.0
    m_star_26bit: int = 0

    fast_fc1: tuple[torch.Tensor, torch.Tensor] | None = None
    fast_fc2: tuple[torch.Tensor, torch.Tensor] | None = None
    fast_flow: tuple[torch.Tensor, torch.Tensor] | None = None

    gate_spec: TwoPhaseTickGateSpec | None = None
    flow_couple_scale: torch.Tensor | float | None = None

    commutative_mode: bool = False
    zero_core: bool = False

    def __post_init__(self) -> None:
        self._np_cache: dict[str, Any] | None = None
        self._np_cache_sig: Any = None

    def _tick_gates_torch(
        self,
        tick: int,
        prev_s_vec: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | float, torch.Tensor | float]:
        if self.gate_spec is None or prev_s_vec is None:
            return 1.0, 1.0
        sv = prev_s_vec.unsqueeze(0) if prev_s_vec.ndim == 1 else prev_s_vec
        if sv.shape[0] == 1 and batch_size > 1:
            sv = sv.expand(batch_size, -1)
        return self.gate_spec.eval_tick_gates_torch(tick, sv.to(device=device, dtype=dtype))

    def apply_fc1_torch(
        self,
        u: torch.Tensor,
        *,
        tick: int = 1,
        prev_s_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.zero_core:
            return torch.zeros_like(u)
        single = u.ndim == 1
        u_b = u.unsqueeze(0) if single else u
        out = torch.zeros_like(u_b)

        if self.commutative_mode:
            w_s1 = self.stage1_weights
            w_s2 = self.stage2_weights
            if w_s1 is not None or w_s2 is not None:
                d1 = _apply_sparse_atoms_torch(u_b, self.fc1_u, self.fc1_v, w_s1)
                d2 = _apply_sparse_atoms_torch(u_b, self.fc1_u, self.fc1_v, w_s2)
                out = out + 0.5 * (d1 + d2)
        else:
            if self.stage1_weights is not None:
                g1, _ = self._tick_gates_torch(tick, prev_s_vec, u_b.shape[0], u_b.device, u_b.dtype)
                d1 = _apply_sparse_atoms_torch(u_b, self.fc1_u, self.fc1_v, self.stage1_weights)
                out = out + d1 * g1

        if self.fast_fc1 is not None:
            out = out + apply_delta_w(u_b, self.fast_fc1)
        return out.squeeze(0) if single else out

    def apply_fc2_torch(
        self,
        u: torch.Tensor,
        *,
        tick: int = 1,
        prev_s_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.zero_core:
            return torch.zeros_like(u)
        single = u.ndim == 1
        u_b = u.unsqueeze(0) if single else u
        out = torch.zeros_like(u_b)

        if self.commutative_mode:
            w_s1 = self.stage1_weights
            w_s2 = self.stage2_weights
            if w_s1 is not None or w_s2 is not None:
                d1 = _apply_sparse_atoms_torch(u_b, self.fc2_u, self.fc2_v, w_s1)
                d2 = _apply_sparse_atoms_torch(u_b, self.fc2_u, self.fc2_v, w_s2)
                out = out + 0.5 * (d1 + d2)
        else:
            if self.stage2_weights is not None:
                _, g2 = self._tick_gates_torch(tick, prev_s_vec, u_b.shape[0], u_b.device, u_b.dtype)
                d2 = _apply_sparse_atoms_torch(u_b, self.fc2_u, self.fc2_v, self.stage2_weights)
                out = out + d2 * g2

        if self.fast_fc2 is not None:
            out = out + apply_delta_w(u_b, self.fast_fc2)
        return out.squeeze(0) if single else out

    def apply_flow_torch(self, u: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(u)
        fw = self.flow_weights if self.flow_weights is not None else self.stage2_weights
        if self.commutative_mode and (self.stage1_weights is not None or self.stage2_weights is not None):
            d1 = _apply_sparse_atoms_torch(u, self.flow_u, self.flow_v, self.stage1_weights)
            d2 = _apply_sparse_atoms_torch(u, self.flow_u, self.flow_v, self.stage2_weights)
            delta = 0.5 * (d1 + d2)
        elif fw is not None:
            delta = _apply_sparse_atoms_torch(u, self.flow_u, self.flow_v, fw)
        else:
            delta = None

        if delta is not None:
            scale = self.flow_couple_scale
            if scale is None:
                out = out + delta
            elif isinstance(scale, torch.Tensor):
                sc = scale.to(device=delta.device, dtype=delta.dtype)
                while sc.ndim < delta.ndim:
                    sc = sc.unsqueeze(-1)
                out = out + delta * sc
            else:
                out = out + delta * float(scale)

        if self.fast_flow is not None:
            out = out + apply_delta_w(u, self.fast_flow)
        return out

    def bind_flow_scale(self, flow_scale: torch.Tensor | float | None) -> "EmbodiedDeltaW":
        """Return a lightweight view sharing tensors with updated ``flow_couple_scale``."""
        return EmbodiedDeltaW(
            fc1_u=self.fc1_u,
            fc1_v=self.fc1_v,
            fc2_u=self.fc2_u,
            fc2_v=self.fc2_v,
            flow_u=self.flow_u,
            flow_v=self.flow_v,
            stage1_weights=self.stage1_weights,
            stage2_weights=self.stage2_weights,
            flow_weights=self.flow_weights,
            idx=self.idx,
            signs=self.signs,
            order_flag=self.order_flag,
            gain=self.gain,
            m_star_26bit=self.m_star_26bit,
            fast_fc1=self.fast_fc1,
            fast_fc2=self.fast_fc2,
            fast_flow=self.fast_flow,
            gate_spec=self.gate_spec,
            flow_couple_scale=flow_scale,
            commutative_mode=self.commutative_mode,
            zero_core=self.zero_core,
        )

    def to_np_cache(self) -> dict[str, Any] | None:
        """Build/return cached float32 NumPy view for 1ms CPU fast path (single-item B=1 only)."""
        fc_ov = None
        if isinstance(self.flow_couple_scale, torch.Tensor):
            if self.flow_couple_scale.numel() != 1:
                return None
            fc_ov = float(self.flow_couple_scale.detach().reshape(()).item())
        elif self.flow_couple_scale is not None:
            fc_ov = float(self.flow_couple_scale)

        tracked = getattr(self, "_np_tracked_tensors", None)
        if tracked is None:
            t_list: list[torch.Tensor] = []
            for t in (
                self.fc1_u, self.fc1_v, self.fc2_u, self.fc2_v, self.flow_u, self.flow_v,
                self.stage1_weights, self.stage2_weights, self.flow_weights,
            ):
                if t is not None:
                    if t.device.type != "cpu":
                        return None
                    t_list.append(t)
            for pair in (self.fast_fc1, self.fast_fc2, self.fast_flow):
                if pair is not None:
                    if pair[0].device.type != "cpu" or pair[1].device.type != "cpu" or pair[0].ndim != 2:
                        return None
                    t_list.extend((pair[0], pair[1]))
            if self.gate_spec is not None:
                for t in (
                    self.gate_spec.phase_bias, self.gate_spec.s_proj_w, self.gate_spec.s_proj_b,
                    self.gate_spec.flow_couple_bias, self.gate_spec.flow_s_proj_w, self.gate_spec.flow_s_proj_b,
                ):
                    if t.device.type != "cpu":
                        return None
                    t_list.append(t)
            tracked = tuple(t_list)
            self._np_tracked_tensors = tracked

        ver_sum = 0
        for t in tracked:
            ver_sum += t._version
        sig = (ver_sum, self.commutative_mode, self.zero_core, fc_ov)
        if self._np_cache is not None and self._np_cache_sig == sig:
            return self._np_cache

        def _vec1d(t: torch.Tensor | None) -> np.ndarray | None:
            if t is None:
                return None
            if t.ndim == 2:
                if t.shape[0] != 1:
                    return None
                return t[0].detach().numpy().astype(np.float32, copy=True)
            if t.ndim == 1:
                return t.detach().numpy().astype(np.float32, copy=True)
            return None

        w1_test = _vec1d(self.stage1_weights) if self.stage1_weights is not None else None
        w2_test = _vec1d(self.stage2_weights) if self.stage2_weights is not None else None
        wf_src = self.flow_weights if self.flow_weights is not None else self.stage2_weights
        wf_test = _vec1d(wf_src) if wf_src is not None else None
        if (self.stage1_weights is not None and w1_test is None) or (self.stage2_weights is not None and w2_test is None) or (wf_src is not None and wf_test is None):
            return None

        def _pair_np(pair: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[np.ndarray, np.ndarray] | None:
            if pair is None:
                return None
            a_np = pair[0].detach().numpy()
            b_np = pair[1].detach().numpy()
            if not (np.any(a_np) and np.any(b_np)):
                return None
            return (
                a_np.T.astype(np.float32, copy=True),  # (r, D)
                b_np.T.astype(np.float32, copy=True),  # (D, r)
            )

        def _slice_nz(
            u_t: torch.Tensor | None,
            v_t: torch.Tensor | None,
            w_arr: np.ndarray | None,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            if u_t is None or v_t is None or w_arr is None or w_arr.size == 0:
                return None, None, None
            nz = np.flatnonzero(w_arr != 0.0)
            if nz.size == 0:
                return None, None, None
            u_np = u_t.detach().numpy()
            vt_np = v_t.detach().numpy().T
            w_nz = w_arr[nz].astype(np.float32, copy=True)
            # Pre-fuse slot weights w_nz into vt[:, nz] to save per-tick vector multiplies
            return (
                u_np[nz].astype(np.float32, copy=True),
                (vt_np[:, nz].astype(np.float32, copy=False) * w_nz[None, :]).astype(np.float32, copy=True),
                w_nz,
            )

        if self.commutative_mode:
            fc1_u_full = self.fc1_u.detach().numpy().astype(np.float32, copy=True) if self.fc1_u is not None else None
            fc1_vt_full = self.fc1_v.detach().numpy().T.astype(np.float32, copy=True) if self.fc1_v is not None else None
            fc2_u_full = self.fc2_u.detach().numpy().astype(np.float32, copy=True) if self.fc2_u is not None else None
            fc2_vt_full = self.fc2_v.detach().numpy().T.astype(np.float32, copy=True) if self.fc2_v is not None else None
            fl_u_full = self.flow_u.detach().numpy().astype(np.float32, copy=True) if self.flow_u is not None else None
            fl_vt_full = self.flow_v.detach().numpy().T.astype(np.float32, copy=True) if self.flow_v is not None else None
            s1_w, s2_w, fl_w = w1_test, w2_test, wf_test
        else:
            fc1_u_full, fc1_vt_full, s1_w = _slice_nz(self.fc1_u, self.fc1_v, w1_test)
            fc2_u_full, fc2_vt_full, s2_w = _slice_nz(self.fc2_u, self.fc2_v, w2_test)
            fl_u_full, fl_vt_full, fl_w = _slice_nz(self.flow_u, self.flow_v, wf_test)

        fast_fc1_np = _pair_np(self.fast_fc1)
        fast_fc2_np = _pair_np(self.fast_fc2)
        fast_flow_np = _pair_np(self.fast_flow)
        fc1_mat = (fc1_vt_full @ fc1_u_full).astype(np.float32, copy=False) if (not self.commutative_mode and fc1_u_full is not None and fc1_vt_full is not None) else None
        fc2_mat = (fc2_vt_full @ fc2_u_full).astype(np.float32, copy=False) if (not self.commutative_mode and fc2_u_full is not None and fc2_vt_full is not None) else None
        flow_mat = (fl_vt_full @ fl_u_full).astype(np.float32, copy=False) if (not self.commutative_mode and fl_u_full is not None and fl_vt_full is not None) else None
        fast_fc1_mat = (fast_fc1_np[1] @ fast_fc1_np[0]).astype(np.float32, copy=False) if fast_fc1_np is not None else None
        fast_fc2_mat = (fast_fc2_np[1] @ fast_fc2_np[0]).astype(np.float32, copy=False) if fast_fc2_np is not None else None
        fast_flow_mat = (fast_flow_np[1] @ fast_flow_np[0]).astype(np.float32, copy=False) if fast_flow_np is not None else None

        self._np_cache = {
            "kind": "embodied",
            "zero_core": bool(self.zero_core),
            "commutative_mode": bool(self.commutative_mode),
            "fc1_u": fc1_u_full,
            "fc1_vt": fc1_vt_full,
            "fc2_u": fc2_u_full,
            "fc2_vt": fc2_vt_full,
            "flow_u": fl_u_full,
            "flow_vt": fl_vt_full,
            "fc1_mat": fc1_mat,
            "fc2_mat": fc2_mat,
            "flow_mat": flow_mat,
            "w1": s1_w,
            "w2": s2_w,
            "wf": fl_w,
            "fast_fc1": fast_fc1_np,
            "fast_fc2": fast_fc2_np,
            "fast_flow": fast_flow_np,
            "fast_fc1_mat": fast_fc1_mat,
            "fast_fc2_mat": fast_fc2_mat,
            "fast_flow_mat": fast_flow_mat,
            "gate": self.gate_spec.to_np_dict() if self.gate_spec is not None else None,
            "flow_couple_override": fc_ov,
        }
        self._np_cache_sig = sig
        return self._np_cache


class EmbodiedVectorCoreBlock(nn.Module):
    """2-sublayer Bounded Pre-LN recurrent vector core with M8 `DeltaWHook` compatibility."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        leak: float = 0.14,
        bound_scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.leak = float(leak)
        self.one_minus_leak = 1.0 - self.leak
        self.bound_scale = float(bound_scale)
        self.inv_bound = 1.0 / self.bound_scale

        self.norm1 = nn.LayerNorm(d_model)
        self.x_scale = nn.Parameter(torch.full((d_model,), 0.25))
        self.fc1_in = nn.Linear(d_model, d_ff)
        self.fc1_out = nn.Linear(d_ff, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc2_in = nn.Linear(d_model, d_ff)
        self.fc2_out = nn.Linear(d_ff, d_model)

    def forward(
        self,
        h: torch.Tensor,
        x_anchor: torch.Tensor,
        *,
        delta_w: DeltaWHook | EmbodiedDeltaW = None,
        tick: int = 1,
        prev_s_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        u1 = self.norm1(h) + self.x_scale.unsqueeze(0) * x_anchor
        d1 = self.fc1_out(F.silu(self.fc1_in(u1)))
        if delta_w is not None:
            if isinstance(delta_w, EmbodiedDeltaW):
                d1 = d1 + delta_w.apply_fc1_torch(u1, tick=tick, prev_s_vec=prev_s_vec)
            else:
                d1 = d1 + apply_delta_w(u1, delta_w)
        h_mid = self.one_minus_leak * h + self.bound_scale * torch.tanh(d1 * self.inv_bound)

        u2 = self.norm2(h_mid)
        d2 = self.fc2_out(F.silu(self.fc2_in(u2)))
        if isinstance(delta_w, EmbodiedDeltaW):
            d2 = d2 + delta_w.apply_fc2_torch(u2, tick=tick, prev_s_vec=prev_s_vec)
        return h_mid + self.bound_scale * torch.tanh(d2 * self.inv_bound)


class EmbodiedSyncCTM(nn.Module):
    """Vector-state SyncCTM for M7 embodied control (`D=48`, `8x8` synchrony, adaptive halt)."""

    def __init__(self, config: EmbodiedSyncCTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or EmbodiedSyncCTMConfig()
        c = self.config

        self.register_buffer("in_mean", torch.zeros(c.input_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(c.input_dim, dtype=torch.float32))

        # Thin linear prelude (`Linear(68, D=48) + LayerNorm`) so thinking ticks refine policy
        self.prelude_proj = nn.Linear(c.input_dim, c.d_model)
        self.prelude_norm = nn.LayerNorm(c.d_model)
        self.h_init = nn.Parameter(torch.zeros(c.d_model))

        self.core = EmbodiedVectorCoreBlock(
            c.d_model,
            c.d_ff,
            leak=c.leak,
            bound_scale=c.bound_scale,
        )
        self.nlm = PrivateNeuronLevelModel(
            d_model=c.d_model,
            history_len=c.history_len,
            nlm_hidden=c.nlm_hidden,
        )
        self.synchrony = DecayedSynchronyModule(
            d_model=c.d_model,
            n_groups=c.n_sync_groups,
        )
        self.sync_ctrl = nn.Sequential(
            nn.Linear(c.sync_triu_dim, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.ctrl_scale = nn.Parameter(torch.full((c.d_model,), float(c.sync_ctrl_scale)))
        self.sync_readout = SyncCodaReadout(
            sync_dim=c.sync_triu_dim,
            d_model=c.d_model,
            out_scale=c.sync_out_scale,
        )
        self.cert_head = nn.Sequential(
            nn.Linear(c.d_model + c.sync_triu_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.zeros_(self.h_init)
        self.nlm.reset_parameters()
        nn.init.normal_(self.sync_ctrl[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_ctrl[-1].bias)
        nn.init.normal_(self.sync_readout.proj[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_readout.proj[-1].bias)
        nn.init.normal_(self.sync_readout.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_readout.gate.bias)

    @torch.no_grad()
    def set_input_stats(
        self,
        mean_68: np.ndarray | torch.Tensor,
        std_68: np.ndarray | torch.Tensor,
    ) -> None:
        m = torch.as_tensor(mean_68, dtype=torch.float32, device=self.in_mean.device).reshape(-1)
        s = (
            torch.as_tensor(std_68, dtype=torch.float32, device=self.in_std.device)
            .reshape(-1)
            .clamp(min=1e-2)
        )
        if m.shape != (self.config.input_dim,) or s.shape != (self.config.input_dim,):
            raise ValueError(
                f"Expected ({self.config.input_dim},) stats, got {tuple(m.shape)}, {tuple(s.shape)}"
            )
        self.in_mean.copy_(m)
        self.in_std.copy_(s)

    def encode_prelude(self, x68: torch.Tensor) -> torch.Tensor:
        if x68.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"Expected input_dim {self.config.input_dim}, got shape {tuple(x68.shape)}"
            )
        x_norm = (x68.to(torch.float32) - self.in_mean) / self.in_std
        return self.prelude_norm(self.prelude_proj(x_norm))

    def step(
        self,
        h: torch.Tensor,
        x_anchor: torch.Tensor,
        history: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        ctrl_mod: torch.Tensor | None,
        *,
        delta_w: DeltaWHook | EmbodiedDeltaW = None,
        gamma: torch.Tensor | None = None,
        tick: int = 1,
        prev_s_vec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one SyncCTM thinking tick -> `(h, z_t, S_t, cond_t, certainty_t)`."""
        h_in = h if ctrl_mod is None else (h + ctrl_mod)
        h_next = self.core(
            h_in,
            x_anchor,
            delta_w=delta_w,
            tick=tick,
            prev_s_vec=prev_s_vec,
        )
        z_t, next_history = self.nlm.update_and_fire(h_next, history)
        s_mat, s_vec, next_alpha, next_beta = self.synchrony.update(
            z_t, alpha, beta, gamma=gamma
        )
        raw_ctrl = self.sync_ctrl(s_vec)
        next_ctrl = self.ctrl_scale.unsqueeze(0) * self.config.sync_ctrl_bound * torch.tanh(
            raw_ctrl / self.config.sync_ctrl_bound
        )
        cond_t = self.sync_readout(h_next, s_vec)
        cert_logit = self.cert_head(torch.cat([cond_t, s_vec], dim=-1)).squeeze(-1)
        cert_t = torch.sigmoid(cert_logit)
        return {
            "h": h_next,
            "z_t": z_t,
            "history": next_history,
            "s_mat": s_mat,
            "s_vec": s_vec,
            "alpha": next_alpha,
            "beta": next_beta,
            "ctrl_mod": next_ctrl,
            "cond": cond_t,
            "certainty": cert_t,
        }

    def forward(
        self,
        x68: torch.Tensor,
        *,
        max_ticks: int | None = None,
        delta_w: DeltaWHook | EmbodiedDeltaW = None,
        adaptive_halt: bool = False,
        certainty_threshold: float | None = None,
        min_halt_ticks: int | None = None,
        halt_patience: int | None = None,
        return_aux: bool = False,
        collect_brainwave: bool = False,
        force_full_ticks: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        """Unroll thinking ticks up to `max_ticks` with optional input-agnostic adaptive halting."""
        single = x68.ndim == 1
        x_b = x68.unsqueeze(0) if single else x68
        bsz = x_b.shape[0]
        device = x_b.device
        dtype = torch.float32

        ticks = int(
            (self.config.default_train_ticks if self.training else self.config.default_max_ticks)
            if max_ticks is None
            else max_ticks
        )
        if ticks < 1:
            raise ValueError(f"max_ticks must be >= 1, got {ticks}")
        tau = float(
            self.config.default_certainty_threshold
            if certainty_threshold is None
            else certainty_threshold
        )
        min_t = max(
            1,
            int(self.config.default_min_halt_ticks if min_halt_ticks is None else min_halt_ticks),
        )
        patience = max(
            1,
            int(self.config.default_halt_patience if halt_patience is None else halt_patience),
        )

        x_anchor = self.encode_prelude(x_b)
        h = self.h_init.unsqueeze(0).expand(bsz, -1)
        history = self.nlm.init_history(bsz, device, dtype)
        alpha, beta = self.synchrony.init_state(bsz, device, dtype)
        gamma = self.synchrony.decay_factors(dtype)
        ctrl_mod: torch.Tensor | None = None
        prev_s_vec = torch.zeros((bsz, self.config.sync_triu_dim), device=device, dtype=dtype)

        cond_list: list[torch.Tensor] = []
        cert_list: list[torch.Tensor] = []
        s_mat_list: list[torch.Tensor] = []
        z_trace: list[torch.Tensor] = []

        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        halt_ticks = torch.full((bsz,), ticks, dtype=torch.long, device=device)
        streak = torch.zeros(bsz, dtype=torch.long, device=device)
        selected_cond = torch.zeros((bsz, self.config.d_model), device=device, dtype=dtype)
        selected_s_mat = torch.zeros(
            (bsz, self.config.n_sync_groups, self.config.n_sync_groups),
            device=device,
            dtype=dtype,
        )
        selected_s_vec = torch.zeros((bsz, self.config.sync_triu_dim), device=device, dtype=dtype)
        best_cert = torch.full((bsz,), -1.0, device=device, dtype=dtype)
        best_tick = torch.ones(bsz, dtype=torch.long, device=device)
        best_cond = torch.zeros_like(selected_cond)
        best_s_mat = torch.zeros_like(selected_s_mat)
        best_s_vec = torch.zeros_like(selected_s_vec)
        prev_cond: torch.Tensor | None = None

        early_act_sum = torch.zeros((bsz,), device=device, dtype=dtype)
        early_act_cnt = torch.zeros((bsz,), device=device, dtype=dtype)
        late_act_sum = torch.zeros((bsz,), device=device, dtype=dtype)
        late_act_cnt = torch.zeros((bsz,), device=device, dtype=dtype)

        executed_ticks = 0
        s_vec = prev_s_vec
        for tick in range(1, ticks + 1):
            executed_ticks = tick
            h_before = h
            out = self.step(
                h,
                x_anchor,
                history,
                alpha,
                beta,
                ctrl_mod,
                delta_w=delta_w,
                gamma=gamma,
                tick=tick,
                prev_s_vec=prev_s_vec,
            )
            h = out["h"]
            history = out["history"]
            alpha = out["alpha"]
            beta = out["beta"]
            ctrl_mod = out["ctrl_mod"]
            cond_t = out["cond"]
            cert_t = out["certainty"]
            s_mat = out["s_mat"]
            s_vec = out["s_vec"]
            prev_s_vec = s_vec

            with torch.no_grad():
                step_rms = (h - h_before).pow(2).mean(dim=-1).sqrt()
                active_f = (~halted).to(dtype)
                if tick <= 3:
                    early_act_sum = early_act_sum + step_rms * active_f
                    early_act_cnt = early_act_cnt + active_f
                else:
                    late_act_sum = late_act_sum + step_rms * active_f
                    late_act_cnt = late_act_cnt + active_f

            cond_list.append(cond_t)
            cert_list.append(cert_t)
            if collect_brainwave:
                s_mat_list.append(s_mat.detach())
                z_trace.append(out["z_t"].detach())

            if adaptive_halt:
                with torch.no_grad():
                    improved = (~halted) & (cert_t > best_cert)
                    if bool(improved.any()):
                        best_cert = torch.where(improved, cert_t, best_cert)
                        best_tick = torch.where(improved, torch.full_like(best_tick, tick), best_tick)
                        best_cond = torch.where(improved.unsqueeze(-1), cond_t, best_cond)
                        best_s_mat = torch.where(improved.view(bsz, 1, 1), s_mat, best_s_mat)
                        best_s_vec = torch.where(improved.unsqueeze(-1), s_vec, best_s_vec)

                    if prev_cond is None:
                        stable = torch.ones(bsz, dtype=torch.bool, device=device)
                    else:
                        rms_delta = (cond_t - prev_cond).pow(2).mean(dim=-1).sqrt()
                        stable = rms_delta <= self.config.cond_stability_tol
                    prev_cond = cond_t

                    meets_tau = cert_t >= tau
                    if patience == 1:
                        ready = (tick >= min_t) & meets_tau & stable
                    else:
                        next_streak = torch.where(
                            meets_tau & stable,
                            streak + 1,
                            torch.where(meets_tau, torch.ones_like(streak), torch.zeros_like(streak)),
                        )
                        streak = torch.where(halted, streak, next_streak)
                        ready = (tick >= min_t) & (streak >= patience)

                    newly_halted = (~halted) & ready
                    if bool(newly_halted.any()):
                        halt_ticks = torch.where(
                            newly_halted, torch.full_like(halt_ticks, tick), halt_ticks
                        )
                        selected_cond = torch.where(
                            newly_halted.unsqueeze(-1), cond_t, selected_cond
                        )
                        selected_s_mat = torch.where(
                            newly_halted.view(bsz, 1, 1), s_mat, selected_s_mat
                        )
                        selected_s_vec = torch.where(
                            newly_halted.unsqueeze(-1), s_vec, selected_s_vec
                        )
                        halted = halted | newly_halted

                    if bool(halted.all()) and not force_full_ticks:
                        break

        cond_all = torch.stack(cond_list, dim=1)  # (B, T_exec, D)
        certainties = torch.stack(cert_list, dim=1)  # (B, T_exec)

        if adaptive_halt:
            unhalted = ~halted
            if bool(unhalted.any()):
                selected_cond = torch.where(unhalted.unsqueeze(-1), best_cond, selected_cond)
                selected_s_mat = torch.where(unhalted.view(bsz, 1, 1), best_s_mat, selected_s_mat)
                selected_s_vec = torch.where(unhalted.unsqueeze(-1), best_s_vec, selected_s_vec)
                halt_ticks = torch.where(
                    unhalted, torch.full_like(halt_ticks, executed_ticks), halt_ticks
                )
            final_cond = selected_cond
            final_s_mat = selected_s_mat
            final_s_vec = selected_s_vec
            sel_cert_idx = certainties[torch.arange(bsz, device=device), (halt_ticks - 1).clamp(max=executed_ticks - 1)]
            final_cert = torch.where(unhalted, best_cert, sel_cert_idx)
        else:
            final_cond = cond_list[-1]
            final_s_mat = s_mat
            final_s_vec = s_vec
            final_cert = cert_list[-1]
            halt_ticks = torch.full((bsz,), executed_ticks, dtype=torch.long, device=device)

        if single:
            final_cond_out = final_cond.squeeze(0)
        else:
            final_cond_out = final_cond

        if not return_aux:
            return final_cond_out

        early_mean = early_act_sum / early_act_cnt.clamp(min=1.0)
        late_mean = torch.where(
            late_act_cnt > 0.0,
            late_act_sum / late_act_cnt.clamp(min=1.0),
            torch.zeros_like(late_act_sum),
        )
        el_ratio = early_mean / (early_mean + late_mean).clamp(min=1e-6)
        sync_ent = _compute_sync_entropy_torch(
            final_s_mat, self.synchrony.triu_rows, self.synchrony.triu_cols
        )

        aux: dict[str, Any] = {
            "cond": final_cond_out,
            "cond_all": cond_all,
            "certainties": certainties,
            "final_certainty": final_cert.squeeze(0) if single else final_cert,
            "halt_ticks": halt_ticks.squeeze(0) if single else halt_ticks,
            "halted_by_threshold": halted.squeeze(0) if single else halted,
            "best_certainty_ticks": best_tick.squeeze(0) if single else best_tick,
            "n_ticks_executed": executed_ticks,
            "max_ticks": ticks,
            "s_mat": final_s_mat.squeeze(0) if single else final_s_mat,
            "s_vec": final_s_vec.squeeze(0) if single else final_s_vec,
            "early_tick_activity": early_mean.squeeze(0) if single else early_mean,
            "late_tick_activity": late_mean.squeeze(0) if single else late_mean,
            "early_late_tick_ratio": el_ratio.squeeze(0) if single else el_ratio,
            "sync_entropy": sync_ent.squeeze(0) if single else sync_ent,
        }
        if collect_brainwave:
            aux["s_mat_trace"] = torch.stack(s_mat_list, dim=1)
            aux["z_trace"] = torch.stack(z_trace, dim=1)
        return aux


def _expand_delta_w_for_ticks(delta_w: Any, bsz: int, n_ticks: int) -> Any:
    """Expand per-sample `(B, ...)` EmbodiedDeltaW weights across flattened `(B * T, ...)` Flow batch."""
    if not isinstance(delta_w, EmbodiedDeltaW):
        return None
    def _exp_w(w: torch.Tensor | None) -> torch.Tensor | None:
        if w is None or w.ndim != 2 or w.shape[0] != bsz:
            return w
        return w.unsqueeze(1).expand(bsz, n_ticks, w.shape[1]).reshape(bsz * n_ticks, w.shape[1])
    sc = delta_w.flow_couple_scale
    if isinstance(sc, torch.Tensor) and sc.ndim == 1 and sc.shape[0] == bsz:
        sc = sc.unsqueeze(1).expand(bsz, n_ticks).reshape(bsz * n_ticks)
    return EmbodiedDeltaW(
        fc1_u=delta_w.fc1_u,
        fc1_v=delta_w.fc1_v,
        fc2_u=delta_w.fc2_u,
        fc2_v=delta_w.fc2_v,
        flow_u=delta_w.flow_u,
        flow_v=delta_w.flow_v,
        stage1_weights=_exp_w(delta_w.stage1_weights),
        stage2_weights=_exp_w(delta_w.stage2_weights),
        flow_weights=_exp_w(delta_w.flow_weights),
        idx=delta_w.idx,
        signs=delta_w.signs,
        order_flag=delta_w.order_flag,
        gain=delta_w.gain,
        m_star_26bit=delta_w.m_star_26bit,
        fast_fc1=delta_w.fast_fc1,
        fast_fc2=delta_w.fast_fc2,
        fast_flow=delta_w.fast_flow,
        gate_spec=delta_w.gate_spec,
        flow_couple_scale=sc,
        commutative_mode=delta_w.commutative_mode,
        zero_core=delta_w.zero_core,
    )


def compute_embodied_ctm_flow_loss(
    ctm: EmbodiedSyncCTM,
    flow_head: FlowActionHead,
    x68: torch.Tensor,
    target_chunk: torch.Tensor,
    *,
    max_ticks: int | None = None,
    x0: torch.Tensor | None = None,
    t_flow: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    is_standardized: bool = False,
    cert_loss_scale: float = 1.6,
    cert_weight: float = 0.30,
    final_tick_weight: float = 0.35,
    delta_w: DeltaWHook | EmbodiedDeltaW = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """CTM 2-point continuous Flow Matching loss sharing exact `(x0, t_flow)` across all ticks."""
    aux = ctm(x68, max_ticks=max_ticks, delta_w=delta_w, adaptive_halt=False, return_aux=True)
    cond_all: torch.Tensor = aux["cond_all"]  # (B, T, D)
    certs: torch.Tensor = aux["certainties"]  # (B, T)
    bsz, n_ticks, d_cond = cond_all.shape
    device = x68.device

    flow_dw_flat: Any = None
    if isinstance(delta_w, EmbodiedDeltaW):
        if delta_w.gate_spec is not None:
            fc = delta_w.gate_spec.eval_flow_couple_torch(aux["s_vec"])
            delta_w = delta_w.bind_flow_scale(fc)
        flow_dw_flat = _expand_delta_w_for_ticks(delta_w, bsz, n_ticks)

    x1 = (
        target_chunk.reshape(bsz, flow_head.config.chunk_dim).to(torch.float32)
        if is_standardized
        else flow_head.standardize(target_chunk)
    )  # (B, 32)
    if x0 is None:
        x0 = torch.randn_like(x1)
    if t_flow is None:
        t_flow = torch.rand((bsz, 1), dtype=x1.dtype, device=device)
    elif t_flow.ndim == 1:
        t_flow = t_flow.unsqueeze(-1)

    # Share exact (x0, t_flow) across all ticks so tick selection reflects true conditioning quality
    x0_exp = x0.unsqueeze(1).expand(bsz, n_ticks, flow_head.config.chunk_dim).reshape(bsz * n_ticks, -1)
    x1_exp = x1.unsqueeze(1).expand(bsz, n_ticks, flow_head.config.chunk_dim).reshape(bsz * n_ticks, -1)
    t_exp = t_flow.unsqueeze(1).expand(bsz, n_ticks, 1).reshape(bsz * n_ticks, 1)
    cond_flat = cond_all.reshape(bsz * n_ticks, d_cond)

    per_bt_flat, _ = flow_head.compute_flow_loss(
        cond_flat,
        x1_exp,
        x0=x0_exp,
        t_flow=t_exp,
        is_standardized=True,
        delta_w=flow_dw_flat,
    )
    loss_bt = per_bt_flat.view(bsz, n_ticks)

    with torch.no_grad():
        tick_eps = torch.arange(n_ticks, device=device, dtype=loss_bt.dtype).unsqueeze(0) * 1e-5
        t1_idx = (loss_bt.detach() + tick_eps).argmin(dim=1)
        t2_idx = certs.detach().argmax(dim=1)

    batch_idx = torch.arange(bsz, device=device)
    loss_t1 = loss_bt[batch_idx, t1_idx]
    loss_t2 = loss_bt[batch_idx, t2_idx]
    mid_idx = max(0, n_ticks // 2 - 1)
    two_point = (
        0.55 * 0.5 * (loss_t1 + loss_t2)
        + float(final_tick_weight) * loss_bt[:, -1]
        + 0.10 * loss_bt[:, mid_idx]
    )

    if sample_weights is not None:
        sw = sample_weights.to(device=device, dtype=two_point.dtype)
        flow_loss = (two_point * sw).sum() / sw.sum().clamp(min=1e-6)
    else:
        flow_loss = two_point.mean()

    # Epistemic certainty calibration: C_t ~ exp(-scale * loss_bt)
    with torch.no_grad():
        c_target = torch.exp(-float(cert_loss_scale) * loss_bt.detach()).clamp(0.05, 0.98)

    cert_loss = F.mse_loss(certs, c_target)
    total_loss = flow_loss + float(cert_weight) * cert_loss

    stats: dict[str, Any] = {
        "total_loss": float(total_loss.detach().item()),
        "flow_loss": float(flow_loss.detach().item()),
        "cert_loss": float(cert_loss.detach().item()),
        "mean_t1": float((t1_idx.float() + 1.0).mean().item()),
        "mean_t2": float((t2_idx.float() + 1.0).mean().item()),
        "loss_per_tick": loss_bt.detach().mean(dim=0).cpu().tolist(),
        "cert_per_tick": certs.detach().mean(dim=0).cpu().tolist(),
    }
    return total_loss, stats


def _barrier_penalty_from_scan(
    vx_mean: torch.Tensor,
    dx_int: torch.Tensor,
    obs: torch.Tensor,
    *,
    h_climbable: float = 0.09,
) -> torch.Tensor:
    """Differentiable directional tall-wall barrier cost using public terrain scan `obs[22:28]`.

    `TERRAIN_SCAN_OFFSETS = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.2]`.
    `obs[22:28] * 2.0` is physical surface height in meters. Normal calibrated course
    obstacles have `h <= 0.065`, so `relu(h - 0.09)` is strictly zero on normal courses
    and fires strongly when a tall wall (`h >= 0.12m`) blocks either front or rear.
    """
    scan_h = obs[..., 22:28].to(torch.float32) * 2.0
    excess = F.relu(scan_h - float(h_climbable))  # (..., 6)
    wall_rear = excess[..., 0]  # -0.5m
    ahead_weights = torch.tensor([1.0, 0.90, 0.72, 0.50], dtype=torch.float32, device=obs.device)
    wall_ahead = (excess[..., 2:6] * ahead_weights).max(dim=-1).values

    # Lookahead velocity + integrated displacement toward blocked direction
    move_right = F.relu(vx_mean + 0.05) + 2.0 * F.relu(dx_int)
    move_left = F.relu(-vx_mean + 0.05) + 2.0 * F.relu(-dx_int)
    return 32.0 * (move_right * wall_ahead + move_left * wall_rear)


def compute_world_model_mpc_cost(
    poses: torch.Tensor,
    chunks: torch.Tensor,
    obs: torch.Tensor,
    *,
    z_score: float | torch.Tensor = 0.0,
    dt: float = 1.0 / 60.0,
) -> dict[str, torch.Tensor]:
    """Evaluate physical trajectory cost from M6 decoded poses `(..., H, 10)` and public `obs`."""
    torso_y = poses[..., 0]
    vx_seq = poses[..., 1]
    sin_th = poses[..., 3]
    omega = poses[..., 5]

    vx_mean = vx_seq.mean(dim=-1)
    dx_int = (vx_seq * float(dt)).sum(dim=-1)

    zs = torch.as_tensor(z_score, dtype=torch.float32, device=poses.device)
    caution = ((zs - 1.5) / 3.5).clamp(0.0, 1.0)

    barrier_cost = _barrier_penalty_from_scan(vx_mean, dx_int, obs)
    stab_cost = (1.0 + 2.0 * caution) * (
        sin_th.pow(2).mean(dim=-1)
        + 0.08 * omega.pow(2).mean(dim=-1)
        + 2.5 * F.relu(0.56 - torso_y).pow(2).mean(dim=-1)
    )
    effort_cost = (0.04 + 0.14 * caution) * chunks.pow(2).mean(dim=(-2, -1))

    rel_food_x = obs[..., 20].to(torch.float32)
    goal_dir = torch.tanh(4.0 * rel_food_x)
    # When rel_food_x is near 0 (fork), gently prefer decisive motion over stalling
    is_fork = (rel_food_x.abs() < 0.08).to(torch.float32)
    fork_escape_bonus = -0.55 * is_fork * vx_mean.abs()
    goal_cost = -1.8 * goal_dir * vx_mean + fork_escape_bonus

    total_cost = barrier_cost + stab_cost + effort_cost + goal_cost
    return {
        "total_cost": total_cost,
        "barrier_cost": barrier_cost,
        "stab_cost": stab_cost,
        "effort_cost": effort_cost,
        "goal_cost": goal_cost,
        "vx_mean": vx_mean,
        "dx_int": dx_int,
    }


@torch.no_grad()
def score_chunks_with_world_model(
    wm: LatentWorldModel,
    z_t: torch.Tensor,
    chunks: torch.Tensor,
    obs: torch.Tensor | np.ndarray,
    *,
    z_score: float = 0.0,
    dt: float = 1.0 / 60.0,
) -> dict[str, Any]:
    """Run H=8 Latent-Rollout MPC over K candidate chunks `(K, 8, 4)` via frozen M6."""
    if chunks.ndim != 3:
        raise ValueError(f"Expected chunks shape (K, H, 4), got {tuple(chunks.shape)}")
    k_cand = chunks.shape[0]
    z0 = z_t.to(torch.float32).reshape(1, -1).expand(k_cand, -1)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=z0.device)

    z_roll = wm.rollout_latent(z0, chunks.to(torch.float32))
    poses = wm.decode_pose(z_roll)  # (K, H, 10)

    costs = compute_world_model_mpc_cost(poses, chunks, obs_t, z_score=z_score, dt=dt)
    best_idx = int(torch.argmin(costs["total_cost"]).item())
    return {
        "best_idx": best_idx,
        "best_chunk": chunks[best_idx],
        "costs": costs["total_cost"],
        "barrier_costs": costs["barrier_cost"],
        "stab_costs": costs["stab_cost"],
        "vx_means": costs["vx_mean"],
        "dx_ints": costs["dx_int"],
        "poses": poses,
    }


def latent_gradient_refine(
    wm: LatentWorldModel,
    z_t: torch.Tensor,
    chunk: torch.Tensor,
    obs: torch.Tensor | np.ndarray,
    *,
    z_score: float = 0.0,
    n_steps: int = 6,
    lr: float = 0.14,
    prox_weight: float = 0.08,
    dt: float = 1.0 / 60.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiably refine an action chunk `(H, 4)` by backpropagating through `wm.rollout_latent -> wm.decode_pose`.

    Freezes `wm` parameters transiently with `requires_grad=False`? No — leaves `wm` parameters
    untouched and computes gradients strictly w.r.t. the action parameterization `u`.
    """
    z0 = z_t.detach().to(torch.float32).reshape(1, -1)
    chunk_ref = chunk.detach().to(torch.float32)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=z0.device)
    u = torch.atanh(chunk_ref.clamp(-0.97, 0.97)).clone().detach().requires_grad_(True)

    wm_req_grads = [p.requires_grad for p in wm.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)

    init_cost = 0.0
    final_cost = 0.0
    first_grad_norm = 0.0
    try:
        for step_i in range(max(1, int(n_steps))):
            if u.grad is not None:
                u.grad.zero_()
            act = torch.tanh(u)
            z_roll = wm.rollout_latent(z0, act.unsqueeze(0))
            poses = wm.decode_pose(z_roll).squeeze(0)
            c_dict = compute_world_model_mpc_cost(poses, act, obs_t, z_score=z_score, dt=dt)
            prox = float(prox_weight) * ((act - chunk_ref) ** 2).mean()
            loss = c_dict["total_cost"] + prox
            loss.backward()

            g = u.grad
            assert g is not None
            g_norm = float(g.norm().item())
            if step_i == 0:
                init_cost = float(loss.detach().item())
                first_grad_norm = g_norm
            with torch.no_grad():
                u.sub_(float(lr) * g.clamp(-5.0, 5.0))
            final_cost = float(loss.detach().item())

        with torch.no_grad():
            refined = torch.tanh(u).clamp(-1.0, 1.0)
            z_roll = wm.rollout_latent(z0, refined.unsqueeze(0))
            poses = wm.decode_pose(z_roll).squeeze(0)
            c_end = compute_world_model_mpc_cost(poses, refined, obs_t, z_score=z_score, dt=dt)
            final_cost = float((c_end["total_cost"] + float(prox_weight) * ((refined - chunk_ref) ** 2).mean()).item())
    finally:
        for p, req in zip(wm.parameters(), wm_req_grads):
            p.requires_grad_(req)

    return refined.detach(), {
        "init_cost": init_cost,
        "final_cost": final_cost,
        "first_grad_norm": first_grad_norm,
        "cost_drop": init_cost - final_cost,
    }


class EmbodiedPolicy(nn.Module):
    """Full M7 Policy combining EmbodiedSyncCTM + 4-step FlowActionHead."""

    def __init__(
        self,
        ctm_config: EmbodiedSyncCTMConfig | None = None,
        flow_config: FlowActionConfig | None = None,
    ) -> None:
        super().__init__()
        c_cfg = ctm_config or EmbodiedSyncCTMConfig()
        f_cfg = flow_config or FlowActionConfig(d_cond=c_cfg.d_model)
        if f_cfg.d_cond != c_cfg.d_model:
            raise ValueError(f"d_cond ({f_cfg.d_cond}) must match ctm d_model ({c_cfg.d_model})")
        self.ctm = EmbodiedSyncCTM(c_cfg)
        self.flow_head = FlowActionHead(f_cfg)
        self._np_cache_sig: list[int] | None = None
        self._np_cache: dict[str, Any] | None = None
        self._tracked_tensors: tuple[torch.Tensor, ...] | None = None
        self._x68_buf = np.empty(c_cfg.input_dim, dtype=np.float32)
        self._wm_cache_sig: list[int] | None = None
        self._wm_cache: dict[str, Any] | None = None
        self._wm_tracked: tuple[torch.Tensor, ...] | None = None

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _np_lin(layer: nn.Linear) -> tuple[np.ndarray, np.ndarray | None]:
        wt = layer.weight.detach().numpy().T.copy()
        b = layer.bias.detach().numpy().copy() if layer.bias is not None else None
        return wt, b

    @staticmethod
    def _np_ln(layer: nn.LayerNorm) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            layer.weight.detach().numpy().copy(),
            layer.bias.detach().numpy().copy(),
            float(layer.eps),
        )

    _F32_ONE = np.float32(1.0)
    _F32_HALF = np.float32(0.5)
    _F32_M60 = np.float32(-60.0)
    _F32_P60 = np.float32(60.0)
    _F32_RO_GATE = np.float32(0.35)
    _F32_EPS5 = np.float32(1e-5)
    _MPC_SCAN_WEIGHTS = np.array([1.0, 0.90, 0.72, 0.50], dtype=np.float32)

    @staticmethod
    def _apply_lin_np(x: np.ndarray, lb: tuple[np.ndarray, np.ndarray | None]) -> np.ndarray:
        y = x @ lb[0]
        if lb[1] is not None:
            y += lb[1]
        return y

    @staticmethod
    def _ln1d_np(x: np.ndarray, ln: tuple[np.ndarray, np.ndarray, float], inv_n: float) -> np.ndarray:
        w, b, eps = ln
        d = x - np.float32(float(np.add.reduce(x)) * inv_n)
        inv_sd = np.float32(1.0 / math.sqrt(float(np.dot(d, d)) * inv_n + eps))
        return (d * inv_sd) * w + b

    @staticmethod
    def _apply_ln_np(x: np.ndarray, ln: tuple[np.ndarray, np.ndarray, float], inv_d: np.float32 | None = None) -> np.ndarray:
        w, b, _eps = ln
        id_f = inv_d if inv_d is not None else np.float32(1.0 / float(x.shape[-1]))
        d = x - np.add.reduce(x, axis=-1, keepdims=True) * id_f
        v = np.add.reduce(d * d, axis=-1, keepdims=True) * id_f
        return d * (w / np.sqrt(v + EmbodiedPolicy._F32_EPS5)) + b

    @staticmethod
    def _silu_np(x: np.ndarray) -> np.ndarray:
        hx = EmbodiedPolicy._F32_HALF * x
        return hx * (EmbodiedPolicy._F32_ONE + np.tanh(hx))

    def _sync_np_cache(self, wm: LatentWorldModel | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if self.training or self.ctm.in_mean.device.type != "cpu":
            return None, None
        if self._tracked_tensors is None:
            self._tracked_tensors = tuple(self.parameters()) + tuple(self.buffers())
        c = self.ctm
        fh = self.flow_head
        cfg_sig = (
            c.config.default_certainty_threshold,
            c.config.default_min_halt_ticks,
            c.config.default_halt_patience,
            c.config.cond_stability_tol,
            c.config.default_max_ticks,
            fh.config.n_flow_steps,
        )
        ver_sum = 0
        for t in self._tracked_tensors:
            ver_sum += t._version
        sig = (ver_sum, cfg_sig)
        if self._np_cache is None or self._np_cache_sig != sig:
            fh_film1_w = fh.film1.weight.detach().numpy().T.copy()  # (D+4, 2*H)
            fh_film1_b = fh.film1.bias.detach().numpy().copy()
            fh_film2_w = fh.film2.weight.detach().numpy().T.copy()
            fh_film2_b = fh.film2.bias.detach().numpy().copy()
            fh_time_w = fh.time_proj.weight.detach().numpy().T.copy()
            fh_time_b = fh.time_proj.bias.detach().numpy().copy()
            d_c = c.config.d_model
            tf_table = np.array(
                [
                    [
                        math.sin(math.pi * (s / float(fh.config.n_flow_steps))),
                        math.cos(math.pi * (s / float(fh.config.n_flow_steps))),
                        math.sin(2.0 * math.pi * (s / float(fh.config.n_flow_steps))),
                        math.cos(2.0 * math.pi * (s / float(fh.config.n_flow_steps))),
                    ]
                    for s in range(fh.config.n_flow_steps)
                ],
                dtype=np.float32,
            )
            self._np_cache = {
                "D": c.config.d_model,
                "G": c.config.n_sync_groups,
                "Dg": c.config.d_model // c.config.n_sync_groups,
                "M": c.config.history_len,
                "leak": c.config.leak,
                "one_minus_leak": 1.0 - c.config.leak,
                "bound_scale": c.config.bound_scale,
                "inv_bound": 1.0 / c.config.bound_scale,
                "sync_ctrl_bound": c.config.sync_ctrl_bound,
                "tau": c.config.default_certainty_threshold,
                "min_t": c.config.default_min_halt_ticks,
                "patience": c.config.default_halt_patience,
                "cond_tol": c.config.cond_stability_tol,
                "in_mean": c.in_mean.detach().numpy().copy(),
                "in_std": c.in_std.detach().numpy().copy(),
                "inv_in_std": (1.0 / c.in_std.detach().numpy()).astype(np.float32, copy=True),
                "prelude_proj": self._np_lin(c.prelude_proj),
                "prelude_norm": self._np_ln(c.prelude_norm),
                "h_init": c.h_init.detach().numpy().copy(),
                "core_norm1": self._np_ln(c.core.norm1),
                "core_x_scale": c.core.x_scale.detach().numpy().copy(),
                "core_fc1_in": self._np_lin(c.core.fc1_in),
                "core_fc1_out": self._np_lin(c.core.fc1_out),
                "core_norm2": self._np_ln(c.core.norm2),
                "core_fc2_in": self._np_lin(c.core.fc2_in),
                "core_fc2_out": self._np_lin(c.core.fc2_out),
                "nlm_norm": self._np_ln(c.nlm.in_norm),
                "nlm_w1": c.nlm.w1.detach().numpy().copy(),
                "nlm_b1": c.nlm.b1.detach().numpy().copy(),
                "nlm_w2": c.nlm.w2.detach().numpy().copy(),
                "nlm_b2": c.nlm.b2.detach().numpy().copy(),
                "sync_gamma": c.synchrony.decay_factors(torch.float32).squeeze(0).detach().numpy().copy(),
                "triu_flat": (c.synchrony.triu_rows * c.config.n_sync_groups + c.synchrony.triu_cols).detach().numpy().copy(),
                "triu_norm": self._np_ln(c.synchrony.triu_norm),
                "sync_ctrl_fc1": self._np_lin(c.sync_ctrl[0]),
                "sync_ctrl_fc2": self._np_lin(c.sync_ctrl[2]),
                "ctrl_scale": c.ctrl_scale.detach().numpy().copy(),
                "ro_both_w": np.concatenate([c.sync_readout.proj[0].weight.detach().numpy().T, c.sync_readout.gate.weight.detach().numpy().T], axis=1).copy(),
                "ro_both_b": np.concatenate([c.sync_readout.proj[0].bias.detach().numpy(), c.sync_readout.gate.bias.detach().numpy()]).copy(),
                "ro_fc2": self._np_lin(c.sync_readout.proj[2]),
                "ro_scale": c.sync_readout.out_scale.detach().numpy().copy(),
                "cert_fc1": self._np_lin(c.cert_head[0]),
                "cert_fc2": self._np_lin(c.cert_head[2]),
                "cert_fc2_w1d": c.cert_head[2].weight.detach().numpy().reshape(-1).copy(),
                "cert_fc2_b0": float(c.cert_head[2].bias.detach().reshape(()).item()),
                "tol_sq_D": float(c.config.cond_stability_tol * c.config.cond_stability_tol * c.config.d_model),
                # FlowActionHead (pre-split FiLM & precomputed time projections)
                "n_flow_steps": fh.config.n_flow_steps,
                "cdim": fh.config.chunk_dim,
                "h_flow": fh.config.hidden_dim,
                "H": fh.config.horizon,
                "A": fh.config.action_dim,
                "act_mean": fh.act_mean.detach().numpy().copy(),
                "act_std": fh.act_std.detach().numpy().copy(),
                "fh_in_proj": self._np_lin(fh.in_proj),
                "fh_time_bias": (tf_table @ fh_time_w + fh_time_b).astype(np.float32),
                "fh_in_bt": ((tf_table @ fh_time_w + fh_time_b) + fh.in_proj.bias.detach().numpy()).astype(np.float32),
                "fh_norm1": self._np_ln(fh.norm1),
                "fh_film1_cw": fh_film1_w[:d_c, :].copy(),
                "fh_film1_cb": fh_film1_b.copy(),
                "fh_film1_t": (tf_table @ fh_film1_w[d_c:, :]).astype(np.float32),
                "fh_b1_in": self._np_lin(fh.block1_in),
                "fh_b1_out": self._np_lin(fh.block1_out),
                "fh_norm2": self._np_ln(fh.norm2),
                "fh_film2_cw": fh_film2_w[:d_c, :].copy(),
                "fh_film2_cb": fh_film2_b.copy(),
                "fh_film2_t": (tf_table @ fh_film2_w[d_c:, :]).astype(np.float32),
                "fh_b2_in": self._np_lin(fh.block2_in),
                "fh_b2_out": self._np_lin(fh.block2_out),
                "fh_out_norm": self._np_ln(fh.out_norm),
                "fh_out_proj": self._np_lin(fh.out_proj),
                "tf_table": tf_table,
            }
            _sg = self._np_cache["sync_gamma"]
            _G = self._np_cache["G"]
            _D = self._np_cache["D"]
            _M = self._np_cache["M"]
            _b_acc = np.zeros((_G, _G), dtype=np.float32)
            _inv_sb: list[np.ndarray] = []
            for _ in range(max(24, int(c.config.default_max_ticks))):
                _b_acc = _sg * _b_acc + np.float32(1.0)
                _inv_sb.append((np.float32(1.0) / np.sqrt(_b_acc + np.float32(1e-6))).astype(np.float32, copy=True))
            self._np_cache["sync_inv_sqrt_beta"] = tuple(_inv_sb)
            self._np_cache["hist_buf"] = np.zeros((_D, _M), dtype=np.float32)
            self._np_cache["alpha_buf"] = np.zeros((_G, _G), dtype=np.float32)
            self._np_cache["zero_svec"] = np.zeros(len(self._np_cache["triu_flat"]), dtype=np.float32)
            self._np_cache_sig = sig

        wm_cache: dict[str, Any] | None = None
        if wm is not None and not wm.training and wm.obs_mean.device.type == "cpu":
            if self._wm_tracked is None:
                self._wm_tracked = tuple(wm.parameters()) + tuple(wm.buffers())
            wsig = 0
            for t in self._wm_tracked:
                wsig += t._version
            if self._wm_cache is None or self._wm_cache_sig != wsig:
                self._wm_cache = {
                    "D": int(wm.config.latent_dim),
                    "pred_both_w": np.concatenate([wm.predictor.lin.weight.detach().numpy().T, wm.predictor.mlp.fc1.weight.detach().numpy().T], axis=1).copy(),
                    "pred_both_b": np.concatenate([wm.predictor.lin.bias.detach().numpy(), wm.predictor.mlp.fc1.bias.detach().numpy()]).copy(),
                    "pred_fc2": self._np_lin(wm.predictor.mlp.fc2),
                    "pred_fc3": self._np_lin(wm.predictor.mlp.fc3),
                    "pose_fc1": self._np_lin(wm.pose_decoder.fc1),
                    "pose_fc2": self._np_lin(wm.pose_decoder.fc2),
                    "pose_fc3": self._np_lin(wm.pose_decoder.fc3),
                }
                self._wm_cache_sig = wsig
            wm_cache = self._wm_cache
        return self._np_cache, wm_cache

    @staticmethod
    def _apply_dw_1d_np(
        u: np.ndarray,
        u_mat: np.ndarray | None,
        vt_mat: np.ndarray | None,
        w_vec: np.ndarray | None,
        scale: np.float32,
        fast_pair: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray | None:
        acc: np.ndarray | None = None
        if u_mat is not None and vt_mat is not None and w_vec is not None and w_vec.size > 0:
            acc = ((u @ vt_mat) * (w_vec * scale)) @ u_mat
        if fast_pair is not None:
            fa_t, fb_t = fast_pair
            fd = (u @ fb_t) @ fa_t
            acc = fd if acc is None else (acc + fd)
        return acc

    def _act_with_mpc_np(
        self,
        pc: dict[str, Any],
        wc: dict[str, Any] | None,
        z_t_np: np.ndarray,
        r1_np: np.ndarray,
        surp: dict[str, float],
        obs_np: np.ndarray,
        act_prev_np: np.ndarray,
        *,
        num_samples: int,
        adaptive_halt: bool,
        max_ticks: int | None,
        noise_np: np.ndarray | None,
        temperature: float,
        use_mpc: bool,
        return_stages: bool = True,
        dw_np: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x68 = self._x68_buf
        x68[:28] = obs_np
        x68[28:32] = np.clip(act_prev_np, -1.0, 1.0)
        x68[32:48] = z_t_np
        x68[48:64] = np.clip(r1_np, -4.0, 4.0)
        s1_v = float(surp.get("s_1", 0.0))
        s3_v = float(surp.get("s_3", 0.0))
        z1_v = float(surp.get("z_1", 0.0))
        zs_val = float(surp.get("z_score", 0.0))
        x68[64] = math.log1p(s1_v if s1_v > 0.0 else 0.0)
        x68[65] = math.log1p(s3_v if s3_v > 0.0 else 0.0)
        x68[66] = max(-1.0, min(4.0, z1_v * 0.2))
        x68[67] = max(-1.0, min(4.0, zs_val * 0.2))
        x_norm = (x68 - pc["in_mean"]) * pc["inv_in_std"]
        x_anchor = self._ln1d_np(self._apply_lin_np(x_norm, pc["prelude_proj"]), pc["prelude_norm"], 1.0 / float(pc["D"]))

        D = pc["D"]
        G = pc["G"]
        Dg = pc["Dg"]
        M = pc["M"]
        ticks = int(self.ctm.config.default_max_ticks if max_ticks is None else max_ticks)
        tau = pc["tau"]
        min_t = pc["min_t"]
        patience = pc["patience"]
        tol = pc["cond_tol"]

        h = pc["h_init"].copy()
        hist = pc["hist_buf"]
        hist.fill(0.0)
        alpha = pc["alpha_buf"]
        alpha.fill(0.0)
        sync_inv_sqrt_beta = pc["sync_inv_sqrt_beta"]
        beta = None
        ctrl_mod = None
        triu_len = len(pc["triu_flat"])
        prev_s_vec = pc["zero_svec"]
        best_cert = -1.0
        best_cond = h
        best_s_mat = alpha
        best_s_vec = prev_s_vec
        prev_cond = None
        streak = 0
        halted = False
        halt_ticks = ticks
        selected_cond = None
        selected_s_mat = None
        selected_s_vec = prev_s_vec
        selected_cert = 0.0

        early_act_sum = 0.0
        early_cnt = 0
        late_act_sum = 0.0
        late_cnt = 0

        inv_sqrt_dg = 1.0 / math.sqrt(float(Dg))
        inv_D = 1.0 / float(D)
        inv_D32 = np.float32(inv_D)
        inv_T = 1.0 / float(triu_len)
        inv_T32 = np.float32(inv_T)
        c_norm1_w, c_norm1_b, c_norm1_eps = pc["core_norm1"]
        c_norm2_w, c_norm2_b, c_norm2_eps = pc["core_norm2"]
        nlm_nw, nlm_nb, nlm_neps = pc["nlm_norm"]
        tn_w, tn_b, tn_eps = pc["triu_norm"]
        c_xscale = pc["core_x_scale"]
        c_fc1i = pc["core_fc1_in"]
        c_fc1o = pc["core_fc1_out"]
        c_fc2i = pc["core_fc2_in"]
        c_fc2o = pc["core_fc2_out"]
        oml = pc["one_minus_leak"]
        bs = pc["bound_scale"]
        ibs = pc["inv_bound"]
        nlm_w1 = pc["nlm_w1"]
        nlm_b1 = pc["nlm_b1"]
        nlm_w2 = pc["nlm_w2"]
        nlm_b2 = pc["nlm_b2"]
        s_gamma = pc["sync_gamma"]
        triu_flat = pc["triu_flat"]
        sc_fc1 = pc["sync_ctrl_fc1"]
        sc_fc2 = pc["sync_ctrl_fc2"]
        c_scale = pc["ctrl_scale"]
        sc_bnd = pc["sync_ctrl_bound"]
        ro_both_w = pc["ro_both_w"]
        ro_both_b = pc["ro_both_b"]
        ro_fc2 = pc["ro_fc2"]
        ro_scale = pc["ro_scale"]
        ce_fc1_w, ce_fc1_b = pc["cert_fc1"]
        ce_fc1_wc = ce_fc1_w[:D, :]
        ce_fc1_ws = ce_fc1_w[D:, :]
        ce_fc2_w1d = pc["cert_fc2_w1d"]
        ce_fc2_b0 = pc["cert_fc2_b0"]
        tol_sq_D = pc["tol_sq_D"]

        c_fc1i_w, c_fc1i_b = c_fc1i
        c_fc1o_w, c_fc1o_b = c_fc1o
        c_fc2i_w, c_fc2i_b = c_fc2i
        c_fc2o_w, c_fc2o_b = c_fc2o
        sc_fc1_w, sc_fc1_b = sc_fc1
        sc_fc2_w, sc_fc2_b = sc_fc2
        ro_fc2_w, ro_fc2_b = ro_fc2
        f32_half = np.float32(0.5)
        f32_one = np.float32(1.0)
        f32_oml = np.float32(oml)
        f32_bs = np.float32(bs)
        f32_ibs = np.float32(ibs)
        f32_scb = np.float32(sc_bnd)
        f32_inv_scb = np.float32(1.0 / sc_bnd)
        f32_eps6 = np.float32(1e-6)
        f32_isdg = np.float32(inv_sqrt_dg)
        f32_ro_scale = np.float32(0.175)
        np_tanh = np.tanh
        np_dot = np.dot
        np_add_reduce = np.add.reduce

        dw_kind = dw_np["kind"] if dw_np is not None else None
        emb_gate = dw_np.get("gate") if dw_kind == "embodied" else None
        if emb_gate is not None:
            eg_pb = emb_gate["phase_bias"]
            eg_spw = emb_gate["s_proj_wt"]
            eg_spb = emb_gate["s_proj_b"]
            eg_sscale = np.float32(emb_gate["s_scale"])

        if dw_kind == "embodied" and not dw_np["zero_core"]:
            dw_comm = dw_np["commutative_mode"]
            dw_fc1_u = dw_np["fc1_u"]
            dw_fc1_vt = dw_np["fc1_vt"]
            dw_fc2_u = dw_np["fc2_u"]
            dw_fc2_vt = dw_np["fc2_vt"]
            dw_fc1_mat = dw_np["fc1_mat"]
            dw_fc2_mat = dw_np["fc2_mat"]
            dw_w1 = dw_np["w1"]
            dw_w2 = dw_np["w2"]
            dw_fast_fc1 = dw_np["fast_fc1"]
            dw_fast_fc2 = dw_np["fast_fc2"]
            dw_fast_fc1_mat = dw_np["fast_fc1_mat"]
            dw_fast_fc2_mat = dw_np["fast_fc2_mat"]
        else:
            dw_comm = False
            dw_fc1_u = dw_fc1_vt = dw_fc2_u = dw_fc2_vt = None
            dw_fc1_mat = dw_fc2_mat = None
            dw_w1 = dw_w2 = None
            dw_fast_fc1 = dw_fast_fc2 = None
            dw_fast_fc1_mat = dw_fast_fc2_mat = None

        x_anchor_scaled = c_xscale * x_anchor + c_norm1_b
        for tick in range(1, ticks + 1):
            h_in = h if ctrl_mod is None else (h + ctrl_mod)
            d_n1 = h_in - np_add_reduce(h_in) * inv_D32
            u1 = (d_n1 * np.float32(1.0 / math.sqrt(float(np_dot(d_n1, d_n1)) * inv_D + c_norm1_eps))) * c_norm1_w + x_anchor_scaled
            z1_a = u1 @ c_fc1i_w + c_fc1i_b
            hz1 = f32_half * z1_a
            d1 = (hz1 * (f32_one + np_tanh(hz1))) @ c_fc1o_w + c_fc1o_b

            g1 = f32_one
            g2 = f32_one
            if dw_kind == "legacy_ab":
                d1 = d1 + (u1 @ dw_np["b_t"]) @ dw_np["a_t"]
            elif dw_kind == "embodied" and not dw_np["zero_core"]:
                if emb_gate is not None:
                    pb_row = eg_pb[0 if tick <= 3 else 1]
                    if tick == 1:
                        st0 = float(eg_spb[0])
                        st1 = float(eg_spb[1])
                    else:
                        st_raw = prev_s_vec @ eg_spw
                        st0 = float(st_raw[0]) + float(eg_spb[0])
                        st1 = float(st_raw[1]) + float(eg_spb[1])
                    es_f = float(eg_sscale)
                    gl0 = float(pb_row[0]) + es_f * math.tanh(st0)
                    gl1 = float(pb_row[1]) + es_f * math.tanh(st1)
                    g1 = np.float32(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, gl0)))))
                    g2 = np.float32(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, gl1)))))
                if dw_comm:
                    if dw_fc1_u is not None and dw_fc1_vt is not None:
                        p = u1 @ dw_fc1_vt
                        if dw_w1 is not None:
                            d1 = d1 + (p * (dw_w1 * f32_half)) @ dw_fc1_u
                        if dw_w2 is not None:
                            d1 = d1 + (p * (dw_w2 * f32_half)) @ dw_fc1_u
                    if dw_fast_fc1_mat is not None:
                        d1 += u1 @ dw_fast_fc1_mat
                else:
                    if dw_fc1_mat is not None:
                        d1 += (u1 @ dw_fc1_mat) * g1
                    if dw_fast_fc1_mat is not None:
                        d1 += u1 @ dw_fast_fc1_mat

            h_mid = f32_oml * h_in + f32_bs * np_tanh(d1 * f32_ibs)
            d_n2 = h_mid - np_add_reduce(h_mid) * inv_D32
            u2 = (d_n2 * np.float32(1.0 / math.sqrt(float(np_dot(d_n2, d_n2)) * inv_D + c_norm2_eps))) * c_norm2_w + c_norm2_b
            z2_a = u2 @ c_fc2i_w + c_fc2i_b
            hz2 = f32_half * z2_a
            d2 = (hz2 * (f32_one + np_tanh(hz2))) @ c_fc2o_w + c_fc2o_b
            if dw_kind == "embodied" and not dw_np["zero_core"]:
                if dw_comm:
                    if dw_fc2_u is not None and dw_fc2_vt is not None:
                        p2 = u2 @ dw_fc2_vt
                        if dw_w1 is not None:
                            d2 += (p2 * (dw_w1 * f32_half)) @ dw_fc2_u
                        if dw_w2 is not None:
                            d2 += (p2 * (dw_w2 * f32_half)) @ dw_fc2_u
                    if dw_fast_fc2_mat is not None:
                        d2 += u2 @ dw_fast_fc2_mat
                else:
                    if dw_fc2_mat is not None:
                        d2 += (u2 @ dw_fc2_mat) * g2
                    if dw_fast_fc2_mat is not None:
                        d2 += u2 @ dw_fast_fc2_mat

            h_next = h_mid + f32_bs * np_tanh(d2 * f32_ibs)
            dh = h_next - h
            step_rms = math.sqrt(float(np_dot(dh, dh)) * inv_D)
            if tick <= 3:
                early_act_sum += step_rms
                early_cnt += 1
            else:
                late_act_sum += step_rms
                late_cnt += 1
            h = h_next

            d_an = h - np_add_reduce(h) * inv_D32
            a_norm = (d_an * np.float32(1.0 / math.sqrt(float(np_dot(d_an, d_an)) * inv_D + nlm_neps))) * nlm_nw + nlm_nb
            hist[:, :-1] = hist[:, 1:]
            hist[:, -1] = a_norm
            z_ha = (hist[:, None, :] @ nlm_w1)[:, 0, :] + nlm_b1
            hza = f32_half * z_ha
            hid = hza * (f32_one + np_tanh(hza))
            z_nlm = np_tanh((hid[:, None, :] @ nlm_w2[:, :, None])[:, 0, 0] + nlm_b2)

            z_grp = z_nlm.reshape(G, Dg)
            c_mat = (z_grp @ z_grp.T) * f32_isdg
            if tick == 1:
                alpha[:] = c_mat
            else:
                alpha *= s_gamma
                alpha += c_mat
            if tick <= len(sync_inv_sqrt_beta):
                s_mat = alpha * sync_inv_sqrt_beta[tick - 1]
            else:
                if beta is None:
                    beta = np.zeros((G, G), dtype=np.float32)
                    for _ in range(tick - 1):
                        beta = s_gamma * beta + f32_one
                beta = s_gamma * beta + f32_one
                s_mat = alpha / np.sqrt(beta + f32_eps6)
            sv_raw = s_mat.ravel()[triu_flat]
            d_sv = sv_raw - np_add_reduce(sv_raw) * inv_T32
            s_vec = (d_sv * np.float32(1.0 / math.sqrt(float(np_dot(d_sv, d_sv)) * inv_T + tn_eps))) * tn_w + tn_b
            prev_s_vec = s_vec

            z_sc = s_vec @ sc_fc1_w + sc_fc1_b
            hzsc = f32_half * z_sc
            raw_ctrl = (hzsc * (f32_one + np_tanh(hzsc))) @ sc_fc2_w + sc_fc2_b
            ctrl_mod = c_scale * f32_scb * np_tanh(raw_ctrl * f32_inv_scb)

            ro_bg = s_vec @ ro_both_w + ro_both_b
            hzro = f32_half * ro_bg[:D]
            ro_feat = (hzro * (f32_one + np_tanh(hzro))) @ ro_fc2_w + ro_fc2_b
            cond_t = h * (f32_one + f32_ro_scale * np_tanh(f32_half * ro_bg[D:])) + ro_scale * ro_feat

            z_ce = cond_t @ ce_fc1_wc + s_vec @ ce_fc1_ws + ce_fc1_b
            hzce = f32_half * z_ce
            cert_h = hzce * (f32_one + np_tanh(hzce))
            cert_logit = float(np_dot(cert_h, ce_fc2_w1d)) + ce_fc2_b0
            cert_t = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, cert_logit))))

            if adaptive_halt:
                if cert_t > best_cert:
                    best_cert = cert_t
                    best_cond = cond_t
                    best_s_mat = s_mat
                    best_s_vec = s_vec
                if prev_cond is None:
                    stable = True
                else:
                    d_c = cond_t - prev_cond
                    stable = float(np_dot(d_c, d_c)) <= tol_sq_D
                prev_cond = cond_t
                meets = cert_t >= tau
                if patience == 1:
                    ready = (tick >= min_t) and meets and stable
                else:
                    streak = (streak + 1) if (meets and stable) else (1 if meets else 0)
                    ready = (tick >= min_t) and (streak >= patience)
                if ready:
                    halted = True
                    halt_ticks = tick
                    selected_cond = cond_t
                    selected_s_mat = s_mat
                    selected_s_vec = s_vec
                    selected_cert = cert_t
                    break
            else:
                selected_cond = cond_t
                selected_s_mat = s_mat
                selected_s_vec = s_vec
                selected_cert = cert_t

        if adaptive_halt and not halted:
            selected_cond = best_cond
            selected_s_mat = best_s_mat
            selected_s_vec = best_s_vec
            selected_cert = best_cert
            halt_ticks = ticks

        assert selected_cond is not None and selected_s_mat is not None

        # 4-step FlowActionHead in batched NumPy (K, 32) with precomputed FiLM condition bias
        k = int(num_samples)
        cdim = pc["cdim"]
        hf = pc["h_flow"]
        n_steps = pc["n_flow_steps"]
        if noise_np is None:
            x = np.random.randn(k, cdim).astype(np.float32) * float(temperature)
        else:
            x = np.asarray(noise_np, dtype=np.float32).reshape(k, cdim).copy()

        dt_f = 1.0 / float(n_steps)
        stages_list: list[np.ndarray] = []
        if return_stages:
            stages_list.append(np.clip(x * pc["act_std"] + pc["act_mean"], -1.0, 1.0).reshape(k, pc["H"], pc["A"]))

        c_film1_base = selected_cond @ pc["fh_film1_cw"] + pc["fh_film1_cb"]
        c_film2_base = selected_cond @ pc["fh_film2_cw"] + pc["fh_film2_cb"]
        fh_in_bt = pc["fh_in_bt"]
        fh_f1_t = pc["fh_film1_t"]
        fh_f2_t = pc["fh_film2_t"]
        fh_in_w, _fh_in_b = pc["fh_in_proj"]
        fh_n1_w, fh_n1_b, fh_n1_eps = pc["fh_norm1"]
        fh_b1i_w, fh_b1i_b = pc["fh_b1_in"]
        fh_b1o_w, fh_b1o_b = pc["fh_b1_out"]
        fh_n2_w, fh_n2_b, fh_n2_eps = pc["fh_norm2"]
        fh_b2i_w, fh_b2i_b = pc["fh_b2_in"]
        fh_b2o_w, fh_b2o_b = pc["fh_b2_out"]
        fh_on_w, fh_on_b, fh_on_eps = pc["fh_out_norm"]
        fh_op_w, fh_op_b = pc["fh_out_proj"]
        f32_eps5 = self._F32_EPS5

        f32_one = np.float32(1.0)
        f32_half = np.float32(0.5)

        flow_couple_scale = f32_one
        if dw_kind == "embodied":
            if dw_np["flow_couple_override"] is not None:
                flow_couple_scale = np.float32(dw_np["flow_couple_override"])
            elif emb_gate is not None:
                fs_raw = float((selected_s_vec @ emb_gate["flow_s_wt"] + emb_gate["flow_s_b"])[0])
                fc_logit = max(-60.0, min(60.0, emb_gate["flow_bias"] + emb_gate["s_scale"] * math.tanh(fs_raw)))
                flow_couple_scale = np.float32(emb_gate["flow_scale_max"] / (1.0 + math.exp(-fc_logit)))

        inv_hf = np.float32(1.0 / float(hf))
        dw_fl_fused = None
        if dw_kind == "embodied":
            dw_fl_comm = dw_np["commutative_mode"]
            dw_fl_u = dw_np["flow_u"]
            dw_fl_vt = dw_np["flow_vt"]
            dw_fl_w1 = dw_np["w1"]
            dw_fl_w2 = dw_np["w2"]
            dw_fl_wf = dw_np["wf"]
            dw_fl_fast = dw_np["fast_flow"]
            dw_fl_fast_mat = dw_np["fast_flow_mat"]
            if not dw_fl_comm:
                dw_fl_mat = dw_np["flow_mat"]
                if dw_fl_mat is not None and dw_fl_fast_mat is not None:
                    dw_fl_fused = dw_fl_mat * flow_couple_scale + dw_fl_fast_mat
                elif dw_fl_mat is not None:
                    dw_fl_fused = dw_fl_mat * flow_couple_scale
                elif dw_fl_fast_mat is not None:
                    dw_fl_fused = dw_fl_fast_mat
        else:
            dw_fl_comm = False
            dw_fl_u = dw_fl_vt = dw_fl_w1 = dw_fl_w2 = dw_fl_wf = dw_fl_fast = dw_fl_fast_mat = None

        if k == 1:
            x1 = x[0]
            inv_hf_f = 1.0 / float(hf)
            dt_f32 = np.float32(dt_f)
            for s in range(n_steps):
                fh_h = x1 @ fh_in_w + fh_in_bt[s]

                tb1 = f32_half * np_tanh(c_film1_base + fh_f1_t[s])
                d_f1 = fh_h - np_add_reduce(fh_h) * inv_hf
                u1_f = (d_f1 * np.float32(1.0 / math.sqrt(float(np_dot(d_f1, d_f1)) * inv_hf_f + fh_n1_eps)) * fh_n1_w + fh_n1_b) * (f32_one + tb1[:hf]) + tb1[hf:]
                z_b1 = u1_f @ fh_b1i_w + fh_b1i_b
                hz_b1 = f32_half * z_b1
                fh_h += (hz_b1 * (f32_one + np_tanh(hz_b1))) @ fh_b1o_w + fh_b1o_b

                tb2 = f32_half * np_tanh(c_film2_base + fh_f2_t[s])
                d_f2 = fh_h - np_add_reduce(fh_h) * inv_hf
                u2_f = (d_f2 * np.float32(1.0 / math.sqrt(float(np_dot(d_f2, d_f2)) * inv_hf_f + fh_n2_eps)) * fh_n2_w + fh_n2_b) * (f32_one + tb2[:hf]) + tb2[hf:]
                z_b2 = u2_f @ fh_b2i_w + fh_b2i_b
                hz_b2 = f32_half * z_b2
                d2_f = (hz_b2 * (f32_one + np_tanh(hz_b2))) @ fh_b2o_w + fh_b2o_b
                if dw_fl_fused is not None:
                    d2_f += u2_f @ dw_fl_fused
                elif dw_kind == "embodied" and dw_fl_comm:
                    if dw_fl_u is not None and dw_fl_vt is not None:
                        pf = u2_f @ dw_fl_vt
                        half_fc = np.float32(0.5 * float(flow_couple_scale))
                        if dw_fl_w1 is not None:
                            d2_f += (pf * (dw_fl_w1 * half_fc)) @ dw_fl_u
                        if dw_fl_w2 is not None:
                            d2_f += (pf * (dw_fl_w2 * half_fc)) @ dw_fl_u
                    if dw_fl_fast_mat is not None:
                        d2_f += u2_f @ dw_fl_fast_mat
                fh_h += d2_f

                d_on = fh_h - np_add_reduce(fh_h) * inv_hf
                z_on = d_on * np.float32(1.0 / math.sqrt(float(np_dot(d_on, d_on)) * inv_hf_f + fh_on_eps)) * fh_on_w + fh_on_b
                hz_on = f32_half * z_on
                v = (hz_on * (f32_one + np_tanh(hz_on))) @ fh_op_w + fh_op_b
                x1 = x1 + dt_f32 * v
                if return_stages:
                    stages_list.append(np.clip(x1 * pc["act_std"] + pc["act_mean"], -1.0, 1.0).reshape(1, pc["H"], pc["A"]))
            chunks_np = np.clip(x1 * pc["act_std"] + pc["act_mean"], -1.0, 1.0).reshape(1, pc["H"], pc["A"])
        else:
            for s in range(n_steps):
                fh_h = x @ fh_in_w + fh_in_bt[s]

                tb1 = f32_half * np_tanh(c_film1_base + fh_f1_t[s])
                d_f1 = fh_h - np_add_reduce(fh_h, axis=-1, keepdims=True) * inv_hf
                v_f1 = np_add_reduce(d_f1 * d_f1, axis=-1, keepdims=True) * inv_hf
                u1_f = (d_f1 * (fh_n1_w / np.sqrt(v_f1 + f32_eps5)) + fh_n1_b) * (f32_one + tb1[:hf]) + tb1[hf:]
                z_b1 = u1_f @ fh_b1i_w + fh_b1i_b
                hz_b1 = f32_half * z_b1
                fh_h += (hz_b1 * (f32_one + np_tanh(hz_b1))) @ fh_b1o_w + fh_b1o_b

                tb2 = f32_half * np_tanh(c_film2_base + fh_f2_t[s])
                d_f2 = fh_h - np_add_reduce(fh_h, axis=-1, keepdims=True) * inv_hf
                v_f2 = np_add_reduce(d_f2 * d_f2, axis=-1, keepdims=True) * inv_hf
                u2_f = (d_f2 * (fh_n2_w / np.sqrt(v_f2 + f32_eps5)) + fh_n2_b) * (f32_one + tb2[:hf]) + tb2[hf:]
                z_b2 = u2_f @ fh_b2i_w + fh_b2i_b
                hz_b2 = f32_half * z_b2
                d2_f = (hz_b2 * (f32_one + np_tanh(hz_b2))) @ fh_b2o_w + fh_b2o_b
                if dw_fl_fused is not None:
                    d2_f += u2_f @ dw_fl_fused
                elif dw_kind == "embodied" and dw_fl_comm:
                    if dw_fl_u is not None and dw_fl_vt is not None:
                        pf = u2_f @ dw_fl_vt
                        half_fc = np.float32(0.5 * float(flow_couple_scale))
                        if dw_fl_w1 is not None:
                            d2_f = d2_f + (pf * (dw_fl_w1 * half_fc)) @ dw_fl_u
                        if dw_fl_w2 is not None:
                            d2_f = d2_f + (pf * (dw_fl_w2 * half_fc)) @ dw_fl_u
                    if dw_fl_fast_mat is not None:
                        d2_f += u2_f @ dw_fl_fast_mat
                fh_h += d2_f

                d_on = fh_h - np_add_reduce(fh_h, axis=-1, keepdims=True) * inv_hf
                v_on = np_add_reduce(d_on * d_on, axis=-1, keepdims=True) * inv_hf
                z_on = d_on * (fh_on_w / np.sqrt(v_on + f32_eps5)) + fh_on_b
                hz_on = f32_half * z_on
                v = (hz_on * (f32_one + np_tanh(hz_on))) @ fh_op_w + fh_op_b
                x = x + dt_f * v
                if return_stages:
                    stages_list.append(np.clip(x * pc["act_std"] + pc["act_mean"], -1.0, 1.0).reshape(k, pc["H"], pc["A"]))
            chunks_np = np.clip(x * pc["act_std"] + pc["act_mean"], -1.0, 1.0).reshape(k, pc["H"], pc["A"])
        stages_np = np.stack(stages_list, axis=1) if return_stages else None

        costs_t = None
        poses_t = None
        best_idx = 0
        if use_mpc and k > 1 and wc is not None:
            Dw = wc["D"]
            z_cur = np.broadcast_to(z_t_np.reshape(1, Dw), (k, Dw)).copy()
            zs_roll = np.empty((k, pc["H"], Dw), dtype=np.float32)
            za = np.empty((k, Dw + 4), dtype=np.float32)
            w_pb_w = wc["pred_both_w"]
            w_pb_b = wc["pred_both_b"]
            w_pf2_w, w_pf2_b = wc["pred_fc2"]
            w_pf3_w, w_pf3_b = wc["pred_fc3"]
            for st in range(pc["H"]):
                za[:, :Dw] = z_cur
                za[:, Dw:] = chunks_np[:, st, :]
                pb = za @ w_pb_w + w_pb_b
                pb_h = pb[:, Dw:]
                hz_p1 = f32_half * pb_h
                h1 = hz_p1 * (f32_one + np_tanh(hz_p1))
                z_p2 = h1 @ w_pf2_w + w_pf2_b
                hz_p2 = f32_half * z_p2
                h2 = hz_p2 * (f32_one + np_tanh(hz_p2))
                z_cur = pb[:, :Dw] + h2 @ w_pf3_w + w_pf3_b
                zs_roll[:, st, :] = z_cur
            zf = zs_roll.reshape(k * pc["H"], Dw)
            p1_w, p1_b = wc["pose_fc1"]
            p2_w, p2_b = wc["pose_fc2"]
            p3_w, p3_b = wc["pose_fc3"]
            z_po1 = zf @ p1_w + p1_b
            hz_po1 = f32_half * z_po1
            p1 = hz_po1 * (f32_one + np_tanh(hz_po1))
            z_po2 = p1 @ p2_w + p2_b
            hz_po2 = f32_half * z_po2
            p2 = hz_po2 * (f32_one + np_tanh(hz_po2))
            poses_np = (p2 @ p3_w + p3_b).reshape(k, pc["H"], 10)

            torso_y = poses_np[:, :, 0]
            vx_seq = poses_np[:, :, 1]
            sin_th = poses_np[:, :, 3]
            omega = poses_np[:, :, 5]
            vx_mean = vx_seq.mean(axis=-1)
            dx_int = (vx_seq * (1.0 / 60.0)).sum(axis=-1)

            scan_h = obs_np[22:28] * 2.0
            excess = np.maximum(scan_h - 0.09, 0.0)
            wall_rear = float(excess[0])
            wall_ahead = float(np.max(excess[2:6] * self._MPC_SCAN_WEIGHTS))
            move_right = np.maximum(vx_mean + 0.05, 0.0) + 2.0 * np.maximum(dx_int, 0.0)
            move_left = np.maximum(-vx_mean + 0.05, 0.0) + 2.0 * np.maximum(-dx_int, 0.0)
            barrier = 32.0 * (move_right * wall_ahead + move_left * wall_rear)

            zs_val = float(surp.get("z_score", 0.0))
            caution = max(0.0, min(1.0, (zs_val - 1.5) / 3.5))
            stab = (1.0 + 2.0 * caution) * (
                (sin_th * sin_th).mean(axis=-1)
                + 0.08 * (omega * omega).mean(axis=-1)
                + 2.5 * (np.maximum(0.56 - torso_y, 0.0) ** 2).mean(axis=-1)
            )
            eff = (0.04 + 0.14 * caution) * (chunks_np * chunks_np).mean(axis=(1, 2))
            rel_fx = float(obs_np[20])
            goal_dir = math.tanh(4.0 * rel_fx)
            fork_bonus = -0.55 * (1.0 if abs(rel_fx) < 0.08 else 0.0) * np.abs(vx_mean)
            goal_cost = -1.8 * goal_dir * vx_mean + fork_bonus
            costs_np = barrier + stab + eff + goal_cost
            best_idx = int(np.argmin(costs_np))
            costs_t = torch.from_numpy(costs_np)
            poses_t = torch.from_numpy(poses_np)

        early_mean = early_act_sum / float(max(1, early_cnt))
        late_mean = (late_act_sum / float(late_cnt)) if late_cnt > 0 else 0.0
        el_ratio = early_mean / max(1e-6, early_mean + late_mean)

        triu_vals = selected_s_mat.ravel()[triu_flat]
        s_energy = triu_vals * triu_vals + np.float32(1e-12)
        s_probs = s_energy / np_add_reduce(s_energy)
        sync_entropy = float(-np_add_reduce(s_probs * np.log2(s_probs)))
        flow_fan_var = float(np.var(chunks_np, axis=0).mean()) if k > 1 else 0.0

        chunks_t = torch.from_numpy(chunks_np)
        return {
            "action": chunks_np[best_idx, 0].copy(),
            "chunk": chunks_t[best_idx],
            "candidates": chunks_t,
            "stages": torch.from_numpy(stages_np) if stages_np is not None else None,
            "best_idx": best_idx,
            "costs": costs_t,
            "poses": poses_t,
            "halt_ticks": halt_ticks,
            "certainty": selected_cert,
            "s_mat": torch.from_numpy(selected_s_mat),
            "s_vec": torch.from_numpy(selected_s_vec),
            "cond": torch.from_numpy(selected_cond),
            "early_tick_activity": early_mean,
            "late_tick_activity": late_mean,
            "early_late_tick_ratio": el_ratio,
            "sync_entropy": sync_entropy,
            "flow_fan_variance": flow_fan_var,
        }

    def _prepare_delta_w_np(self, delta_w: DeltaWHook | EmbodiedDeltaW) -> tuple[bool, dict[str, Any] | None]:
        """Convert supported `delta_w` into cached NumPy view; returns `(supported, dw_np)`."""
        if delta_w is None:
            return True, None
        if isinstance(delta_w, EmbodiedDeltaW):
            dw_c = delta_w.to_np_cache()
            if dw_c is None:
                return False, None
            return True, dw_c
        if isinstance(delta_w, tuple) and len(delta_w) == 2:
            a_mat, b_mat = delta_w
            if (
                isinstance(a_mat, torch.Tensor)
                and isinstance(b_mat, torch.Tensor)
                and a_mat.ndim == 2
                and b_mat.ndim == 2
                and a_mat.device.type == "cpu"
                and b_mat.device.type == "cpu"
                and a_mat.shape[0] == self.ctm.config.d_model
            ):
                return True, {
                    "kind": "legacy_ab",
                    "a_t": a_mat.detach().numpy().T.astype(np.float32, copy=False),
                    "b_t": b_mat.detach().numpy().T.astype(np.float32, copy=False),
                }
        return False, None

    @torch.no_grad()
    def act_with_mpc(
        self,
        wm: LatentWorldModel,
        z_t: torch.Tensor,
        r1: torch.Tensor,
        surp: dict[str, float],
        obs: np.ndarray | Sequence[float],
        action_prev: np.ndarray | Sequence[float],
        *,
        num_samples: int = 6,
        adaptive_halt: bool = True,
        max_ticks: int | None = None,
        noise: torch.Tensor | None = None,
        temperature: float = 1.0,
        delta_w: DeltaWHook | EmbodiedDeltaW = None,
        use_mpc: bool = True,
        use_np_fast: bool = True,
        return_stages: bool = True,
    ) -> dict[str, Any]:
        """Run 1 control step: build 68-dim input -> EmbodiedSyncCTM -> 4-step Flow -> M6 MPC."""
        if use_np_fast:
            dw_ok, dw_np = self._prepare_delta_w_np(delta_w)
            if dw_ok:
                need_wm = use_mpc and num_samples > 1
                pc, wc = self._sync_np_cache(wm if need_wm else None)
                if pc is not None and (not need_wm or wc is not None):
                    noise_np = noise.numpy() if (noise is not None and noise.device.type == "cpu") else (noise.detach().cpu().numpy() if noise is not None else None)
                    z_np = z_t.numpy() if z_t.device.type == "cpu" else z_t.detach().cpu().numpy()
                    r1_np = r1.numpy() if r1.device.type == "cpu" else r1.detach().cpu().numpy()
                    obs_f32 = obs if (isinstance(obs, np.ndarray) and obs.dtype == np.float32) else np.asarray(obs, dtype=np.float32)
                    ap_f32 = action_prev if (isinstance(action_prev, np.ndarray) and action_prev.dtype == np.float32) else np.asarray(action_prev, dtype=np.float32)
                    return self._act_with_mpc_np(
                        pc,
                        wc,
                        z_np if z_np.dtype == np.float32 else np.asarray(z_np, dtype=np.float32),
                        r1_np if r1_np.dtype == np.float32 else np.asarray(r1_np, dtype=np.float32),
                        surp,
                        obs_f32,
                        ap_f32,
                        num_samples=num_samples,
                        adaptive_halt=adaptive_halt,
                        max_ticks=max_ticks,
                        noise_np=noise_np,
                        temperature=temperature,
                        use_mpc=use_mpc,
                        return_stages=return_stages,
                        dw_np=dw_np,
                    )

        z_ctx = extract_z_ctx_np(
            z_t.detach().cpu().numpy(),
            r1.detach().cpu().numpy(),
            surp,
        )
        x68 = torch.from_numpy(build_embodied_input_68_np(obs, action_prev, z_ctx))
        aux = self.ctm(
            x68,
            max_ticks=max_ticks,
            delta_w=delta_w,
            adaptive_halt=adaptive_halt,
            return_aux=True,
        )
        cond = aux["cond"]

        flow_delta_w: Any = None
        if isinstance(delta_w, EmbodiedDeltaW):
            if delta_w.flow_couple_scale is None and delta_w.gate_spec is not None:
                fc_scale = delta_w.gate_spec.eval_flow_couple_torch(aux["s_vec"])
                flow_delta_w = delta_w.bind_flow_scale(fc_scale)
            else:
                flow_delta_w = delta_w
        elif isinstance(delta_w, dict) and "flow" in delta_w:
            flow_delta_w = delta_w["flow"]

        if return_stages:
            chunks, stages = self.flow_head.sample(
                cond,
                num_samples=num_samples,
                noise=noise,
                temperature=temperature,
                return_stages=True,
                delta_w=flow_delta_w,
            )
        else:
            chunks = self.flow_head.sample(
                cond,
                num_samples=num_samples,
                noise=noise,
                temperature=temperature,
                return_stages=False,
                delta_w=flow_delta_w,
            )
            stages = None
        if use_mpc and num_samples > 1:
            mpc = score_chunks_with_world_model(
                wm,
                z_t,
                chunks,
                obs,
                z_score=float(surp.get("z_score", 0.0)),
            )
            chosen_chunk = mpc["best_chunk"]
            best_idx = mpc["best_idx"]
            costs = mpc["costs"]
            poses = mpc["poses"]
        else:
            best_idx = 0
            chosen_chunk = chunks[0]
            costs = None
            poses = None

        flow_fan_var = float(chunks.var(dim=0, unbiased=False).mean().item()) if num_samples > 1 else 0.0

        return {
            "action": chosen_chunk[0].cpu().numpy(),
            "chunk": chosen_chunk,
            "candidates": chunks,
            "stages": stages,
            "best_idx": best_idx,
            "costs": costs,
            "poses": poses,
            "halt_ticks": int(aux["halt_ticks"].item()),
            "certainty": float(aux["final_certainty"].item()),
            "s_mat": aux["s_mat"],
            "s_vec": aux["s_vec"],
            "cond": cond,
            "early_tick_activity": float(aux["early_tick_activity"].item()),
            "late_tick_activity": float(aux["late_tick_activity"].item()),
            "early_late_tick_ratio": float(aux["early_late_tick_ratio"].item()),
            "sync_entropy": float(aux["sync_entropy"].item()),
            "flow_fan_variance": flow_fan_var,
        }


class MSEEmbodiedPolicy(nn.Module):
    """Matched-backbone MSE regression baseline for strict 2x2 INV-7 ablation."""

    def __init__(
        self,
        ctm_config: EmbodiedSyncCTMConfig | None = None,
        flow_config: FlowActionConfig | None = None,
    ) -> None:
        super().__init__()
        c_cfg = ctm_config or EmbodiedSyncCTMConfig()
        f_cfg = flow_config or FlowActionConfig(d_cond=c_cfg.d_model)
        self.ctm = EmbodiedSyncCTM(c_cfg)
        self.mse_head = MSEActionHead(f_cfg)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def export_ctm_weights_dict(ctm: EmbodiedSyncCTM, sig_digits: int = 7) -> dict[str, Any]:
    """Serialize compact Vanilla-JS weights for EmbodiedSyncCTM."""
    ctm.eval()
    return {
        "schema_version": EMBODIED_CTM_SCHEMA_VERSION,
        "config": ctm.config.to_dict(),
        "in_mean": _round_list(ctm.in_mean, sig_digits),
        "in_std": _round_list(ctm.in_std, sig_digits),
        "prelude_proj": _export_linear(ctm.prelude_proj, sig_digits),
        "prelude_norm": _export_ln(ctm.prelude_norm, sig_digits),
        "h_init": _round_list(ctm.h_init, sig_digits),
        "core": {
            "norm1": _export_ln(ctm.core.norm1, sig_digits),
            "x_scale": _round_list(ctm.core.x_scale, sig_digits),
            "fc1_in": _export_linear(ctm.core.fc1_in, sig_digits),
            "fc1_out": _export_linear(ctm.core.fc1_out, sig_digits),
            "norm2": _export_ln(ctm.core.norm2, sig_digits),
            "fc2_in": _export_linear(ctm.core.fc2_in, sig_digits),
            "fc2_out": _export_linear(ctm.core.fc2_out, sig_digits),
        },
        "nlm": {
            "in_norm": _export_ln(ctm.nlm.in_norm, sig_digits),
            "w1": _round_list(ctm.nlm.w1, sig_digits),
            "b1": _round_list(ctm.nlm.b1, sig_digits),
            "w2": _round_list(ctm.nlm.w2, sig_digits),
            "b2": _round_list(ctm.nlm.b2, sig_digits),
        },
        "synchrony": {
            "gamma": _round_list(ctm.synchrony.decay_factors(torch.float32).squeeze(0), sig_digits),
            "triu_rows": [int(v) for v in ctm.synchrony.triu_rows.tolist()],
            "triu_cols": [int(v) for v in ctm.synchrony.triu_cols.tolist()],
            "triu_norm": _export_ln(ctm.synchrony.triu_norm, sig_digits),
        },
        "sync_ctrl": {
            "fc1": _export_linear(ctm.sync_ctrl[0], sig_digits),
            "fc2": _export_linear(ctm.sync_ctrl[2], sig_digits),
            "ctrl_scale": _round_list(ctm.ctrl_scale, sig_digits),
        },
        "sync_readout": {
            "fc1": _export_linear(ctm.sync_readout.proj[0], sig_digits),
            "fc2": _export_linear(ctm.sync_readout.proj[2], sig_digits),
            "gate": _export_linear(ctm.sync_readout.gate, sig_digits),
            "out_scale": _round_list(ctm.sync_readout.out_scale, sig_digits),
        },
        "cert_head": {
            "fc1": _export_linear(ctm.cert_head[0], sig_digits),
            "fc2": _export_linear(ctm.cert_head[2], sig_digits),
        },
    }


def export_browser_weights_dict(
    flow_policy: EmbodiedPolicy,
    mse_policy: MSEEmbodiedPolicy | None = None,
    sig_digits: int = 7,
) -> dict[str, Any]:
    """Serialize M7 Flow+CTM policy (and optional MSE baseline) for browser 60FPS inference."""
    payload: dict[str, Any] = {
        "schema_version": EMBODIED_CTM_SCHEMA_VERSION,
        "ctm": export_ctm_weights_dict(flow_policy.ctm, sig_digits=sig_digits),
        "flow_head": export_flow_weights_dict(flow_policy.flow_head, sig_digits=sig_digits),
    }
    if mse_policy is not None:
        payload["mse_baseline"] = {
            "ctm": export_ctm_weights_dict(mse_policy.ctm, sig_digits=sig_digits),
            "mse_head": export_mse_weights_dict(mse_policy.mse_head, sig_digits=sig_digits),
        }
    return payload


def save_browser_weights_json(
    flow_policy: EmbodiedPolicy,
    path: str | Path,
    *,
    mse_policy: MSEEmbodiedPolicy | None = None,
    sig_digits: int = 7,
) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        export_browser_weights_dict(flow_policy, mse_policy=mse_policy, sig_digits=sig_digits),
        separators=(",", ":"),
    )
    p.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


class _OnnxEmbodiedPolicyWrapper(nn.Module):
    """Fixed-tick unrolled wrapper: (x68, noise_k) -> (action_chunks, certainties, cond_all)."""

    def __init__(self, policy: EmbodiedPolicy, ticks: int = 8) -> None:
        super().__init__()
        self.policy = policy
        self.ticks = int(ticks)

    def forward(
        self,
        x68: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aux = self.policy.ctm(
            x68,
            max_ticks=self.ticks,
            adaptive_halt=False,
            return_aux=True,
        )
        cond_final = aux["cond"]
        chunks = self.policy.flow_head.sample(
            cond_final,
            num_samples=noise.shape[1],
            noise=noise,
            return_stages=False,
        )
        assert isinstance(chunks, torch.Tensor)
        return chunks, aux["certainties"], aux["cond_all"]


def export_onnx(
    policy: EmbodiedPolicy,
    path: str | Path,
    *,
    num_samples: int = 6,
    ticks: int = 8,
    strict: bool = False,
) -> dict[str, Any]:
    """Guarded ONNX export for full EmbodiedPolicy `(x68, noise) -> (chunks, certainties, cond_all)`."""
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_onnxscript = importlib.util.find_spec("onnxscript") is not None
    if not has_onnx:
        status = {
            "exported": False,
            "backend": "onnx",
            "path": str(path),
            "onnx_installed": False,
            "onnxscript_installed": has_onnxscript,
            "reason": "Optional `onnx` package is not installed; using embedded Vanilla JS weights JSON fallback.",
        }
        if strict:
            raise RuntimeError(status["reason"])
        return status

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    policy.eval()
    wrapper = _OnnxEmbodiedPolicyWrapper(policy, ticks=ticks).eval()
    dummy_x68 = torch.zeros(1, policy.ctm.config.input_dim, dtype=torch.float32)
    dummy_noise = torch.zeros(1, int(num_samples), policy.flow_head.config.chunk_dim, dtype=torch.float32)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_x68, dummy_noise),
            str(p),
            input_names=["x68", "noise"],
            output_names=["action_chunks", "certainties", "cond_all"],
            opset_version=18,
            dynamo=False,
        )
    except Exception as exc:
        status = {
            "exported": False,
            "backend": "onnx",
            "path": str(p),
            "onnx_installed": has_onnx,
            "onnxscript_installed": has_onnxscript,
            "reason": f"torch.onnx.export failed: {exc}",
        }
        if strict:
            raise RuntimeError(status["reason"]) from exc
        return status

    return {
        "exported": True,
        "backend": "onnx",
        "path": str(p),
        "bytes": p.stat().st_size,
        "onnx_installed": True,
        "onnxscript_installed": has_onnxscript,
    }


def save_checkpoint(
    flow_policy: EmbodiedPolicy,
    path: str | Path,
    *,
    mse_policy: MSEEmbodiedPolicy | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": EMBODIED_CTM_SCHEMA_VERSION,
        "ctm_config": flow_policy.ctm.config.to_dict(),
        "flow_config": flow_policy.flow_head.config.to_dict(),
        "flow_policy_state_dict": flow_policy.state_dict(),
        "metadata": metadata or {},
    }
    if mse_policy is not None:
        payload["mse_policy_state_dict"] = mse_policy.state_dict()
    torch.save(payload, p)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[EmbodiedPolicy, MSEEmbodiedPolicy | None, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    c_cfg = EmbodiedSyncCTMConfig.from_dict(ckpt["ctm_config"])
    f_cfg = FlowActionConfig.from_dict(ckpt["flow_config"])
    flow_policy = EmbodiedPolicy(c_cfg, f_cfg)
    flow_policy.load_state_dict(ckpt["flow_policy_state_dict"])
    flow_policy.eval()

    mse_policy: MSEEmbodiedPolicy | None = None
    if "mse_policy_state_dict" in ckpt:
        mse_policy = MSEEmbodiedPolicy(c_cfg, f_cfg)
        mse_policy.load_state_dict(ckpt["mse_policy_state_dict"])
        mse_policy.eval()
    return flow_policy, mse_policy, ckpt.get("metadata", {})
