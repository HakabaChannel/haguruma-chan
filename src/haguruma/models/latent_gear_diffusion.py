"""M8 Sparse Ternary Gear Bank, TwoPhaseTickGate, Gauge-Invariant Projection & Latent Gear Diffusion.

Implements:
- `TwoPhaseTickGate (<150 params)`: phase (`t<=3` vs `t>3`) + causal `prev_s_vec` gate
  owned outside frozen `EmbodiedSyncCTM` (INV-4 SHA-256 invariance).
- `SparseTernaryGearBank (K=64, k<=4)`: low-coherence rank-1 dictionary across
  `CTM fc1`, `CTM fc2`, and `FlowActionHead.block2`, partitioned into Group 0 (`0..31`)
  and Group 1 (`32..63`) with `order_flag in {0, 1}` swapping Stage 1 <-> Stage 2
  routing for genuine non-commutative composition (`A3 / H1`), plus `GL(r)` gauge-invariant
  projection `b_k = (u_k^T A)(B v_k)` (`RISK-11`).
- `ContextEncoder` + 4-step `LatentGearDiffusion` (`R^64`, `<0.5 ms` CPU) + matched
  `MSEGearSmith` baseline for multimodal gear forging (`A5`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.agent.embodied_adapt import (
    PACKET_K_GEARS,
    PACKET_MAX_ACTIVE,
    encode_m_star_26bit,
    pack_gear_packet_v1,
)
from haguruma.models.embodied_ctm import EmbodiedDeltaW, TwoPhaseTickGateSpec
from haguruma.models.latent_world import _round_list

GEAR_DIFFUSION_SCHEMA_VERSION = "latent_gear_diffusion_v1"
CONTEXT_INPUT_DIM = 4 + 5 + PACKET_K_GEARS  # 73: [exaff_4, smc_5, c_proj_64]


@dataclass
class GearDiffusionConfig:
    schema_version: str = GEAR_DIFFUSION_SCHEMA_VERSION
    k_gears: int = PACKET_K_GEARS
    max_active: int = PACKET_MAX_ACTIVE
    d_core: int = 48
    d_flow: int = 80
    ctx_in_dim: int = CONTEXT_INPUT_DIM
    ctx_dim: int = 32
    diff_hidden_dim: int = 128
    time_dim: int = 16
    n_diff_steps: int = 4
    core_max_norm: float = 2.5
    flow_max_norm: float = 5.0
    alpha_core_init: float = 0.55
    alpha_flow_init: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GearDiffusionConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _unit_normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=eps)


def _fourier_time_np(t_val: float, dim: int = 16) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(np.arange(half, dtype=np.float32) * (-math.log(1000.0) / max(1, half - 1)))
    ang = np.float32(t_val * 2.0 * math.pi) * freqs
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=0).astype(np.float32)


def _fourier_time_torch(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    if t.ndim == 1:
        t = t.unsqueeze(-1)
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(1000.0) / max(1, half - 1))
    )
    ang = t * (2.0 * math.pi) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def quantize_sparse_ternary_np(
    c: np.ndarray,
    *,
    k_max: int = PACKET_MAX_ACTIVE,
    thresh: float = 0.25,
    min_active: int = 0,
) -> np.ndarray:
    """Quantize continuous `c in R^64` -> `m in {-1, 0, +1}^64` with `||m||_0 <= k_max`."""
    arr = np.asarray(c, dtype=np.float32).reshape(-1)
    if arr.shape[0] != PACKET_K_GEARS:
        raise ValueError(f"Expected ({PACKET_K_GEARS},) vector, got {arr.shape}")
    out = np.zeros(PACKET_K_GEARS, dtype=np.int8)
    order = np.argsort(-np.abs(arr))[:k_max]
    picked = [int(i) for i in order if abs(float(arr[i])) >= thresh]
    while len(picked) < min_active and len(picked) < k_max:
        idx = int(order[len(picked)])
        if abs(float(arr[idx])) < 1e-8:
            break
        picked.append(idx)
    for idx in picked:
        out[idx] = 1 if float(arr[idx]) >= 0.0 else -1
    return out


class TwoPhaseTickGate(nn.Module):
    """Compact 2-phase tick & CTM<->Flow coupling gate (< 150 params, 116 exact)."""

    def __init__(self, sync_triu_dim: int = 36, s_scale: float = 0.5, flow_scale_max: float = 1.5) -> None:
        super().__init__()
        self.s_scale = float(s_scale)
        self.flow_scale_max = float(flow_scale_max)
        # Early ticks favor Stage 1 (CTM fc1), late ticks favor Stage 2 (CTM fc2)
        self.phase_bias = nn.Parameter(torch.tensor([[0.85, -0.35], [-0.35, 0.85]], dtype=torch.float32))
        self.s_proj = nn.Linear(sync_triu_dim, 2)
        self.flow_couple_bias = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))
        self.flow_s_proj = nn.Linear(sync_triu_dim, 1)
        with torch.no_grad():
            nn.init.normal_(self.s_proj.weight, std=0.02)
            nn.init.zeros_(self.s_proj.bias)
            nn.init.normal_(self.flow_s_proj.weight, std=0.02)
            nn.init.zeros_(self.flow_s_proj.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def to_spec(self) -> TwoPhaseTickGateSpec:
        return TwoPhaseTickGateSpec(
            phase_bias=self.phase_bias,
            s_proj_w=self.s_proj.weight,
            s_proj_b=self.s_proj.bias,
            flow_couple_bias=self.flow_couple_bias,
            flow_s_proj_w=self.flow_s_proj.weight,
            flow_s_proj_b=self.flow_s_proj.bias,
            s_scale=self.s_scale,
            flow_scale_max=self.flow_scale_max,
        )

    def export_weights_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        return {
            "phase_bias": _round_list(self.phase_bias, sig_digits),
            "s_proj_w": _round_list(self.s_proj.weight, sig_digits),
            "s_proj_b": _round_list(self.s_proj.bias, sig_digits),
            "flow_couple_bias": float(f"{float(self.flow_couple_bias.item()):.{sig_digits}g}"),
            "flow_s_proj_w": _round_list(self.flow_s_proj.weight, sig_digits),
            "flow_s_proj_b": _round_list(self.flow_s_proj.bias, sig_digits),
            "s_scale": self.s_scale,
            "flow_scale_max": self.flow_scale_max,
        }

    @classmethod
    def from_weights_dict(cls, data: dict[str, Any]) -> "TwoPhaseTickGate":
        g = cls(
            sync_triu_dim=len(data["s_proj_w"][0]),
            s_scale=float(data["s_scale"]),
            flow_scale_max=float(data["flow_scale_max"]),
        )
        with torch.no_grad():
            g.phase_bias.copy_(torch.tensor(data["phase_bias"], dtype=torch.float32))
            g.s_proj.weight.copy_(torch.tensor(data["s_proj_w"], dtype=torch.float32))
            g.s_proj.bias.copy_(torch.tensor(data["s_proj_b"], dtype=torch.float32))
            g.flow_couple_bias.fill_(float(data["flow_couple_bias"]))
            g.flow_s_proj.weight.copy_(torch.tensor(data["flow_s_proj_w"], dtype=torch.float32))
            g.flow_s_proj.bias.copy_(torch.tensor(data["flow_s_proj_b"], dtype=torch.float32))
        return g


class SparseTernaryGearBank(nn.Module):
    """Overcomplete K=64 rank-1 dictionary with non-commutative 2-stage routing & GL(r) projection."""

    def __init__(self, config: GearDiffusionConfig | None = None) -> None:
        super().__init__()
        self.config = config or GearDiffusionConfig()
        c = self.config
        K, dc, df = c.k_gears, c.d_core, c.d_flow

        self.fc1_u_raw = nn.Parameter(torch.empty(K, dc))
        self.fc1_v_raw = nn.Parameter(torch.empty(K, dc))
        self.fc2_u_raw = nn.Parameter(torch.empty(K, dc))
        self.fc2_v_raw = nn.Parameter(torch.empty(K, dc))
        self.flow_u_raw = nn.Parameter(torch.empty(K, df))
        self.flow_v_raw = nn.Parameter(torch.empty(K, df))

        self.log_alpha_core = nn.Parameter(torch.tensor(math.log(c.alpha_core_init)))
        self.log_alpha_flow = nn.Parameter(torch.tensor(math.log(c.alpha_flow_init)))
        self.tick_gate = TwoPhaseTickGate()

        half = K // 2
        g0 = torch.zeros(K, dtype=torch.float32)
        g0[:half] = 1.0
        g1 = torch.zeros(K, dtype=torch.float32)
        g1[half:] = 1.0
        self.register_buffer("group0_mask", g0, persistent=False)
        self.register_buffer("group1_mask", g1, persistent=False)

        self._init_low_coherence_atoms()

    def _init_low_coherence_atoms(self) -> None:
        K, dc, df = self.config.k_gears, self.config.d_core, self.config.d_flow
        gen = torch.Generator().manual_seed(4208)
        for p_u, p_v, dim in (
            (self.fc1_u_raw, self.fc1_v_raw, dc),
            (self.fc2_u_raw, self.fc2_v_raw, dc),
            (self.flow_u_raw, self.flow_v_raw, df),
        ):
            # Initialize two orthogonal QR blocks (group0 + group1) for minimal coherence
            q1, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
            q2, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
            u_init = torch.cat([q1[:, : K // 2].T, q2[:, : K // 2].T], dim=0)[:K]
            q3, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
            q4, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
            v_init = torch.cat([q3[:, : K // 2].T, q4[:, : K // 2].T], dim=0)[:K]
            with torch.no_grad():
                p_u.copy_(u_init)
                p_v.copy_(v_init)

    def normalized_atoms(self) -> dict[str, torch.Tensor]:
        return {
            "fc1_u": _unit_normalize_rows(self.fc1_u_raw),
            "fc1_v": _unit_normalize_rows(self.fc1_v_raw),
            "fc2_u": _unit_normalize_rows(self.fc2_u_raw),
            "fc2_v": _unit_normalize_rows(self.fc2_v_raw),
            "flow_u": _unit_normalize_rows(self.flow_u_raw),
            "flow_v": _unit_normalize_rows(self.flow_v_raw),
        }

    def coherence_loss(self) -> torch.Tensor:
        """Off-diagonal Welch/Gram coherence penalty encouraging low cross-talk."""
        atoms = self.normalized_atoms()
        loss = torch.zeros((), dtype=torch.float32, device=self.fc1_u_raw.device)
        eye = torch.eye(self.config.k_gears, dtype=torch.float32, device=loss.device)
        for uk, vk in (("fc1_u", "fc1_v"), ("fc2_u", "fc2_v"), ("flow_u", "flow_v")):
            gu = atoms[uk] @ atoms[uk].T
            gv = atoms[vk] @ atoms[vk].T
            gram = gu * gv
            off = gram * (1.0 - eye)
            loss = loss + (off * off).mean()
        return loss / 3.0

    def _cap_stage_weights(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        max_norm: float,
    ) -> torch.Tensor:
        """Exact `O(D s^2)` or `O(K D)` Frobenius sphere cap on `sum_k w_k u_k v_k^T`."""
        # Compute ||sum w_k u_k v_k^T||_F^2 = sum_{i,j} w_i w_j <u_i, u_j> <v_i, v_j>
        if w.ndim == 1:
            gu = u @ u.T
            gv = v @ v.T
            frob_sq = (w.unsqueeze(0) @ (gu * gv) @ w.unsqueeze(-1)).squeeze()
            frob = torch.sqrt(frob_sq.clamp(min=1e-12))
            scale = torch.clamp(max_norm / frob, max=1.0)
            return w * scale
        # Batched (B, s)
        gu = u @ u.T
        gv = v @ v.T
        gram = gu * gv
        frob_sq = torch.einsum("bi,ij,bj->b", w, gram, w)
        frob = torch.sqrt(frob_sq.clamp(min=1e-12))
        scale = torch.clamp(max_norm / frob, max=1.0).unsqueeze(-1)
        return w * scale

    def build_delta_w_from_code(
        self,
        code: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        order_flag: int = 0,
        gain_bit: int = 1,
        commutative_mode: bool = False,
        zero_core: bool = False,
        use_tick_gate: bool = True,
        fast_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> EmbodiedDeltaW:
        """Construct dematerialized `k<=4` `EmbodiedDeltaW` from discrete 26-bit code."""
        code_np = np.asarray(code, dtype=np.int8).reshape(self.config.k_gears)
        nz = np.flatnonzero(code_np != 0)
        if nz.size > self.config.max_active:
            order = np.argsort(-np.abs(code_np))[: self.config.max_active]
            nz = np.sort(order[code_np[order] != 0])

        idx_tuple = tuple(int(i) for i in nz.tolist())
        signs_tuple = tuple(int(1 if code_np[i] > 0 else -1) for i in idx_tuple)
        gain_val = 1.0 if (int(gain_bit) & 1) else 0.5
        ord_val = int(order_flag) & 1
        m_star = encode_m_star_26bit(code_np, order_flag=ord_val, gain_bit=int(gain_bit) & 1)

        if len(idx_tuple) == 0:
            return EmbodiedDeltaW(
                idx=(),
                signs=(),
                order_flag=ord_val,
                gain=gain_val,
                m_star_26bit=m_star,
                gate_spec=self.tick_gate.to_spec() if use_tick_gate else None,
                fast_fc1=fast_pairs.get("fast_fc1") if fast_pairs else None,
                fast_fc2=fast_pairs.get("fast_fc2") if fast_pairs else None,
                fast_flow=fast_pairs.get("fast_flow") if fast_pairs else None,
                commutative_mode=commutative_mode,
                zero_core=zero_core,
            )

        atoms = self.normalized_atoms()
        idx_t = torch.tensor(idx_tuple, dtype=torch.long, device=self.fc1_u_raw.device)
        signs_t = torch.tensor(signs_tuple, dtype=torch.float32, device=idx_t.device)
        alpha_c = self.log_alpha_core.exp().clamp(0.05, 2.5) * gain_val
        alpha_f = self.log_alpha_flow.exp().clamp(0.05, 3.0) * gain_val

        half = self.config.k_gears // 2
        if ord_val == 0:
            s1_mask = (idx_t < half).to(torch.float32)
            s2_mask = (idx_t >= half).to(torch.float32)
        else:
            s1_mask = (idx_t >= half).to(torch.float32)
            s2_mask = (idx_t < half).to(torch.float32)

        fc1_u = atoms["fc1_u"].index_select(0, idx_t)
        fc1_v = atoms["fc1_v"].index_select(0, idx_t)
        fc2_u = atoms["fc2_u"].index_select(0, idx_t)
        fc2_v = atoms["fc2_v"].index_select(0, idx_t)
        fl_u = atoms["flow_u"].index_select(0, idx_t)
        fl_v = atoms["flow_v"].index_select(0, idx_t)

        w_s1 = self._cap_stage_weights(fc1_u, fc1_v, signs_t * s1_mask * alpha_c, self.config.core_max_norm)
        w_s2 = self._cap_stage_weights(fc2_u, fc2_v, signs_t * s2_mask * alpha_c, self.config.core_max_norm)
        w_fl = self._cap_stage_weights(fl_u, fl_v, signs_t * s2_mask * alpha_f, self.config.flow_max_norm)

        return EmbodiedDeltaW(
            fc1_u=fc1_u,
            fc1_v=fc1_v,
            fc2_u=fc2_u,
            fc2_v=fc2_v,
            flow_u=fl_u,
            flow_v=fl_v,
            stage1_weights=w_s1,
            stage2_weights=w_s2,
            flow_weights=w_fl,
            idx=idx_tuple,
            signs=signs_tuple,
            order_flag=ord_val,
            gain=gain_val,
            m_star_26bit=m_star,
            fast_fc1=fast_pairs.get("fast_fc1") if fast_pairs else None,
            fast_fc2=fast_pairs.get("fast_fc2") if fast_pairs else None,
            fast_flow=fast_pairs.get("fast_flow") if fast_pairs else None,
            gate_spec=self.tick_gate.to_spec() if use_tick_gate else None,
            commutative_mode=commutative_mode,
            zero_core=zero_core,
        )

    def build_soft_delta_w_torch(
        self,
        c_cont: torch.Tensor,
        *,
        order_flag: int = 0,
        gain_scale: float = 1.0,
        commutative_mode: bool = False,
        zero_core: bool = False,
    ) -> EmbodiedDeltaW:
        """Differentiable dense-relaxation `EmbodiedDeltaW` for sleep gradient optimization."""
        atoms = self.normalized_atoms()
        alpha_c = self.log_alpha_core.exp().clamp(0.05, 2.5) * float(gain_scale)
        alpha_f = self.log_alpha_flow.exp().clamp(0.05, 3.0) * float(gain_scale)

        if (int(order_flag) & 1) == 0:
            m1, m2 = self.group0_mask, self.group1_mask
        else:
            m1, m2 = self.group1_mask, self.group0_mask

        w_s1 = self._cap_stage_weights(atoms["fc1_u"], atoms["fc1_v"], c_cont * m1 * alpha_c, self.config.core_max_norm)
        w_s2 = self._cap_stage_weights(atoms["fc2_u"], atoms["fc2_v"], c_cont * m2 * alpha_c, self.config.core_max_norm)
        w_fl = self._cap_stage_weights(atoms["flow_u"], atoms["flow_v"], c_cont * m2 * alpha_f, self.config.flow_max_norm)

        return EmbodiedDeltaW(
            fc1_u=atoms["fc1_u"],
            fc1_v=atoms["fc1_v"],
            fc2_u=atoms["fc2_u"],
            fc2_v=atoms["fc2_v"],
            flow_u=atoms["flow_u"],
            flow_v=atoms["flow_v"],
            stage1_weights=w_s1,
            stage2_weights=w_s2,
            flow_weights=w_fl,
            order_flag=int(order_flag) & 1,
            gain=float(gain_scale),
            gate_spec=self.tick_gate.to_spec(),
            commutative_mode=commutative_mode,
            zero_core=zero_core,
        )

    @torch.no_grad()
    def project_w_fast_ab(
        self,
        fast_fc1: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None,
        fast_fc2: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None,
        fast_flow: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None,
        *,
        ridge: float = 0.05,
    ) -> np.ndarray:
        """GL(r) gauge-invariant projection (`RISK-11`): `b_k = (u_k^T A)(B v_k)` -> `c_proj in R^64`.

        Invariant to any invertible transform `(AQ, Q^{-1}B)` (`max_abs_diff < 1e-5`).
        """
        atoms = self.normalized_atoms()
        K = self.config.k_gears
        b_tot = torch.zeros(K, dtype=torch.float64)
        gram_tot = torch.zeros((K, K), dtype=torch.float64)

        for pair, uk, vk, alpha in (
            (fast_fc1, atoms["fc1_u"], atoms["fc1_v"], float(self.log_alpha_core.exp().item())),
            (fast_fc2, atoms["fc2_u"], atoms["fc2_v"], float(self.log_alpha_core.exp().item())),
            (fast_flow, atoms["flow_u"], atoms["flow_v"], float(self.log_alpha_flow.exp().item())),
        ):
            if pair is None:
                continue
            a_t = torch.as_tensor(pair[0], dtype=torch.float64)
            b_t = torch.as_tensor(pair[1], dtype=torch.float64)
            u64 = uk.detach().cpu().to(torch.float64) * alpha
            v64 = vk.detach().cpu().to(torch.float64)
            # (K, D) @ (D, r) = (K, r) and (K, D) @ (D, r) = (K, r) -> elementwise sum over r
            ua = u64 @ a_t
            vb = v64 @ b_t.T
            b_tot += torch.sum(ua * vb, dim=-1)
            gram_tot += (u64 @ u64.T) * (v64 @ v64.T)

        if float(b_tot.abs().max().item()) < 1e-12:
            return np.zeros(K, dtype=np.float32)

        sol = torch.linalg.solve(gram_tot + float(ridge) * torch.eye(K, dtype=torch.float64), b_tot)
        return sol.to(torch.float32).numpy()

    def export_weights_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        atoms = self.normalized_atoms()
        return {
            "k_gears": self.config.k_gears,
            "max_active": self.config.max_active,
            "d_core": self.config.d_core,
            "d_flow": self.config.d_flow,
            "core_max_norm": self.config.core_max_norm,
            "flow_max_norm": self.config.flow_max_norm,
            "alpha_core": float(f"{float(self.log_alpha_core.exp().clamp(0.05, 2.5).item()):.{sig_digits}g}"),
            "alpha_flow": float(f"{float(self.log_alpha_flow.exp().clamp(0.05, 3.0).item()):.{sig_digits}g}"),
            "fc1_u": _round_list(atoms["fc1_u"], sig_digits),
            "fc1_v": _round_list(atoms["fc1_v"], sig_digits),
            "fc2_u": _round_list(atoms["fc2_u"], sig_digits),
            "fc2_v": _round_list(atoms["fc2_v"], sig_digits),
            "flow_u": _round_list(atoms["flow_u"], sig_digits),
            "flow_v": _round_list(atoms["flow_v"], sig_digits),
            "tick_gate": self.tick_gate.export_weights_dict(sig_digits=sig_digits),
        }


class ContextEncoder(nn.Module):
    """Compact encoder mapping `[exaff_4, smc_5, c_proj_64]` (73-dim) -> `ctx (32-dim)`."""

    def __init__(self, in_dim: int = CONTEXT_INPUT_DIM, hidden_dim: int = 48, out_dim: int = 32) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim)
        self._np_cache_sig: tuple[int, ...] | None = None
        self._np_cache: dict[str, np.ndarray] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x.to(torch.float32)))
        return self.norm(self.fc2(h))

    def _sync_np_cache(self) -> dict[str, np.ndarray]:
        sig = tuple(p._version for p in self.parameters())
        if self._np_cache is None or self._np_cache_sig != sig:
            self._np_cache = {
                "w1t": self.fc1.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "w2t": self.fc2.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "nw": self.norm.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                "nb": self.norm.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            }
            self._np_cache_sig = sig
        return self._np_cache

    def encode_np(self, x_np: np.ndarray) -> np.ndarray:
        c = self._sync_np_cache()
        x = np.asarray(x_np, dtype=np.float32)
        z1 = x @ c["w1t"] + c["b1"]
        hz = 0.5 * z1
        h = hz * (1.0 + np.tanh(hz))
        y = h @ c["w2t"] + c["b2"]
        m = np.mean(y, axis=-1, keepdims=True)
        d = y - m
        v = np.mean(d * d, axis=-1, keepdims=True)
        return (d / np.sqrt(v + 1e-5)) * c["nw"] + c["nb"]

    def export_weights_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "fc1_w": _round_list(self.fc1.weight, sig_digits),
            "fc1_b": _round_list(self.fc1.bias, sig_digits),
            "fc2_w": _round_list(self.fc2.weight, sig_digits),
            "fc2_b": _round_list(self.fc2.bias, sig_digits),
            "norm_w": _round_list(self.norm.weight, sig_digits),
            "norm_b": _round_list(self.norm.bias, sig_digits),
        }


class LatentGearDiffusion(nn.Module):
    """4-step Conditional Flow Matching gear-code generator in `R^64` (`< 0.5 ms` CPU, `A5`)."""

    def __init__(self, config: GearDiffusionConfig | None = None) -> None:
        super().__init__()
        self.config = config or GearDiffusionConfig()
        c = self.config
        in_dim = c.k_gears + c.time_dim + c.ctx_dim
        self.fc1 = nn.Linear(in_dim, c.diff_hidden_dim)
        self.fc2 = nn.Linear(c.diff_hidden_dim, c.diff_hidden_dim)
        self.fc3 = nn.Linear(c.diff_hidden_dim, c.k_gears)
        self.ctrl_head = nn.Linear(c.ctx_dim, 2)  # [order_flag_logit, gain_bit_logit]
        self._np_cache_sig: tuple[int, ...] | None = None
        self._np_cache: dict[str, Any] | None = None

    def velocity(self, c_t: torch.Tensor, t_flow: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        tf = _fourier_time_torch(t_flow.to(dtype=c_t.dtype, device=c_t.device), self.config.time_dim)
        inp = torch.cat([c_t, tf, ctx], dim=-1)
        h = F.silu(self.fc1(inp))
        h = h + F.silu(self.fc2(h))
        return self.fc3(h)

    def compute_loss(
        self,
        ctx: torch.Tensor,
        target_code: torch.Tensor,
        target_order: torch.Tensor,
        target_gain: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        x1 = target_code.to(torch.float32)
        bsz = x1.shape[0]
        if generator is not None:
            x0 = torch.randn(x1.shape, generator=generator, dtype=x1.dtype, device=x1.device)
            t = torch.rand((bsz, 1), generator=generator, dtype=x1.dtype, device=x1.device)
        else:
            x0 = torch.randn_like(x1)
            t = torch.rand((bsz, 1), dtype=x1.dtype, device=x1.device)
        xt = (1.0 - t) * x0 + t * x1
        vt = x1 - x0
        vp = self.velocity(xt, t, ctx)
        flow_loss = F.mse_loss(vp, vt)

        ctrl_logits = self.ctrl_head(ctx)
        ctrl_tgt = torch.stack([target_order.to(torch.float32), target_gain.to(torch.float32)], dim=-1)
        ctrl_loss = F.binary_cross_entropy_with_logits(ctrl_logits, ctrl_tgt)
        tot = flow_loss + 0.25 * ctrl_loss
        return tot, {
            "flow_loss": float(flow_loss.item()),
            "ctrl_loss": float(ctrl_loss.item()),
        }

    def _sync_np_cache(self) -> dict[str, Any]:
        sig = tuple(p._version for p in self.parameters())
        if self._np_cache is None or self._np_cache_sig != sig:
            n_steps = self.config.n_diff_steps
            tf_table = np.stack(
                [_fourier_time_np(float(s) / float(n_steps), self.config.time_dim) for s in range(n_steps)],
                axis=0,
            )
            self._np_cache = {
                "K": self.config.k_gears,
                "n_steps": n_steps,
                "tf_table": tf_table,
                "w1t": self.fc1.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "w2t": self.fc2.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "w3t": self.fc3.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "b3": self.fc3.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "cwt": self.ctrl_head.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
                "cb": self.ctrl_head.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            }
            self._np_cache_sig = sig
        return self._np_cache

    @torch.no_grad()
    def sample_np(
        self,
        ctx_np: np.ndarray,
        *,
        num_samples: int = 1,
        noise_np: np.ndarray | None = None,
        temperature: float = 1.0,
        quant_thresh: float = 0.25,
    ) -> dict[str, Any]:
        """4-step CPU NumPy Flow sampler returning continuous `(K_s, 64)` & quantized codes."""
        c = self._sync_np_cache()
        K = c["K"]
        n_steps = c["n_steps"]
        dt = np.float32(1.0 / float(n_steps))
        ctx_1d = np.asarray(ctx_np, dtype=np.float32).reshape(-1)
        if noise_np is None:
            x = np.random.randn(num_samples, K).astype(np.float32) * np.float32(temperature)
        else:
            x = np.asarray(noise_np, dtype=np.float32).reshape(num_samples, K).copy()

        ctx_b = np.broadcast_to(ctx_1d.reshape(1, -1), (num_samples, ctx_1d.shape[0]))
        w1t, b1 = c["w1t"], c["b1"]
        w2t, b2 = c["w2t"], c["b2"]
        w3t, b3 = c["w3t"], c["b3"]
        tf_table = c["tf_table"]

        for s in range(n_steps):
            tf_b = np.broadcast_to(tf_table[s].reshape(1, -1), (num_samples, tf_table.shape[1]))
            inp = np.concatenate([x, tf_b, ctx_b], axis=-1)
            z1 = inp @ w1t + b1
            hz1 = np.float32(0.5) * z1
            h = hz1 * (np.float32(1.0) + np.tanh(hz1))
            z2 = h @ w2t + b2
            hz2 = np.float32(0.5) * z2
            h = h + hz2 * (np.float32(1.0) + np.tanh(hz2))
            v = h @ w3t + b3
            x = x + dt * v

        ctrl_logits = ctx_1d @ c["cwt"] + c["cb"]
        order_flag = 1 if float(ctrl_logits[0]) >= 0.0 else 0
        gain_bit = 1 if float(ctrl_logits[1]) >= 0.0 else 0
        codes = [quantize_sparse_ternary_np(x[i], thresh=quant_thresh, min_active=1) for i in range(num_samples)]
        return {
            "continuous": x,
            "codes": codes,
            "order_flag": order_flag,
            "gain_bit": gain_bit,
        }

    def export_weights_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "fc1_w": _round_list(self.fc1.weight, sig_digits),
            "fc1_b": _round_list(self.fc1.bias, sig_digits),
            "fc2_w": _round_list(self.fc2.weight, sig_digits),
            "fc2_b": _round_list(self.fc2.bias, sig_digits),
            "fc3_w": _round_list(self.fc3.weight, sig_digits),
            "fc3_b": _round_list(self.fc3.bias, sig_digits),
            "ctrl_w": _round_list(self.ctrl_head.weight, sig_digits),
            "ctrl_b": _round_list(self.ctrl_head.bias, sig_digits),
        }


class MSEGearSmith(nn.Module):
    """Parameter-matched single-pass deterministic MSE baseline for multimodal ablation (A5)."""

    def __init__(self, config: GearDiffusionConfig | None = None) -> None:
        super().__init__()
        self.config = config or GearDiffusionConfig()
        c = self.config
        self.fc1 = nn.Linear(c.ctx_dim, c.diff_hidden_dim)
        self.fc2 = nn.Linear(c.diff_hidden_dim, c.diff_hidden_dim)
        self.fc3 = nn.Linear(c.diff_hidden_dim, c.k_gears)
        self.ctrl_head = nn.Linear(c.ctx_dim, 2)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(ctx))
        h = h + F.silu(self.fc2(h))
        return self.fc3(h), self.ctrl_head(ctx)

    def compute_loss(
        self,
        ctx: torch.Tensor,
        target_code: torch.Tensor,
        target_order: torch.Tensor,
        target_gain: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_c, ctrl_logits = self.forward(ctx)
        mse = F.mse_loss(pred_c, target_code.to(torch.float32))
        ctrl_tgt = torch.stack([target_order.to(torch.float32), target_gain.to(torch.float32)], dim=-1)
        ctrl_loss = F.binary_cross_entropy_with_logits(ctrl_logits, ctrl_tgt)
        tot = mse + 0.25 * ctrl_loss
        return tot, {"mse_loss": float(mse.item()), "ctrl_loss": float(ctrl_loss.item())}

    @torch.no_grad()
    def sample_np(self, ctx_np: np.ndarray, *, num_samples: int = 1, quant_thresh: float = 0.25) -> dict[str, Any]:
        ctx_t = torch.from_numpy(np.asarray(ctx_np, dtype=np.float32).reshape(1, -1))
        pred_c, ctrl_logits = self.forward(ctx_t)
        c_np = pred_c[0].cpu().numpy()
        cl = ctrl_logits[0].cpu().numpy()
        code = quantize_sparse_ternary_np(c_np, thresh=quant_thresh, min_active=1)
        return {
            "continuous": np.broadcast_to(c_np.reshape(1, -1), (num_samples, c_np.shape[0])).copy(),
            "codes": [code.copy() for _ in range(num_samples)],
            "order_flag": 1 if float(cl[0]) >= 0.0 else 0,
            "gain_bit": 1 if float(cl[1]) >= 0.0 else 0,
        }


def build_context_input_np(
    exaff_res: dict[str, Any],
    smc_res: dict[str, Any],
    c_proj: np.ndarray,
) -> np.ndarray:
    """Assemble 73-dim `[exaff_4, smc_5, c_proj_64]` input for `ContextEncoder`."""
    ex4 = np.array(
        [
            float(exaff_res.get("inertial_rms", 0.0)),
            float(exaff_res.get("kinematic_rms", 0.0)),
            float(exaff_res.get("friction_rms", 0.0)),
            float(exaff_res.get("exaff_z", 0.0)),
        ],
        dtype=np.float32,
    )
    smc5 = np.asarray(smc_res["smc_vec"], dtype=np.float32).reshape(5)
    cp = np.asarray(c_proj, dtype=np.float32).reshape(PACKET_K_GEARS)
    return np.concatenate([ex4, smc5, cp], axis=0).astype(np.float32, copy=False)


def code_to_packet(
    code: Sequence[int] | np.ndarray,
    *,
    order_flag: int = 0,
    gain_bit: int = 1,
    origin_mutation: str | int = "standard",
    generation: int = 0,
) -> str:
    return str(
        pack_gear_packet_v1(
            code,
            order_flag=order_flag,
            gain_bit=gain_bit,
            origin_mutation=origin_mutation,
            generation=generation,
        )["packet"]
    )
