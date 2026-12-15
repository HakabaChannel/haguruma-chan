"""M1 Shared Recurrent Core & Continuous Latent Thinking Model v2.1 (T-M1-01).

Implements the Stage 1 DESIGN_SPEC v0.1 Prelude -> Shared Recurrent Core (x T) -> Coda
architecture with empirically proven algorithmic depth-extrapolation dynamics and
forward-compatible M2 (SyncCTM) and M3/M4 (Fast Weights / GearSmith delta_w) hooks:

  Prelude (GearPrelude + Causal RoPE+ALiBi+Conv3 Context Block -> anchor_norm -> x_anchor, z_task)
  -> Shared Recurrent Core x T ticks (2 Bounded Pre-LN Causal Sub-Layers per tick:
       u1 = LN1(h) + x_scale * x_anchor
       h  = (1 - leak) * h + bound_scale * tanh((CausalRoPEALiBiAttn(u1) + CausalDWConv3(u1)) / bound_scale)
       u2 = LN2(h)
       h  = h + bound_scale * tanh((SwiGLU(u2) + apply_delta_w(u2, delta_w)) / bound_scale)
     mathematically guaranteeing a strict Lyapunov norm bound ||h_t|| <= C for arbitrary
     T -> infinity (RISK-01) while preserving an unattenuated gradient highway for multi-hop
     wavefront propagation across OOD depths d=6..16)
  -> Continuous Latent Readout ([ANS] + z_task -> h_final; RISK-04: zero intermediate tokens)
  -> GearCoda (LN + linear 4-slot readout -> (B, L_OUT, VOCAB_SIZE))

Default parameter count: ~419.9k (~0.420M) — strictly smaller than the M0 1-pass
BaselineOnePassModel (477,952 params = 0.478M) so any ID/OOD gain at T=4->8->16->24
directly proves INV-2 ("intelligence via thinking time, not parameter count").

v2.1 CPU hot-loop optimization (100% mathematically equivalent, identical state_dict):
- Precomputes RoPE (cos, sin), causal+padding mask, ALiBi attention biases, and
  scaled prelude anchors ONCE per forward() call instead of 2*T+1 times.
- Uses fused torch.nn.functional.scaled_dot_product_attention on CPU.
- Supports lightweight collect_trajectory=False during training to skip unused per-tick
  diagnostic norms/saturation allocations while keeping full diagnostics at eval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.env.gearlang import (
    L_OUT,
    MAX_SEQ_LEN,
    PAD_ID,
    SCHEMA_VERSION,
    VOCAB_SIZE,
)
from haguruma.models.baseline_onepass import (
    ForwardOutput,
    GearCoda,
    GearPrelude,
    RotaryEmbedding,
    SwiGLU,
    sample_clause_jitter_positions,
)

# Type alias for M3 (Fast Weights) / M4 (GearSmith Hypernetwork) low-rank hooks.
# Accepts either:
#   - None (no modification; M1/M2 default)
#   - (A, B) low-rank factors where:
#       * 2D shared: A (D, r), B (r, D) -> delta(u) = (u @ B.T) @ A.T
#       * 3D per-sample: A (B_sz, D, r), B (B_sz, r, D) -> batched matmul
#   - Callable[[torch.Tensor], torch.Tensor] returning delta_h of shape like u
DeltaWHook = (
    None
    | tuple[torch.Tensor, torch.Tensor]
    | Callable[[torch.Tensor], torch.Tensor]
)


def apply_delta_w(u: torch.Tensor, delta_w: DeltaWHook) -> torch.Tensor:
    """Apply an M3/M4 parallel low-rank or callable weight delta to ``u``.

    Supports both sequence tensors ``(B, L, D)`` and pooled vectors ``(B, D)`` so
    M1 RecurrentCore and M2 SyncCTM share the exact same INV-4 plasticity hook.
    """
    if delta_w is None:
        return torch.zeros_like(u)
    if callable(delta_w):
        return delta_w(u)

    if not (isinstance(delta_w, tuple) and len(delta_w) == 2):
        raise TypeError(
            "delta_w must be None, a (A, B) low-rank tensor pair, or a callable."
        )
    a_mat, b_mat = delta_w
    if a_mat.ndim == 2 and b_mat.ndim == 2:
        return F.linear(F.linear(u, b_mat), a_mat)
    if a_mat.ndim == 3 and b_mat.ndim == 3:
        if u.ndim == 3:
            mid = torch.bmm(u, b_mat.transpose(1, 2))
            return torch.bmm(mid, a_mat.transpose(1, 2))
        if u.ndim == 2:
            mid = torch.bmm(u.unsqueeze(1), b_mat.transpose(1, 2))
            return torch.bmm(mid, a_mat.transpose(1, 2)).squeeze(1)
        raise ValueError(f"Unsupported tensor rank for 3D delta_w: u.ndim={u.ndim}")
    raise ValueError(
        f"delta_w (A, B) must both be 2D or both 3D, got {a_mat.shape} and {b_mat.shape}"
    )


def _apply_rope_cached(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply pre-indexed RoPE ``(cos, sin)`` of shape ``(B, 1, L, D_h/2)`` to ``(B, H, L, D_h)``."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _build_shared_attn_geometry(
    rope: RotaryEmbedding,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute RoPE (cos, sin), relative distance, causal+pad mask, and ~mask_3d once."""
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device

    pos_clamped = position_ids.clamp(min=0, max=rope.max_pos - 1)
    cos = rope.cos_cached[pos_clamped].unsqueeze(1).to(dtype=dtype)
    sin = rope.sin_cached[pos_clamped].unsqueeze(1).to(dtype=dtype)

    pos_f = position_ids.to(dtype=dtype)
    neg_rel_dist = -(pos_f.unsqueeze(2) - pos_f.unsqueeze(1)).clamp(min=0.0).unsqueeze(1)

    causal_block = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
    )
    blocked = causal_block.unsqueeze(0) | (~attention_mask.unsqueeze(1))
    # Ensure no query row is 100% -inf so fused SDPA softmax never produces NaN;
    # padded query positions are zeroed out immediately afterwards via inv_mask_3d.
    all_blocked = blocked.all(dim=-1, keepdim=True)
    if bool(all_blocked.any()):
        blocked = blocked.clone()
        blocked[..., 0:1] = blocked[..., 0:1] & (~all_blocked)

    causal_pad_inf = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=device)
    causal_pad_inf.masked_fill_(blocked.unsqueeze(1), float("-inf"))
    inv_mask_3d = (~attention_mask).unsqueeze(-1)
    return cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d


@dataclass
class _CoreStepCache:
    """Tick-invariant geometry & precomputed biases reused across all T ticks in forward()."""

    cos: torch.Tensor
    sin: torch.Tensor
    inv_mask_3d: torch.Tensor
    sublayer_attn_biases: list[torch.Tensor]
    sublayer_x_anchors: list[torch.Tensor]


@dataclass(frozen=True)
class RecurrentCoreConfig:
    """Immutable architecture configuration shared across training, eval, and checkpoints."""

    model_type: str = "recurrent_core"
    schema_version: str = SCHEMA_VERSION
    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    l_out: int = L_OUT
    d_model: int = 128
    n_heads: int = 8
    n_prelude_layers: int = 1
    n_core_sublayers: int = 2
    d_ff_prelude: int = 112
    d_ff_core: int = 112
    conv_kernel_size: int = 3
    leak: float = 0.08
    bound_scale: float = 1.5
    default_ticks: int = 8
    max_seq_len: int = MAX_SEQ_LEN
    rope_max_pos: int = 256
    rope_base: float = 1000.0
    dropout: float = 0.0
    pos_jitter_prob: float = 0.15
    pos_jitter_max_pos: int = MAX_SEQ_LEN
    init_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.pos_jitter_max_pos > self.rope_max_pos:
            raise ValueError("pos_jitter_max_pos cannot exceed rope_max_pos")
        if self.n_prelude_layers < 0:
            raise ValueError("n_prelude_layers must be >= 0")
        if self.n_core_sublayers < 1:
            raise ValueError("n_core_sublayers must be >= 1")
        if not (0.0 < self.leak < 1.0):
            raise ValueError(f"leak must lie in (0, 1) for RISK-01 stability, got {self.leak}")
        if self.bound_scale <= 0.0:
            raise ValueError(f"bound_scale must be > 0, got {self.bound_scale}")
        if self.default_ticks < 1:
            raise ValueError("default_ticks must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecurrentCoreConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class CausalRoPEALiBiAttention(nn.Module):
    """Causal multi-head self-attention combining relative RoPE with learnable ALiBi slopes.

    Purely relative (strictly shift-invariant to ``position_ids + c``) with geometric
    initial slopes spanning sharp local clause reading (0.60) to long-range wall/state
    lookup (0.002).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope: RotaryEmbedding,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope = rope

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        # 6 sharp local wavefront heads (0.60..0.12) + 1 mid-range (0.04) + 1 global head (0.002)
        # for long-range WALL/stack lookup in code_grid_stack without hurting local logic carry.
        if n_heads == 8:
            init_slopes = [0.60, 0.48, 0.38, 0.28, 0.20, 0.12, 0.04, 0.002]
        elif n_heads == 1:
            init_slopes = [0.25]
        else:
            ratio = (0.004 / 0.60) ** (1.0 / (n_heads - 1))
            init_slopes = [0.60 * (ratio**i) for i in range(n_heads)]
        self.log_slopes = nn.Parameter(
            torch.tensor(init_slopes, dtype=torch.float32).clamp(min=1e-4).log()
        )

    def build_attn_bias(
        self,
        neg_rel_dist: torch.Tensor,
        causal_pad_inf: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``(B, H, L, L)`` additive ALiBi + causal + pad attention bias."""
        slopes = self.log_slopes.exp().clamp(max=2.0).to(dtype=neg_rel_dist.dtype)
        return slopes.view(1, self.n_heads, 1, 1) * neg_rel_dist + causal_pad_inf

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        inv_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if cos is None or sin is None or attn_bias is None or inv_mask_3d is None:
            g_cos, g_sin, neg_rel_dist, causal_pad_inf, g_inv_mask_3d = (
                _build_shared_attn_geometry(self.rope, attention_mask, position_ids, x.dtype)
            )
            if cos is None:
                cos = g_cos
            if sin is None:
                sin = g_sin
            if attn_bias is None:
                attn_bias = self.build_attn_bias(neg_rel_dist, causal_pad_inf)
            if inv_mask_3d is None:
                inv_mask_3d = g_inv_mask_3d

        q = _apply_rope_cached(q, cos, sin)
        k = _apply_rope_cached(k, cos, sin)

        dropout_p = self.attn_drop.p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=dropout_p,
            scale=self.scale,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        out = self.o_proj(out)
        return out.masked_fill(inv_mask_3d, 0.0)


class CausalDepthwiseConv(nn.Module):
    """Strictly causal depthwise-separable Conv1d for exact local token adjacency.

    Zero sensitivity to sequence length, right padding, or absolute position shifts;
    connects delimiter boundaries (``P_dst -> [SEP] -> P_left``, ``[QUERY] -> P_q -> [ANS]``,
    ``HALT -> [ANS]``) without consuming attention head capacity.
    """

    def __init__(self, d_model: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.kernel_size,
            groups=d_model,
            bias=False,
        )
        self.pw = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        inv_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xt = x.transpose(1, 2)  # (B, D, L)
        if self.kernel_size > 1:
            xt = F.pad(xt, (self.kernel_size - 1, 0))
        y = self.dw(xt).transpose(1, 2)
        if inv_mask_3d is None:
            inv_mask_3d = (~attention_mask).unsqueeze(-1)
        return self.pw(y).masked_fill(inv_mask_3d, 0.0)


class CausalPreludeBlock(nn.Module):
    """Single causal RoPE+ALiBi+Conv3 contextual Prelude block run once before tick 1."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope: RotaryEmbedding,
        *,
        conv_kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalRoPEALiBiAttention(d_model, n_heads, rope, dropout=dropout)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_kernel_size)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        neg_rel_dist: torch.Tensor | None = None,
        causal_pad_inf: torch.Tensor | None = None,
        inv_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inv_mask_3d is None:
            inv_mask_3d = (~attention_mask).unsqueeze(-1)
        attn_bias = (
            self.attn.build_attn_bias(neg_rel_dist, causal_pad_inf)
            if (neg_rel_dist is not None and causal_pad_inf is not None)
            else None
        )
        u1 = self.norm1(x)
        x = (
            x
            + self.attn(
                u1,
                attention_mask,
                position_ids,
                cos=cos,
                sin=sin,
                attn_bias=attn_bias,
                inv_mask_3d=inv_mask_3d,
            )
            + self.conv(u1, attention_mask, inv_mask_3d=inv_mask_3d)
        ).masked_fill(inv_mask_3d, 0.0)
        x = (x + self.ffn(self.norm2(x)).masked_fill(inv_mask_3d, 0.0)).masked_fill(
            inv_mask_3d, 0.0
        )
        return x


class BoundedPreLNSubLayer(nn.Module):
    """One Bounded Pre-LN causal transition sub-layer with RISK-01 Lyapunov contraction.

    Update equation:
        u1 = LN1(h) + x_scale * x_anchor
        d_attn = bound_scale * tanh((CausalRoPEALiBiAttn(u1) + CausalDWConv(u1)) / bound_scale)
        h_mid  = (1 - leak) * h + d_attn
        u2 = LN2(h_mid)
        d_mlp  = bound_scale * tanh((SwiGLU(u2) + apply_delta_w(u2, delta_w)) / bound_scale)
        h_next = h_mid + d_mlp

    Because ``|d_attn| <= bound_scale``, ``|d_mlp| <= bound_scale``, and ``0 < leak < 1``,
    every coordinate is strictly trapped inside ``[-2*bound_scale/leak, +2*bound_scale/leak]``
    for all rollout horizons ``T = 1 .. infinity`` while retaining a smooth Pre-LN gradient
    highway near 0.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope: RotaryEmbedding,
        *,
        conv_kernel_size: int = 3,
        leak: float = 0.08,
        bound_scale: float = 1.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.leak = float(leak)
        self.bound_scale = float(bound_scale)
        self.inv_bound_scale = 1.0 / self.bound_scale
        self.one_minus_leak = 1.0 - self.leak
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalRoPEALiBiAttention(d_model, n_heads, rope, dropout=dropout)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_kernel_size)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.x_scale = nn.Parameter(torch.full((d_model,), 0.5))

    def forward(
        self,
        h: torch.Tensor,
        x_anchor: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        delta_w: DeltaWHook = None,
        return_saturation: bool = False,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        inv_mask_3d: torch.Tensor | None = None,
        x_scaled: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inv_mask_3d is None:
            inv_mask_3d = (~attention_mask).unsqueeze(-1)
        anchor_term = (self.x_scale * x_anchor) if x_scaled is None else x_scaled
        u1 = (self.norm1(h) + anchor_term).masked_fill(inv_mask_3d, 0.0)
        mix = self.attn(
            u1,
            attention_mask,
            position_ids,
            cos=cos,
            sin=sin,
            attn_bias=attn_bias,
            inv_mask_3d=inv_mask_3d,
        ) + self.conv(u1, attention_mask, inv_mask_3d=inv_mask_3d)
        t_attn = torch.tanh(mix * self.inv_bound_scale)
        h = (self.one_minus_leak * h + self.bound_scale * t_attn).masked_fill(inv_mask_3d, 0.0)

        u2 = self.norm2(h)
        mlp_out = self.ffn(u2)
        if delta_w is not None:
            mlp_out = mlp_out + apply_delta_w(u2, delta_w)
        t_mlp = torch.tanh(mlp_out * self.inv_bound_scale)
        h = (h + self.bound_scale * t_mlp).masked_fill(inv_mask_3d, 0.0)

        if not return_saturation:
            return h
        # Mean update activation magnitude in [0, 1] for M1/M2 diagnostics
        sat = 0.5 * (t_attn.abs().mean(dim=-1) + t_mlp.abs().mean(dim=-1))
        sat = sat.masked_fill(~attention_mask, 0.0)
        denom = attention_mask.sum(dim=1).clamp(min=1).to(dtype=sat.dtype)
        return h, sat.sum(dim=1) / denom


class SharedRecurrentCoreBlock(nn.Module):
    """Shared recurrent tick operator stacking ``n_core_sublayers`` BoundedPreLNSubLayers.

    With the default ``n_core_sublayers=2``, a single tick executes a complete 2-hop
    read-and-update cycle (e.g., evaluate clause LHS -> update state carrier at ``[SEP]``
    or execute op -> update grid/register state), aligning 1 thinking tick with 1 step
    of sequential algorithmic depth.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope: RotaryEmbedding,
        *,
        n_sublayers: int = 2,
        conv_kernel_size: int = 3,
        leak: float = 0.08,
        bound_scale: float = 1.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.sublayers = nn.ModuleList(
            [
                BoundedPreLNSubLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    rope=rope,
                    conv_kernel_size=conv_kernel_size,
                    leak=leak,
                    bound_scale=bound_scale,
                    dropout=dropout,
                )
                for _ in range(n_sublayers)
            ]
        )

    def build_step_cache(
        self,
        x_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        neg_rel_dist: torch.Tensor,
        causal_pad_inf: torch.Tensor,
        inv_mask_3d: torch.Tensor,
    ) -> _CoreStepCache:
        """Precompute tick-invariant ALiBi biases and scaled anchors for all core sublayers."""
        biases = [
            layer.attn.build_attn_bias(neg_rel_dist, causal_pad_inf)
            for layer in self.sublayers
        ]
        x_anchors = [layer.x_scale * x_emb for layer in self.sublayers]
        return _CoreStepCache(
            cos=cos,
            sin=sin,
            inv_mask_3d=inv_mask_3d,
            sublayer_attn_biases=biases,
            sublayer_x_anchors=x_anchors,
        )

    def forward(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        delta_w: DeltaWHook = None,
        return_aux: bool = False,
        step_cache: _CoreStepCache | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if step_cache is None:
            if not return_aux:
                for layer in self.sublayers:
                    h = layer(h, x_emb, attention_mask, position_ids, delta_w=delta_w)
                return h

            sat_sum = torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
            for layer in self.sublayers:
                h, sat = layer(
                    h,
                    x_emb,
                    attention_mask,
                    position_ids,
                    delta_w=delta_w,
                    return_saturation=True,
                )
                sat_sum = sat_sum + sat
            return h, {"gate_mean": sat_sum / max(1, len(self.sublayers))}

        cos = step_cache.cos
        sin = step_cache.sin
        inv_mask_3d = step_cache.inv_mask_3d
        biases = step_cache.sublayer_attn_biases
        x_anchors = step_cache.sublayer_x_anchors

        if not return_aux:
            for idx, layer in enumerate(self.sublayers):
                h = layer(
                    h,
                    x_emb,
                    attention_mask,
                    position_ids,
                    delta_w=delta_w,
                    cos=cos,
                    sin=sin,
                    attn_bias=biases[idx],
                    inv_mask_3d=inv_mask_3d,
                    x_scaled=x_anchors[idx],
                )
            return h

        sat_sum = torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
        for idx, layer in enumerate(self.sublayers):
            h, sat = layer(
                h,
                x_emb,
                attention_mask,
                position_ids,
                delta_w=delta_w,
                return_saturation=True,
                cos=cos,
                sin=sin,
                attn_bias=biases[idx],
                inv_mask_3d=inv_mask_3d,
                x_scaled=x_anchors[idx],
            )
            sat_sum = sat_sum + sat
        return h, {"gate_mean": sat_sum / max(1, len(self.sublayers))}


class RecurrentCoreModel(nn.Module):
    """M1 Continuous Latent Recurrent Core v2.1 (~0.420M params, strictly <= M0 0.478M)."""

    def __init__(self, config: RecurrentCoreConfig | None = None) -> None:
        super().__init__()
        self.config = config or RecurrentCoreConfig()
        cfg = self.config

        self.prelude = GearPrelude(cfg.vocab_size, cfg.d_model, pad_id=cfg.pad_id)
        self.rope = RotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_pos=cfg.rope_max_pos,
            base=cfg.rope_base,
        )
        self.prelude_blocks = nn.ModuleList(
            [
                CausalPreludeBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_prelude,
                    rope=self.rope,
                    conv_kernel_size=cfg.conv_kernel_size,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_prelude_layers)
            ]
        )
        self.anchor_norm = nn.LayerNorm(cfg.d_model)
        self.core = SharedRecurrentCoreBlock(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff_core,
            rope=self.rope,
            n_sublayers=cfg.n_core_sublayers,
            conv_kernel_size=cfg.conv_kernel_size,
            leak=cfg.leak,
            bound_scale=cfg.bound_scale,
            dropout=cfg.dropout,
        )
        self.h_init = nn.Parameter(torch.zeros(cfg.d_model))
        self.coda = GearCoda(cfg.d_model, l_out=cfg.l_out, vocab_size=cfg.vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        # Xavier uniform breaks attention symmetry at tick 1 (essential for multi-way Boolean parity)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.1)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.h_init)

    def _resolve_position_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if position_ids is not None:
            return position_ids.to(device=input_ids.device, dtype=torch.long)
        if self.training and self.config.pos_jitter_prob > 0.0:
            return sample_clause_jitter_positions(
                input_ids,
                attention_mask,
                max_pos=self.config.pos_jitter_max_pos,
                prob=self.config.pos_jitter_prob,
            )
        bsz, seq_len = input_ids.shape
        return (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(bsz, seq_len)
        )

    def _encode_prelude_with_geometry(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        x_raw, z_task, mask = self.prelude(input_ids, attention_mask=attention_mask)
        pos_ids = self._resolve_position_ids(input_ids, mask, position_ids)
        geom = _build_shared_attn_geometry(self.rope, mask, pos_ids, x_raw.dtype)
        cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
        x_emb = x_raw
        for block in self.prelude_blocks:
            x_emb = block(
                x_emb,
                mask,
                pos_ids,
                cos=cos,
                sin=sin,
                neg_rel_dist=neg_rel_dist,
                causal_pad_inf=causal_pad_inf,
                inv_mask_3d=inv_mask_3d,
            )
        x_anchor = self.anchor_norm(x_emb).masked_fill(inv_mask_3d, 0.0)
        return x_anchor, z_task, mask, pos_ids, geom

    def encode_prelude(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run GearPrelude + contextual causal Prelude blocks + anchor LayerNorm once."""
        x_anchor, z_task, mask, pos_ids, _ = self._encode_prelude_with_geometry(
            input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        return x_anchor, z_task, mask, pos_ids

    def init_latent(
        self,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        add_noise: bool | None = None,
    ) -> torch.Tensor:
        """Initialize the continuous latent state sheet h_0 from prelude anchor x_emb."""
        h0 = x_emb + self.h_init.view(1, 1, -1)
        use_noise = self.training if add_noise is None else add_noise
        if use_noise and self.config.init_noise_std > 0.0:
            h0 = h0 + torch.randn_like(h0) * self.config.init_noise_std
        return h0.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def step(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        tick: int,
        delta_w: DeltaWHook = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        return_aux: bool = False,
        _step_cache: _CoreStepCache | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one shared recurrent core tick (DESIGN_SPEC v0.1 + M2/M3/M4 contract).

        ``tick`` is accepted for interface parity across M1..M4 without injecting any
        learned absolute tick embedding, preserving OOD tick extrapolation (INV-2).
        """
        _ = tick
        bsz, seq_len, _ = h.shape
        device = h.device
        if attention_mask is None:
            mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        else:
            mask = attention_mask.to(dtype=torch.bool, device=device)
        if position_ids is None:
            pos_ids = (
                torch.arange(seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )
        else:
            pos_ids = position_ids.to(device=device, dtype=torch.long)
        return self.core(
            h,
            x_emb,
            mask,
            pos_ids,
            delta_w=delta_w,
            return_aux=return_aux,
            step_cache=_step_cache,
        )

    def readout_latent(
        self,
        h_seq: torch.Tensor,
        z_task: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        _batch_idx: torch.Tensor | None = None,
        _last_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extract continuous thought vector h_vec (B, D) from [ANS] slot + z_task residual."""
        if _batch_idx is None or _last_idx is None:
            bsz = h_seq.size(0)
            _batch_idx = torch.arange(bsz, device=h_seq.device)
            _last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        h_ans = h_seq[_batch_idx, _last_idx]
        return h_ans + z_task

    def decode_coda(self, h_final: torch.Tensor) -> torch.Tensor:
        return self.coda(h_final)

    @torch.inference_mode()
    def probe_trajectory_logits(self, h_trajectory: torch.Tensor) -> torch.Tensor:
        """Observer-only Coda readout along a saved latent trajectory (B, T, D) -> (B, T, L_OUT, V).

        Strictly read-only (never fed back into the recurrent loop; respects RISK-04).
        """
        bsz, n_ticks, d_model = h_trajectory.shape
        flat = h_trajectory.reshape(bsz * n_ticks, d_model)
        logits = self.decode_coda(flat)
        return logits.view(bsz, n_ticks, self.config.l_out, self.config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        n_ticks: int | None = None,
        bptt_steps: int | None = None,
        position_ids: torch.Tensor | None = None,
        delta_w: DeltaWHook = None,
        capture_ticks: Sequence[int] | None = None,
        return_aux: bool = False,
        return_hidden_seq: bool = False,
        collect_trajectory: bool = True,
    ) -> torch.Tensor | ForwardOutput:
        """Run Prelude -> Shared Core x n_ticks -> Coda.

        Args:
            n_ticks: Number of recurrent latent ticks T (defaults to config.default_ticks).
            bptt_steps: Optional truncated BPTT window k. Omit or set ``>= n_ticks`` for full BPTT.
            delta_w: Optional M3/M4 low-rank weight delta hook passed to every core tick.
            capture_ticks: Optional 1-indexed ticks whose Coda logits are returned in
                ``aux["logits_by_tick"]`` in a single forward pass.
            return_aux: When True, return ``ForwardOutput`` with aux dictionary.
            return_hidden_seq: When True (with ``return_aux=True``), also include final
                sequence hidden states ``h_seq_final`` ``(B, L, D)`` in ``aux`` for
                training-only external probes (never stored in model weights or used at eval).
            collect_trajectory: When True (default), record per-tick ``h_trajectory``,
                ``h_norms``, ``step_deltas``, and ``gate_means`` in ``aux``. Set to False
                during training to skip diagnostic allocations on non-captured ticks.
        """
        ticks = int(self.config.default_ticks if n_ticks is None else n_ticks)
        if ticks < 1:
            raise ValueError(f"n_ticks must be >= 1, got {ticks}")

        capture_set = {int(t) for t in capture_ticks} if capture_ticks is not None else set()
        if capture_set:
            max_cap = max(capture_set)
            if max_cap > ticks:
                ticks = max_cap
            if min(capture_set) < 1:
                raise ValueError(f"capture_ticks must be >= 1, got {sorted(capture_set)}")

        x_emb, z_task, mask, pos_ids, geom = self._encode_prelude_with_geometry(
            input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
        h = self.init_latent(x_emb, mask)

        # Precompute tick-invariant ALiBi biases and scaled anchors once outside the T loop.
        step_cache = self.core.build_step_cache(
            x_emb, cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d
        )

        use_tbptt = (
            self.training
            and torch.is_grad_enabled()
            and bptt_steps is not None
            and 0 < int(bptt_steps) < ticks
        )
        grad_start_tick = (ticks - int(bptt_steps) + 1) if use_tbptt else 1

        record_diag = return_aux and collect_trajectory
        traj_vecs: list[torch.Tensor] = []
        h_norms: list[torch.Tensor] = []
        step_deltas: list[torch.Tensor] = []
        gate_means: list[torch.Tensor] = []
        logits_by_tick: dict[int, torch.Tensor] = {}

        bsz = h.size(0)
        batch_idx = torch.arange(bsz, device=h.device)
        last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)

        prev_vec: torch.Tensor | None = None
        if record_diag:
            prev_vec = self.readout_latent(
                h, z_task, mask, _batch_idx=batch_idx, _last_idx=last_idx
            ).detach()

        for tick in range(1, ticks + 1):
            if use_tbptt and tick < grad_start_tick:
                with torch.no_grad():
                    step_res = self.step(
                        h,
                        x_emb.detach(),
                        tick,
                        delta_w=delta_w,
                        attention_mask=mask,
                        position_ids=pos_ids,
                        return_aux=record_diag,
                        _step_cache=step_cache,
                    )
                if record_diag:
                    h, step_aux = step_res  # type: ignore[misc]
                else:
                    h = step_res  # type: ignore[assignment]
                    step_aux = None
            else:
                if use_tbptt and tick == grad_start_tick:
                    h = h.detach()
                step_res = self.step(
                    h,
                    x_emb,
                    tick,
                    delta_w=delta_w,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    return_aux=record_diag,
                    _step_cache=step_cache,
                )
                if record_diag:
                    h, step_aux = step_res  # type: ignore[misc]
                else:
                    h = step_res  # type: ignore[assignment]
                    step_aux = None

            need_vec = record_diag or (tick in capture_set) or (tick == ticks)
            if need_vec:
                h_vec = self.readout_latent(
                    h, z_task, mask, _batch_idx=batch_idx, _last_idx=last_idx
                )
                if tick in capture_set:
                    logits_by_tick[tick] = self.decode_coda(h_vec)
                if record_diag:
                    vec_det = h_vec.detach()
                    traj_vecs.append(vec_det)
                    h_norms.append(vec_det.norm(dim=-1))
                    assert prev_vec is not None
                    step_deltas.append((vec_det - prev_vec).norm(dim=-1))
                    prev_vec = vec_det
                    if step_aux is not None:
                        gate_means.append(step_aux["gate_mean"].detach())
                if tick == ticks:
                    h_final = h_vec

        logits = (
            logits_by_tick[ticks]
            if ticks in logits_by_tick
            else self.decode_coda(h_final)
        )

        if not return_aux:
            return logits

        aux: dict[str, Any] = {
            "n_ticks": ticks,
            "bptt_steps": int(bptt_steps) if use_tbptt else ticks,
            "position_ids": pos_ids,
        }
        if record_diag:
            aux["h_trajectory"] = torch.stack(traj_vecs, dim=1)  # (B, T, D)
            aux["h_norms"] = torch.stack(h_norms, dim=1)  # (B, T)
            aux["step_deltas"] = torch.stack(step_deltas, dim=1)  # (B, T)
            aux["gate_means"] = torch.stack(gate_means, dim=1)  # (B, T)
        if capture_set:
            aux["logits_by_tick"] = logits_by_tick
        if return_hidden_seq:
            aux["h_seq_final"] = h
        return ForwardOutput(
            logits=logits,
            h_final=h_final,
            z_task=z_task,
            aux=aux,
        )

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self, trainable_only: bool = True) -> dict[str, int]:
        def _cnt(mod: nn.Module) -> int:
            if trainable_only:
                return sum(p.numel() for p in mod.parameters() if p.requires_grad)
            return sum(p.numel() for p in mod.parameters())

        prelude_emb = _cnt(self.prelude)
        prelude_enc = _cnt(self.prelude_blocks) + _cnt(self.anchor_norm)
        core = _cnt(self.core) + (
            self.h_init.numel() if (not trainable_only or self.h_init.requires_grad) else 0
        )
        coda = _cnt(self.coda)
        return {
            "total": prelude_emb + prelude_enc + core + coda,
            "prelude_emb": prelude_emb,
            "prelude_enc": prelude_enc,
            "core": core,
            "coda": coda,
        }

    @classmethod
    def from_checkpoint(
        cls,
        payload: dict[str, Any],
        *,
        map_location: str = "cpu",
    ) -> "RecurrentCoreModel":
        gearlang_schema = payload.get("gearlang_schema") or payload.get("schema_version")
        if gearlang_schema != SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint schema mismatch: expected {SCHEMA_VERSION!r}, got {gearlang_schema!r}"
            )
        model_type = payload.get("model_type")
        if model_type != "recurrent_core":
            raise ValueError(
                f"Checkpoint model_type mismatch: expected 'recurrent_core', got {model_type!r}"
            )
        cfg_dict = payload.get("model_config") or payload.get("config")
        if not isinstance(cfg_dict, dict):
            raise ValueError("Checkpoint is missing 'model_config' dict")
        cfg = RecurrentCoreConfig.from_dict(cfg_dict)
        model = cls(cfg)
        state = payload.get("state_dict") or payload.get("model_state_dict")
        if state is None:
            raise ValueError("Checkpoint is missing 'state_dict'")
        model.load_state_dict(state, strict=True)
        model.to(map_location)
        model.eval()
        return model