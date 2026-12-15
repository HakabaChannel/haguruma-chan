"""M2 Synchronized Continuous Thought Machine (SyncCTM) Model (T-M2-01).

Upgrades the M1 Recurrent Core (Prelude -> Shared Recurrent Core x T -> Coda) into a
biologically inspired Continuous Thought Machine (CTM) operating strictly in continuous
latent space (RISK-04) within the Stage 1 CPU budget (INV-1, ~0.48M params):

  1. Neuron-Level Models (NLMs):
     Each latent neuron d in {0..D-1} maintains a sliding activity history buffer of
     length M (default M=8) and applies its own PRIVATE 2-layer temporal MLP (non-shared
     weights across neurons) to produce bounded firing activity z_t in [-1, 1]^D.
  2. Decayed Synchrony Matrix S_t:
     All D=128 neurons are organized into G=16 ensembles (D_g=8 neurons each). Pairwise
     ensemble inner products C_t = (Z_t Z_t^T) / sqrt(D_g) are accumulated via O(1)/tick
     exponentially decayed recurrences with learnable symmetric multi-frequency decay
     rates r_ij = softplus((lambda_ij + lambda_ji) / 2):
         alpha_t = exp(-r) * alpha_{t-1} + C_t
         beta_t  = exp(-r) * beta_{t-1}  + 1
         S_t     = alpha_t / sqrt(beta_t + eps)   in R^{B x G x G}
     The upper-triangular synchrony representation s_t in R^{G(G+1)/2} directly drives:
       (a) Next-step recurrent control (bounded FiLM/residual modulation of h_{t+1}), AND
       (b) Output decoding (synchrony-fused Coda readout -> logits_t).
  3. Certainty-Based 2-Point Loss & Adaptive Compute Halting:
     Domain-agnostic inverse-perplexity certainty C_t = exp(-H_active(logits_t)) in (0, 1]
     trains with the CTM 2-point loss (minimum-loss tick t_1* + maximum-certainty tick t_2*)
     plus lightweight wrong-tick overconfidence calibration. At inference, each sample halts
     early as soon as C_t >= tau with prediction stability, stretching average thinking
     ticks T automatically with problem difficulty while saving CPU compute on easy items.

Forward-compatible with M3 (Fast Weights) and M4 (GearSmith Hypernetwork) via the
identical ``delta_w: DeltaWHook`` contract (INV-4).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Sequence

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
    sample_clause_jitter_positions,
)
from haguruma.models.recurrent_core import (
    CausalPreludeBlock,
    DeltaWHook,
    RecurrentCoreConfig,
    RecurrentCoreModel,
    SharedRecurrentCoreBlock,
    _CoreStepCache,
    _build_shared_attn_geometry,
)


@dataclass(frozen=True)
class SyncCTMConfig:
    """Immutable architecture configuration for M2 SyncCTMModel."""

    model_type: str = "sync_ctm"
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
    max_seq_len: int = MAX_SEQ_LEN
    rope_max_pos: int = 256
    rope_base: float = 1000.0
    dropout: float = 0.0
    pos_jitter_prob: float = 0.15
    pos_jitter_max_pos: int = MAX_SEQ_LEN
    init_noise_std: float = 0.0
    # CTM-specific hyperparameters
    history_len: int = 8
    nlm_hidden: int = 8
    n_sync_groups: int = 16
    sync_ctrl_scale: float = 0.10
    sync_ctrl_bound: float = 1.0
    sync_out_scale: float = 0.25
    default_train_ticks: int = 12
    default_max_ticks: int = 24
    default_min_halt_ticks: int = 2
    default_certainty_threshold: float = 0.92
    default_halt_patience: int = 2

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.d_model % self.n_sync_groups != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_sync_groups ({self.n_sync_groups})"
            )
        if self.history_len < 2:
            raise ValueError(f"history_len must be >= 2, got {self.history_len}")
        if self.nlm_hidden < 1:
            raise ValueError(f"nlm_hidden must be >= 1, got {self.nlm_hidden}")
        if not (0.0 < self.leak < 1.0):
            raise ValueError(f"leak must lie in (0, 1), got {self.leak}")
        if self.bound_scale <= 0.0 or self.sync_ctrl_bound <= 0.0:
            raise ValueError("bound_scale and sync_ctrl_bound must be > 0")
        if not (0.0 < self.default_certainty_threshold <= 1.0):
            raise ValueError("default_certainty_threshold must lie in (0, 1]")
        if self.default_min_halt_ticks < 1:
            raise ValueError("default_min_halt_ticks must be >= 1")
        if self.default_halt_patience < 1:
            raise ValueError("default_halt_patience must be >= 1")

    @property
    def sync_triu_dim(self) -> int:
        return (self.n_sync_groups * (self.n_sync_groups + 1)) // 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SyncCTMConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_m1_config(cls, m1_cfg: RecurrentCoreConfig, **overrides: Any) -> "SyncCTMConfig":
        base: dict[str, Any] = {
            "schema_version": m1_cfg.schema_version,
            "vocab_size": m1_cfg.vocab_size,
            "pad_id": m1_cfg.pad_id,
            "l_out": m1_cfg.l_out,
            "d_model": m1_cfg.d_model,
            "n_heads": m1_cfg.n_heads,
            "n_prelude_layers": m1_cfg.n_prelude_layers,
            "n_core_sublayers": m1_cfg.n_core_sublayers,
            "d_ff_prelude": m1_cfg.d_ff_prelude,
            "d_ff_core": m1_cfg.d_ff_core,
            "conv_kernel_size": m1_cfg.conv_kernel_size,
            "leak": m1_cfg.leak,
            "bound_scale": m1_cfg.bound_scale,
            "max_seq_len": m1_cfg.max_seq_len,
            "rope_max_pos": m1_cfg.rope_max_pos,
            "rope_base": m1_cfg.rope_base,
            "dropout": m1_cfg.dropout,
            "pos_jitter_prob": m1_cfg.pos_jitter_prob,
            "pos_jitter_max_pos": m1_cfg.pos_jitter_max_pos,
            "init_noise_std": m1_cfg.init_noise_std,
        }
        base.update(overrides)
        return cls(**base)


class PrivateNeuronLevelModel(nn.Module):
    """True per-neuron private temporal MLP (Neuron-Level Model, NLM).

    Each neuron d in {0..D-1} owns independent parameters ``(W1[d], b1[d], W2[d], b2[d])``
    operating strictly on its own sliding pre-activation history of length ``M``.
    """

    def __init__(self, d_model: int, history_len: int = 8, nlm_hidden: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.history_len = int(history_len)
        self.nlm_hidden = int(nlm_hidden)

        self.in_norm = nn.LayerNorm(self.d_model)
        self.w1 = nn.Parameter(torch.empty(self.d_model, self.history_len, self.nlm_hidden))
        self.b1 = nn.Parameter(torch.zeros(self.d_model, self.nlm_hidden))
        self.w2 = nn.Parameter(torch.empty(self.d_model, self.nlm_hidden))
        self.b2 = nn.Parameter(torch.zeros(self.d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.w1.view(self.d_model * self.history_len, self.nlm_hidden))
        nn.init.zeros_(self.b1)
        bound = 1.0 / math.sqrt(max(1, self.nlm_hidden))
        nn.init.uniform_(self.w2, -bound, bound)
        nn.init.zeros_(self.b2)

    def init_history(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_model, self.history_len), device=device, dtype=dtype)

    def update_and_fire(
        self,
        a_t: torch.Tensor,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Push normalized pre-activation ``a_t (B, D)`` into history and fire ``z_t (B, D)``."""
        a_norm = self.in_norm(a_t)
        next_history = torch.cat((history[:, :, 1:], a_norm.unsqueeze(-1)), dim=-1)
        # Per-neuron private 2-layer MLP: (B, D, M) x (D, M, K) -> (B, D, K) -> (B, D)
        hid = F.silu(torch.einsum("bdm,dmk->bdk", next_history, self.w1) + self.b1.unsqueeze(0))
        z_t = torch.tanh(torch.einsum("bdk,dk->bd", hid, self.w2) + self.b2.unsqueeze(0))
        return z_t, next_history


class DecayedSynchronyModule(nn.Module):
    """O(1)-per-tick exponentially decayed synchrony matrix S_t across all D neurons.

    Reshapes post-activations ``z_t (B, D)`` into ``G`` ensembles of size ``D_g = D / G``
    and maintains the exact exponentially weighted inner-product recurrence:
        C_t     = (Z_t @ Z_t^T) / sqrt(D_g)
        alpha_t = exp(-r) * alpha_{t-1} + C_t
        beta_t  = exp(-r) * beta_{t-1}  + 1
        S_t     = alpha_t / sqrt(beta_t + eps)
    with symmetric learnable multi-frequency decay rates ``r_ij >= 0``.
    """

    def __init__(self, d_model: int, n_groups: int = 16, max_decay_rate: float = 3.0) -> None:
        super().__init__()
        if d_model % n_groups != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_groups ({n_groups})")
        self.d_model = int(d_model)
        self.n_groups = int(n_groups)
        self.group_dim = self.d_model // self.n_groups
        self.scale = 1.0 / math.sqrt(self.group_dim)
        self.max_decay_rate = float(max_decay_rate)
        self.triu_dim = (self.n_groups * (self.n_groups + 1)) // 2

        # Multi-frequency initialization spanning slow memory (r~0.08) to fast edges (r~0.75)
        idx = torch.linspace(0.0, 1.0, self.n_groups)
        freq_grid = 0.5 * (idx.unsqueeze(1) + idx.unsqueeze(0))
        init_rates = 0.08 * (0.75 / 0.08) ** freq_grid
        # Inverse softplus: log(exp(r) - 1)
        init_logits = torch.log(torch.expm1(init_rates).clamp(min=1e-4))
        self.decay_logits = nn.Parameter(init_logits)

        triu_r, triu_c = torch.triu_indices(self.n_groups, self.n_groups, offset=0)
        self.register_buffer("triu_rows", triu_r, persistent=False)
        self.register_buffer("triu_cols", triu_c, persistent=False)
        self.triu_norm = nn.LayerNorm(self.triu_dim)

    def decay_rates(self) -> torch.Tensor:
        """Return symmetric non-negative decay rates ``r (G, G)``."""
        sym = 0.5 * (self.decay_logits + self.decay_logits.transpose(0, 1))
        return F.softplus(sym).clamp(max=self.max_decay_rate)

    def decay_factors(self, dtype: torch.dtype) -> torch.Tensor:
        """Return symmetric retention factors ``gamma = exp(-r) in (0, 1]`` of shape ``(1, G, G)``."""
        return torch.exp(-self.decay_rates()).to(dtype=dtype).unsqueeze(0)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.zeros((batch_size, self.n_groups, self.n_groups), device=device, dtype=dtype)
        beta = torch.zeros((batch_size, self.n_groups, self.n_groups), device=device, dtype=dtype)
        return alpha, beta

    def update(
        self,
        z_t: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        *,
        gamma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update ``(alpha, beta)`` and return ``(S_t, s_vec, next_alpha, next_beta)``."""
        bsz = z_t.size(0)
        z_grp = z_t.view(bsz, self.n_groups, self.group_dim)
        c_t = torch.bmm(z_grp, z_grp.transpose(1, 2)) * self.scale
        if gamma is None:
            gamma = self.decay_factors(z_t.dtype)
        next_alpha = gamma * alpha + c_t
        next_beta = gamma * beta + 1.0
        s_mat = next_alpha / torch.sqrt(next_beta + 1e-6)
        s_triu = s_mat[:, self.triu_rows, self.triu_cols]
        s_vec = self.triu_norm(s_triu)
        return s_mat, s_vec, next_alpha, next_beta


class SyncStepController(nn.Module):
    """Maps synchrony representation ``s_t`` to bounded next-step core modulation."""

    def __init__(
        self,
        sync_dim: int,
        d_model: int,
        *,
        scale: float = 0.15,
        bound: float = 1.0,
    ) -> None:
        super().__init__()
        self.bound = float(bound)
        self.inv_bound = 1.0 / self.bound
        self.fc1 = nn.Linear(sync_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model * 2)
        self.ctrl_scale = nn.Parameter(torch.full((d_model,), float(scale)))

    def forward(self, s_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bounded ``(global_mod, ans_mod)`` each of shape ``(B, D)``."""
        raw = self.fc2(F.silu(self.fc1(s_vec)))
        g_raw, a_raw = raw.chunk(2, dim=-1)
        scale = self.ctrl_scale.unsqueeze(0)
        g_mod = scale * self.bound * torch.tanh(g_raw * self.inv_bound)
        a_mod = scale * self.bound * torch.tanh(a_raw * self.inv_bound)
        return g_mod, a_mod


class SyncCodaReadout(nn.Module):
    """Fuses synchrony pattern ``s_t`` with continuous latent state ``a_t`` for Coda decoding."""

    def __init__(self, sync_dim: int, d_model: int, *, out_scale: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sync_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Linear(sync_dim, d_model)
        self.out_scale = nn.Parameter(torch.full((d_model,), float(out_scale)))

    def forward(self, a_t: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor:
        sync_feat = self.proj(s_vec)
        gate_val = torch.sigmoid(self.gate(s_vec))
        # Multiplicative synchrony gating + additive synchrony readout
        return a_t * (1.0 + 0.35 * (gate_val - 0.5)) + self.out_scale.unsqueeze(0) * sync_feat


def compute_certainty_details(
    logits: torch.Tensor,
    *,
    pad_id: int = PAD_ID,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute domain-agnostic certainty from ``(..., L_OUT, V)`` logits.

    Active-slot weighting sets slot 0 weight = 1.0 and slots 1..L_OUT-1 weight =
    ``(1 - P(PAD)).detach()``. Thus 1-slot logic tasks automatically measure slot-0
    uncertainty while 4-slot code tasks average across all 4 active slots without ever
    passing domain labels at inference.

    Primary certainty metric is inverse perplexity ``C_t = exp(-H_active)`` in ``(0, 1]``:
      - 50/50 binary guess  -> C_t = 0.50
      - 90/10 binary belief -> C_t = 0.72
      - 98/02 binary belief -> C_t = 0.91
      - 99.5/0.5 belief     -> C_t = 0.97
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    slot_ent = (-(probs * log_probs).sum(dim=-1)).clamp(min=0.0)  # (..., L_OUT)
    slot_top1 = probs.max(dim=-1).values  # (..., L_OUT)

    l_out = logits.size(-2)
    vocab_size = logits.size(-1)
    weights = torch.ones_like(slot_ent)
    if l_out > 1:
        pad_prob = probs[..., 1:, pad_id].detach()
        weights[..., 1:] = (1.0 - pad_prob).clamp(min=0.0, max=1.0)
    w_sum = weights.sum(dim=-1).clamp(min=eps)

    active_ent = (slot_ent * weights).sum(dim=-1) / w_sum
    certainty = torch.exp(-active_ent).clamp(min=0.0, max=1.0)
    entropy_norm = (1.0 - active_ent / math.log(max(2, vocab_size))).clamp(min=0.0, max=1.0)
    top1_prob = (slot_top1 * weights).sum(dim=-1) / w_sum
    return {
        "certainty": certainty,
        "active_entropy": active_ent,
        "entropy_norm": entropy_norm,
        "top1_prob": top1_prob,
    }


def compute_certainty(logits: torch.Tensor, *, pad_id: int = PAD_ID) -> torch.Tensor:
    """Return primary inverse-perplexity certainty ``C_t in (0, 1]`` for ``(..., L_OUT, V)`` logits."""
    return compute_certainty_details(logits, pad_id=pad_id)["certainty"]


def compute_ctm_two_point_loss(
    logits_all: torch.Tensor,
    certainties: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    inactive_slot_weight: float = 0.25,
    calib_weight: float = 0.08,
    wrong_cert_cap: float = 0.55,
    correct_cert_target: float = 0.97,
    early_correct_bonus: float = 0.25,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute CTM 2-point loss (min-loss tick + max-certainty tick) with calibration.

    Args:
        logits_all: ``(B, T, L_OUT, V)`` output logits across all thinking ticks.
        certainties: ``(B, T)`` differentiable certainty scores per sample and tick.
        target_ids: ``(B, L_OUT)`` gold answer token IDs.
        target_mask: ``(B, L_OUT)`` boolean active output slot mask.
        sample_weights: Optional ``(B,)`` per-sample loss multipliers (e.g. domain weights).
        inactive_slot_weight: Relative CE weight on inactive (PAD) slots.
        calib_weight: Weight on wrong-tick overconfidence / correct-tick confidence shaping.
    """
    bsz, n_ticks, l_out, vocab_size = logits_all.shape
    device = logits_all.device

    # Per-(sample, tick, slot) cross-entropy
    targets_exp = target_ids.unsqueeze(1).expand(bsz, n_ticks, l_out)
    ce_flat = F.cross_entropy(
        logits_all.reshape(bsz * n_ticks * l_out, vocab_size),
        targets_exp.reshape(bsz * n_ticks * l_out),
        reduction="none",
    ).view(bsz, n_ticks, l_out)

    slot_w = torch.where(
        target_mask,
        torch.ones_like(target_mask, dtype=ce_flat.dtype),
        torch.full_like(target_mask, float(inactive_slot_weight), dtype=ce_flat.dtype),
    ).unsqueeze(1)  # (B, 1, L_OUT)
    loss_bt = (ce_flat * slot_w).sum(dim=-1) / slot_w.sum(dim=-1).clamp(min=1e-6)  # (B, T)

    # 2-point tick selection per sample (detached argmin / argmax indices)
    with torch.no_grad():
        # Tiny monotonic tie-breaker prefers earlier ticks when losses are tied
        tick_eps = torch.arange(n_ticks, device=device, dtype=loss_bt.dtype).unsqueeze(0) * 1e-6
        t1_idx = (loss_bt.detach() + tick_eps).argmin(dim=1)  # (B,) min-loss tick
        t2_idx = certainties.detach().argmax(dim=1)  # (B,) max-certainty tick

    batch_idx = torch.arange(bsz, device=device)
    loss_t1 = loss_bt[batch_idx, t1_idx]
    loss_t2 = loss_bt[batch_idx, t2_idx]
    two_point_per_sample = 0.5 * (loss_t1 + loss_t2)

    if sample_weights is not None:
        w = sample_weights.to(device=device, dtype=two_point_per_sample.dtype)
        two_point_loss = (two_point_per_sample * w).sum() / w.sum().clamp(min=1e-6)
    else:
        two_point_loss = two_point_per_sample.mean()

    overconf_loss = torch.zeros((), device=device, dtype=two_point_loss.dtype)
    underconf_loss = torch.zeros((), device=device, dtype=two_point_loss.dtype)
    if calib_weight > 0.0:
        with torch.no_grad():
            preds = logits_all.argmax(dim=-1)  # (B, T, L_OUT)
            active_m = target_mask.unsqueeze(1)  # (B, 1, L_OUT)
            # Exact match on all slots (active + PAD structure)
            is_correct_bt = (preds == targets_exp).all(dim=-1)
            # Also track active-slot correctness for gentle calibration on multi-slot tasks
            is_active_correct_bt = ((preds == targets_exp) | (~active_m)).all(dim=-1)
            correct_f = (is_correct_bt & is_active_correct_bt).to(dtype=certainties.dtype)
            wrong_f = 1.0 - correct_f
            # Mild early-tick preference so already-solved easy items reach high certainty promptly
            early_w = 1.0 + float(early_correct_bonus) * (
                1.0 - torch.linspace(0.0, 1.0, n_ticks, device=device, dtype=certainties.dtype)
            ).unsqueeze(0)

        overconf_pen = F.relu(certainties - float(wrong_cert_cap)).pow(2) * wrong_f
        underconf_pen = F.relu(float(correct_cert_target) - certainties).pow(2) * correct_f * early_w
        overconf_loss = overconf_pen.sum() / wrong_f.sum().clamp(min=1.0)
        underconf_loss = underconf_pen.sum() / correct_f.sum().clamp(min=1.0)

    total_loss = two_point_loss + float(calib_weight) * (overconf_loss + 0.20 * underconf_loss)
    stats: dict[str, Any] = {
        "total_loss": float(total_loss.detach().item()),
        "two_point_loss": float(two_point_loss.detach().item()),
        "loss_t1": float(loss_t1.detach().mean().item()),
        "loss_t2": float(loss_t2.detach().mean().item()),
        "overconf_loss": float(overconf_loss.detach().item()),
        "underconf_loss": float(underconf_loss.detach().item()),
        "mean_t1": float((t1_idx.float() + 1.0).mean().item()),
        "mean_t2": float((t2_idx.float() + 1.0).mean().item()),
        "t1_indices": t1_idx.detach() + 1,  # 1-indexed
        "t2_indices": t2_idx.detach() + 1,  # 1-indexed
        "loss_bt": loss_bt.detach(),
    }
    return total_loss, stats


class SyncCTMModel(nn.Module):
    """M2 Synchronized Continuous Thought Machine (~0.48M params, CPU-first)."""

    def __init__(self, config: SyncCTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or SyncCTMConfig()
        cfg = self.config

        # Shared M1-compatible Prelude -> Shared Core -> Coda backbone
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

        # M2 CTM modules: Private NLMs, Decayed Synchrony S_t, Sync Control, Sync Readout
        self.nlm = PrivateNeuronLevelModel(
            d_model=cfg.d_model,
            history_len=cfg.history_len,
            nlm_hidden=cfg.nlm_hidden,
        )
        self.synchrony = DecayedSynchronyModule(
            d_model=cfg.d_model,
            n_groups=cfg.n_sync_groups,
        )
        self.sync_ctrl = SyncStepController(
            sync_dim=cfg.sync_triu_dim,
            d_model=cfg.d_model,
            scale=cfg.sync_ctrl_scale,
            bound=cfg.sync_ctrl_bound,
        )
        self.sync_readout = SyncCodaReadout(
            sync_dim=cfg.sync_triu_dim,
            d_model=cfg.d_model,
            out_scale=cfg.sync_out_scale,
        )
        self._init_weights()

    def _init_weights(self) -> None:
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
        self.nlm.reset_parameters()
        # Gentle small init on sync readout/control output projections for smooth M1 warm-start
        nn.init.normal_(self.sync_ctrl.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_ctrl.fc2.bias)
        nn.init.normal_(self.sync_readout.proj[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_readout.proj[-1].bias)
        nn.init.normal_(self.sync_readout.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.sync_readout.gate.bias)

    def load_m1_backbone(self, m1_model: RecurrentCoreModel) -> None:
        """Copy trained M1 Prelude, Shared Core, h_init, and Coda weights losslessly."""
        self.prelude.load_state_dict(m1_model.prelude.state_dict(), strict=True)
        self.prelude_blocks.load_state_dict(m1_model.prelude_blocks.state_dict(), strict=True)
        self.anchor_norm.load_state_dict(m1_model.anchor_norm.state_dict(), strict=True)
        self.core.load_state_dict(m1_model.core.state_dict(), strict=True)
        with torch.no_grad():
            self.h_init.copy_(m1_model.h_init)
        self.coda.load_state_dict(m1_model.coda.state_dict(), strict=True)

    @classmethod
    def from_m1_checkpoint(
        cls,
        payload: dict[str, Any] | str | Path,
        *,
        map_location: str = "cpu",
        **sync_overrides: Any,
    ) -> "SyncCTMModel":
        """Initialize a SyncCTMModel warm-started from a verified M1 checkpoint."""
        if isinstance(payload, (str, Path)):
            payload = torch.load(payload, map_location=map_location, weights_only=False)
        m1_model = RecurrentCoreModel.from_checkpoint(payload, map_location=map_location)
        sync_cfg = SyncCTMConfig.from_m1_config(m1_model.config, **sync_overrides)
        model = cls(sync_cfg)
        model.load_m1_backbone(m1_model)
        model.to(map_location)
        return model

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

    def init_latent(
        self,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        add_noise: bool | None = None,
    ) -> torch.Tensor:
        h0 = x_emb + self.h_init.view(1, 1, -1)
        use_noise = self.training if add_noise is None else add_noise
        if use_noise and self.config.init_noise_std > 0.0:
            h0 = h0 + torch.randn_like(h0) * self.config.init_noise_std
        return h0.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def readout_latent(
        self,
        h_seq: torch.Tensor,
        z_task: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        _batch_idx: torch.Tensor | None = None,
        _last_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _batch_idx is None or _last_idx is None:
            bsz = h_seq.size(0)
            _batch_idx = torch.arange(bsz, device=h_seq.device)
            _last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        return h_seq[_batch_idx, _last_idx] + z_task

    def _apply_sync_control(
        self,
        h: torch.Tensor,
        ctrl_global: torch.Tensor,
        ctrl_ans: torch.Tensor,
        inv_mask_3d: torch.Tensor,
        ans_one_hot: torch.Tensor,
    ) -> torch.Tensor:
        """Inject bounded synchrony feedback into the latent sheet before the next core tick."""
        mod = ctrl_global.unsqueeze(1) + ans_one_hot * ctrl_ans.unsqueeze(1)
        return (h + mod).masked_fill(inv_mask_3d, 0.0)

    def step(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        z_task: torch.Tensor,
        history: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        ctrl_state: tuple[torch.Tensor, torch.Tensor] | None,
        tick: int,
        delta_w: DeltaWHook = None,
        *,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        _step_cache: _CoreStepCache | None = None,
        _gamma: torch.Tensor | None = None,
        _batch_idx: torch.Tensor | None = None,
        _last_idx: torch.Tensor | None = None,
        _ans_one_hot: torch.Tensor | None = None,
        _inv_mask_3d: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one complete SyncCTM thinking tick (Sync Ctrl -> Core -> NLM -> S_t -> Coda)."""
        _ = tick
        if _inv_mask_3d is None:
            _inv_mask_3d = (~attention_mask).unsqueeze(-1)
        if _batch_idx is None or _last_idx is None:
            bsz = h.size(0)
            _batch_idx = torch.arange(bsz, device=h.device)
            _last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        if _ans_one_hot is None:
            _ans_one_hot = torch.zeros(
                (h.size(0), h.size(1), 1), device=h.device, dtype=h.dtype
            )
            _ans_one_hot[_batch_idx, _last_idx, 0] = 1.0

        # 1. Apply previous tick's synchrony control feedback to guide the core transition
        h_in = h
        if ctrl_state is not None:
            h_in = self._apply_sync_control(
                h_in, ctrl_state[0], ctrl_state[1], _inv_mask_3d, _ans_one_hot
            )

        # 2. Shared recurrent core step (with M3/M4 delta_w hook)
        h_next = self.core(
            h_in,
            x_emb,
            attention_mask,
            position_ids,
            delta_w=delta_w,
            return_aux=False,
            step_cache=_step_cache,
        )
        assert isinstance(h_next, torch.Tensor)

        # 3. Extract continuous thought vector & update Private NLMs
        a_t = self.readout_latent(
            h_next, z_task, attention_mask, _batch_idx=_batch_idx, _last_idx=_last_idx
        )
        z_t, next_history = self.nlm.update_and_fire(a_t, history)

        # 4. Update decayed synchrony matrix S_t
        s_mat, s_vec, next_alpha, next_beta = self.synchrony.update(
            z_t, alpha, beta, gamma=_gamma
        )

        # 5. Compute next-step synchrony control AND synchrony-fused output logits
        next_ctrl = self.sync_ctrl(s_vec)
        h_out = self.sync_readout(a_t, s_vec)
        logits_t = self.coda(h_out)
        cert_t = compute_certainty(logits_t, pad_id=self.config.pad_id)

        return {
            "h": h_next,
            "a_t": a_t,
            "z_t": z_t,
            "history": next_history,
            "s_mat": s_mat,
            "s_vec": s_vec,
            "alpha": next_alpha,
            "beta": next_beta,
            "ctrl_global": next_ctrl[0],
            "ctrl_ans": next_ctrl[1],
            "h_out": h_out,
            "logits": logits_t,
            "certainty": cert_t,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        max_ticks: int | None = None,
        bptt_steps: int | None = None,
        position_ids: torch.Tensor | None = None,
        delta_w: DeltaWHook = None,
        adaptive_halt: bool = False,
        certainty_threshold: float | None = None,
        min_halt_ticks: int | None = None,
        halt_patience: int | None = None,
        fallback_best_certainty: bool = True,
        return_aux: bool = False,
        return_hidden_seq: bool = False,
        collect_brainwave: bool = False,
        force_full_ticks: bool = False,
    ) -> torch.Tensor | ForwardOutput:
        """Run SyncCTM across up to ``max_ticks`` ticks with optional adaptive halting.

        - During training (``adaptive_halt=False``): unrolls all ``max_ticks`` ticks and
          returns ``logits_all (B, T, L_OUT, V)`` and ``certainties (B, T)`` in ``aux``
          for the CTM 2-point loss.
        - During adaptive inference (``adaptive_halt=True``): tracks per-sample halting
          when ``certainty >= certainty_threshold`` with ``halt_patience`` consecutive
          stable predictions, stopping the CPU loop early as soon as all items in the
          batch have halted (unless ``force_full_ticks=True`` is set for full-horizon
          visualization in the brainwave viewer).
        """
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
            int(
                self.config.default_min_halt_ticks
                if min_halt_ticks is None
                else min_halt_ticks
            ),
        )
        patience = max(
            1,
            int(
                self.config.default_halt_patience
                if halt_patience is None
                else halt_patience
            ),
        )

        x_emb, z_task, mask, pos_ids, geom = self._encode_prelude_with_geometry(
            input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d = geom
        h = self.init_latent(x_emb, mask)
        step_cache = self.core.build_step_cache(
            x_emb, cos, sin, neg_rel_dist, causal_pad_inf, inv_mask_3d
        )

        bsz, seq_len, _ = h.shape
        device = h.device
        dtype = h.dtype
        batch_idx = torch.arange(bsz, device=device)
        last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)
        ans_one_hot = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        ans_one_hot[batch_idx, last_idx, 0] = 1.0

        history = self.nlm.init_history(bsz, device, dtype)
        alpha, beta = self.synchrony.init_state(bsz, device, dtype)
        gamma = self.synchrony.decay_factors(dtype)
        ctrl_state: tuple[torch.Tensor, torch.Tensor] | None = None

        use_tbptt = (
            self.training
            and torch.is_grad_enabled()
            and bptt_steps is not None
            and 0 < int(bptt_steps) < ticks
        )
        grad_start_tick = (ticks - int(bptt_steps) + 1) if use_tbptt else 1

        logits_list: list[torch.Tensor] = []
        cert_list: list[torch.Tensor] = []
        h_norms: list[torch.Tensor] = []
        sync_deltas: list[torch.Tensor] = []
        nlm_trace: list[torch.Tensor] = []
        sync_mat_trace: list[torch.Tensor] = []
        prev_s_mat: torch.Tensor | None = None

        # Adaptive halting state per sample
        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        halt_ticks = torch.full((bsz,), ticks, dtype=torch.long, device=device)
        stable_streak = torch.zeros(bsz, dtype=torch.long, device=device)
        prev_pred: torch.Tensor | None = None
        selected_logits = torch.zeros(
            (bsz, self.config.l_out, self.config.vocab_size), device=device, dtype=dtype
        )
        selected_h_out = torch.zeros((bsz, self.config.d_model), device=device, dtype=dtype)
        best_cert = torch.full((bsz,), -1.0, device=device, dtype=dtype)
        best_tick = torch.ones(bsz, dtype=torch.long, device=device)
        best_logits = torch.zeros_like(selected_logits)
        best_h_out = torch.zeros_like(selected_h_out)

        executed_ticks = 0
        for tick in range(1, ticks + 1):
            executed_ticks = tick
            if use_tbptt and tick < grad_start_tick:
                with torch.no_grad():
                    out = self.step(
                        h,
                        x_emb.detach(),
                        z_task.detach(),
                        history,
                        alpha,
                        beta,
                        ctrl_state,
                        tick,
                        delta_w=delta_w,
                        attention_mask=mask,
                        position_ids=pos_ids,
                        _step_cache=step_cache,
                        _gamma=gamma.detach(),
                        _batch_idx=batch_idx,
                        _last_idx=last_idx,
                        _ans_one_hot=ans_one_hot,
                        _inv_mask_3d=inv_mask_3d,
                    )
            else:
                if use_tbptt and tick == grad_start_tick:
                    h = h.detach()
                    history = history.detach()
                    alpha = alpha.detach()
                    beta = beta.detach()
                    if ctrl_state is not None:
                        ctrl_state = (ctrl_state[0].detach(), ctrl_state[1].detach())
                out = self.step(
                    h,
                    x_emb,
                    z_task,
                    history,
                    alpha,
                    beta,
                    ctrl_state,
                    tick,
                    delta_w=delta_w,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    _step_cache=step_cache,
                    _gamma=gamma,
                    _batch_idx=batch_idx,
                    _last_idx=last_idx,
                    _ans_one_hot=ans_one_hot,
                    _inv_mask_3d=inv_mask_3d,
                )

            h = out["h"]
            history = out["history"]
            alpha = out["alpha"]
            beta = out["beta"]
            ctrl_state = (out["ctrl_global"], out["ctrl_ans"])
            logits_t = out["logits"]
            cert_t = out["certainty"]
            s_mat = out["s_mat"]
            h_out = out["h_out"]

            logits_list.append(logits_t)
            cert_list.append(cert_t)

            if return_aux or collect_brainwave:
                h_norms.append(out["a_t"].detach().norm(dim=-1))
                s_det = s_mat.detach()
                if prev_s_mat is None:
                    s_delta = torch.ones(bsz, device=device, dtype=dtype)
                else:
                    num = (s_det - prev_s_mat).flatten(1).norm(dim=-1)
                    den = s_det.flatten(1).norm(dim=-1).clamp(min=1e-6)
                    s_delta = num / den
                prev_s_mat = s_det
                sync_deltas.append(s_delta)
                if collect_brainwave:
                    nlm_trace.append(out["z_t"].detach())
                    sync_mat_trace.append(s_det)

            if adaptive_halt:
                with torch.no_grad():
                    cur_pred = logits_t.argmax(dim=-1)  # (B, L_OUT)
                    # Track best-certainty fallback for items that never cross tau
                    improved = (~halted) & (cert_t > best_cert)
                    if bool(improved.any()):
                        best_cert = torch.where(improved, cert_t, best_cert)
                        best_tick = torch.where(
                            improved, torch.full_like(best_tick, tick), best_tick
                        )
                        best_logits = torch.where(
                            improved.view(bsz, 1, 1), logits_t, best_logits
                        )
                        best_h_out = torch.where(improved.view(bsz, 1), h_out, best_h_out)

                    if prev_pred is None:
                        same_pred = torch.ones(bsz, dtype=torch.bool, device=device)
                    else:
                        same_pred = (cur_pred == prev_pred).all(dim=-1)
                    prev_pred = cur_pred

                    meets_tau = cert_t >= tau
                    if patience == 1:
                        ready = (tick >= min_t) & meets_tau
                    else:
                        # Increment streak when confident and consistent with previous tick
                        next_streak = torch.where(
                            meets_tau & same_pred,
                            stable_streak + 1,
                            torch.where(meets_tau, torch.ones_like(stable_streak), torch.zeros_like(stable_streak)),
                        )
                        stable_streak = torch.where(halted, stable_streak, next_streak)
                        ready = (tick >= min_t) & (stable_streak >= patience)

                    newly_halted = (~halted) & ready
                    if bool(newly_halted.any()):
                        halt_ticks = torch.where(
                            newly_halted, torch.full_like(halt_ticks, tick), halt_ticks
                        )
                        selected_logits = torch.where(
                            newly_halted.view(bsz, 1, 1), logits_t, selected_logits
                        )
                        selected_h_out = torch.where(
                            newly_halted.view(bsz, 1), h_out, selected_h_out
                        )
                        halted = halted | newly_halted

                    if bool(halted.all()) and not force_full_ticks:
                        break

        logits_all = torch.stack(logits_list, dim=1)  # (B, T_exec, L_OUT, V)
        certainties = torch.stack(cert_list, dim=1)  # (B, T_exec)

        if adaptive_halt:
            unhalted = ~halted
            if bool(unhalted.any()):
                if fallback_best_certainty:
                    final_unhalted_logits = best_logits
                    final_unhalted_h = best_h_out
                else:
                    final_unhalted_logits = logits_list[-1]
                    final_unhalted_h = h_out
                selected_logits = torch.where(
                    unhalted.view(bsz, 1, 1), final_unhalted_logits, selected_logits
                )
                selected_h_out = torch.where(
                    unhalted.view(bsz, 1), final_unhalted_h, selected_h_out
                )
                halt_ticks = torch.where(
                    unhalted, torch.full_like(halt_ticks, executed_ticks), halt_ticks
                )
            final_logits = selected_logits
            final_h = selected_h_out
        else:
            # Non-adaptive mode: select highest-certainty tick at eval, last tick at train
            if self.training:
                final_logits = logits_list[-1]
                final_h = h_out
                halt_ticks = torch.full((bsz,), executed_ticks, dtype=torch.long, device=device)
            else:
                best_idx = certainties.argmax(dim=1)
                final_logits = logits_all[batch_idx, best_idx]
                final_h = h_out
                halt_ticks = best_idx + 1

        if not return_aux:
            return final_logits

        aux: dict[str, Any] = {
            "n_ticks_executed": executed_ticks,
            "max_ticks": ticks,
            "logits_all": logits_all,
            "certainties": certainties,
            "halt_ticks": halt_ticks,
            "halted_by_threshold": halted if adaptive_halt else torch.zeros(bsz, dtype=torch.bool, device=device),
            "best_certainty_ticks": best_tick if adaptive_halt else (certainties.argmax(dim=1) + 1),
            "h_norms": torch.stack(h_norms, dim=1),  # (B, T_exec)
            "sync_deltas": torch.stack(sync_deltas, dim=1),  # (B, T_exec)
            "position_ids": pos_ids,
        }
        if collect_brainwave:
            aux["nlm_trace"] = torch.stack(nlm_trace, dim=1)  # (B, T_exec, D)
            aux["sync_matrices"] = torch.stack(sync_mat_trace, dim=1)  # (B, T_exec, G, G)
            aux["decay_rates"] = self.synchrony.decay_rates().detach()  # (G, G)
        if return_hidden_seq:
            aux["h_seq_final"] = h
        return ForwardOutput(
            logits=final_logits,
            h_final=final_h,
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
        nlm = _cnt(self.nlm)
        synchrony = _cnt(self.synchrony)
        sync_ctrl = _cnt(self.sync_ctrl)
        sync_readout = _cnt(self.sync_readout)
        total = prelude_emb + prelude_enc + core + coda + nlm + synchrony + sync_ctrl + sync_readout
        return {
            "total": total,
            "prelude_emb": prelude_emb,
            "prelude_enc": prelude_enc,
            "core": core,
            "coda": coda,
            "nlm": nlm,
            "synchrony": synchrony,
            "sync_ctrl": sync_ctrl,
            "sync_readout": sync_readout,
        }

    @classmethod
    def from_checkpoint(
        cls,
        payload: dict[str, Any],
        *,
        map_location: str = "cpu",
    ) -> "SyncCTMModel":
        gearlang_schema = payload.get("gearlang_schema") or payload.get("schema_version")
        if gearlang_schema != SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint schema mismatch: expected {SCHEMA_VERSION!r}, got {gearlang_schema!r}"
            )
        model_type = payload.get("model_type")
        if model_type != "sync_ctm":
            raise ValueError(
                f"Checkpoint model_type mismatch: expected 'sync_ctm', got {model_type!r}"
            )
        cfg_dict = payload.get("model_config") or payload.get("config")
        if not isinstance(cfg_dict, dict):
            raise ValueError("Checkpoint is missing 'model_config' dict")
        cfg = SyncCTMConfig.from_dict(cfg_dict)
        model = cls(cfg)
        state = payload.get("state_dict") or payload.get("model_state_dict")
        if state is None:
            raise ValueError("Checkpoint is missing 'state_dict'")
        model.load_state_dict(state, strict=True)
        model.to(map_location)
        model.eval()
        return model
