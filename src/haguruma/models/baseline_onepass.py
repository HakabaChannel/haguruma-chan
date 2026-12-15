"""M0 1-Pass (Non-Recurrent) Tiny Baseline Model for Haguruma-chan.

Implements the Stage 1 DESIGN_SPEC v0.1 M0-M4 tensor contract without any
recurrence or iterative ticks, establishing the fixed-depth "spatial limit"
collapse curve (INV-1 / INV-2):
    Prelude (Embedding + LN + PAD re-zero + masked mean pool -> z_task)
      -> 4-layer Bidirectional RoPE Transformer Encoder (SwiGLU, Pre-LN)
      -> Contextual [ANS] + z_task Residual Readout (-> h_final)
      -> Coda (LN + linear 4-slot readout -> (B, L_OUT, VOCAB_SIZE))

Total parameters: 477,952 (~0.478M, strictly <= 0.5M).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.env.gearlang import (
    ANS_ID,
    L_OUT,
    MAX_SEQ_LEN,
    PAD_ID,
    QUERY_ID,
    RULE_ID,
    SCHEMA_VERSION,
    SEP_ID,
    VOCAB_SIZE,
)

# Clause boundary tokens where inter-clause gaps can be inserted without
# breaking positional indexing inside [STATE] P0..P7, POS x y dir R0 r, or WALL x y.
CLAUSE_BOUNDARY_IDS: tuple[int, ...] = (RULE_ID, SEP_ID, QUERY_ID, ANS_ID)


@dataclass(frozen=True)
class BaselineOnePassConfig:
    """Immutable architecture configuration shared across training, eval, and checkpoints."""

    model_type: str = "baseline_onepass"
    schema_version: str = SCHEMA_VERSION
    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    l_out: int = L_OUT
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 112
    max_seq_len: int = MAX_SEQ_LEN
    rope_max_pos: int = 256
    rope_base: float = 1000.0
    dropout: float = 0.0
    pos_jitter_prob: float = 0.25
    pos_jitter_max_pos: int = MAX_SEQ_LEN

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaselineOnePassConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class ForwardOutput:
    """Unified forward output contract shared across M0 (T=1) and M1 (T>1)."""

    logits: torch.Tensor
    h_final: torch.Tensor
    z_task: torch.Tensor
    aux: dict[str, Any]


def _find_clause_boundaries(token_row: list[int], valid_len: int) -> list[int]:
    """Return strictly interior indices where a new GearLang clause begins.

    Guarantees that [STATE] T F ... (8 propositions), POS x y dir R0 r, and
    individual rule expressions remain contiguous (delta=1 inside every clause).
    """
    boundary_set = set(CLAUSE_BOUNDARY_IDS)
    return [i for i in range(1, valid_len) if token_row[i] in boundary_set]


def sample_clause_jitter_positions(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_pos: int = MAX_SEQ_LEN,
    prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample clause-preserving monotonically increasing position IDs for RoPE.

    Because pure RoPE depends strictly on relative distance (n - m), a uniform
    start offset cancels out algebraically. Inserting non-negative gaps ONLY at
    GearLang clause boundaries ([RULE], [SEP], [QUERY], [ANS]) exposes long
    relative distances up to `max_pos - 1` during depth 3..5 training without
    scrambling [STATE] P0..P7 or intra-clause token offsets.
    """
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    base = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
    if prob <= 0.0:
        return base.clone()

    out = base.clone()
    lengths = attention_mask.long().sum(dim=1).tolist()
    ids_cpu = input_ids.detach().cpu().tolist()
    apply_flags = (torch.rand(bsz, generator=generator) < prob).tolist()

    for b in range(bsz):
        valid_len = int(lengths[b])
        if not apply_flags[b] or valid_len <= 2 or valid_len >= max_pos:
            if valid_len < seq_len:
                out[b, valid_len:] = 0
            continue
        boundaries = _find_clause_boundaries(ids_cpu[b], valid_len)
        if not boundaries:
            if valid_len < seq_len:
                out[b, valid_len:] = 0
            continue

        budget = max_pos - valid_len
        total_gap = int(torch.randint(1, budget + 1, (1,), generator=generator).item())
        n_gaps = len(boundaries)
        weights = torch.rand(n_gaps, generator=generator)
        weights = weights / weights.sum().clamp(min=1e-8)
        gaps = torch.floor(weights * total_gap).long()
        rem = total_gap - int(gaps.sum().item())
        if rem > 0:
            order = torch.argsort(weights, descending=True)
            for idx in order[:rem].tolist():
                gaps[idx] += 1

        pos = torch.arange(seq_len, dtype=torch.long)
        for b_idx, g_val in zip(boundaries, gaps.tolist()):
            if g_val > 0:
                pos[b_idx:valid_len] += g_val
        if valid_len < seq_len:
            pos[valid_len:] = 0
        out[b] = pos.to(device)
    return out


def build_stretched_positions(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    target_max_pos: int = 108,
) -> torch.Tensor:
    """Deterministically stretch inter-clause gaps so valid tokens reach `target_max_pos`.

    Used by eval_depth.py for the Trap-B Relative-Distance Stretch Probe:
    preserves exact intra-clause offsets ([STATE] P0..P7, rules, ops) while
    pushing cross-clause RoPE distances into the depth-16 regime (~108).
    """
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    out = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).repeat(bsz, 1)
    lengths = attention_mask.long().sum(dim=1).tolist()
    ids_cpu = input_ids.detach().cpu().tolist()

    for b in range(bsz):
        valid_len = int(lengths[b])
        if valid_len <= 2 or (valid_len - 1) >= target_max_pos:
            if valid_len < seq_len:
                out[b, valid_len:] = 0
            continue
        boundaries = _find_clause_boundaries(ids_cpu[b], valid_len)
        if not boundaries:
            boundaries = list(range(6, valid_len, 6))
        if not boundaries:
            if valid_len < seq_len:
                out[b, valid_len:] = 0
            continue

        total_gap = target_max_pos - (valid_len - 1)
        n_gaps = len(boundaries)
        base_gap, rem = divmod(total_gap, n_gaps)
        pos = torch.arange(seq_len, dtype=torch.long)
        for i, b_idx in enumerate(boundaries):
            g_val = base_gap + (1 if i < rem else 0)
            if g_val > 0:
                pos[b_idx:valid_len] += g_val
        if valid_len < seq_len:
            pos[valid_len:] = 0
        out[b] = pos.to(device)
    return out


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embedding (RoPE) supporting arbitrary position_ids."""

    def __init__(self, head_dim: int, max_pos: int = 256, base: float = 1000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_pos = max_pos
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_pos, head_dim // 2)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to `x` of shape (B, H, L, D_head) using `position_ids` (B, L)."""
        pos = position_ids.clamp(min=0, max=self.max_pos - 1)
        cos = self.cos_cached[pos].unsqueeze(1).to(dtype=x.dtype)  # (B, 1, L, D_h/2)
        sin = self.sin_cached[pos].unsqueeze(1).to(dtype=x.dtype)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out_even = x1 * cos - x2 * sin
        out_odd = x1 * sin + x2 * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class GearPrelude(nn.Module):
    """M0-M4 shared Prelude contract: tokens (B, L) -> (x_emb, z_task, attention_mask)."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = PAD_ID) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            mask = input_ids.ne(self.pad_id)
        else:
            mask = attention_mask.to(dtype=torch.bool)
        x = self.norm(self.embedding(input_ids))
        # Explicitly re-zero PAD rows so LayerNorm bias never leaks into PAD positions
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=x.dtype)
        z_task = x.sum(dim=1) / denom
        return x, z_task, mask


class RoPESelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with RoPE and unified True=valid mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rope: RotaryEmbedding,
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
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, position_ids)
        k = self.rope.apply(k, position_ids)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        scores = scores.masked_fill(~attention_mask[:, None, None, :], float("-inf"))
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=x.dtype)
        attn = torch.nan_to_num(attn, nan=0.0)
        if self.dropout > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout, training=True)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.o_proj(out)
        return out.masked_fill(~attention_mask.unsqueeze(-1), 0.0)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block matching M1 Shared Recurrent Core primitive."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)
        if self.dropout > 0.0 and self.training:
            hidden = F.dropout(hidden, p=self.dropout, training=True)
        return self.w_down(hidden)


class OnePassEncoderBlock(nn.Module):
    """Single Pre-LN bidirectional Transformer encoder layer with RoPE + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope: RotaryEmbedding,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPESelfAttention(d_model, n_heads, rope, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attention_mask, position_ids)
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        return x.masked_fill(~attention_mask.unsqueeze(-1), 0.0)


class GearCoda(nn.Module):
    """M0-M4 shared Coda contract: h_final (B, D) -> logits (B, L_OUT, VOCAB_SIZE)."""

    def __init__(self, d_model: int, l_out: int = L_OUT, vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.d_model = d_model
        self.l_out = l_out
        self.vocab_size = vocab_size
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, l_out * vocab_size, bias=True)

    def forward(self, h_final: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.norm(h_final))
        return logits.view(h_final.size(0), self.l_out, self.vocab_size)


class BaselineOnePassModel(nn.Module):
    """1-pass fixed-depth tiny baseline model (T-M0-02, 477,952 params <= 0.5M)."""

    def __init__(self, config: BaselineOnePassConfig | None = None) -> None:
        super().__init__()
        self.config = config or BaselineOnePassConfig()
        cfg = self.config

        self.prelude = GearPrelude(cfg.vocab_size, cfg.d_model, pad_id=cfg.pad_id)
        self.rope = RotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_pos=cfg.rope_max_pos,
            base=cfg.rope_base,
        )
        self.trunk = nn.ModuleList(
            [
                OnePassEncoderBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    rope=self.rope,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.coda = GearCoda(cfg.d_model, l_out=cfg.l_out, vocab_size=cfg.vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for block in self.trunk:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def encode_prelude(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.prelude(input_ids, attention_mask=attention_mask)

    def decode_coda(self, h_final: torch.Tensor) -> torch.Tensor:
        return self.coda(h_final)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | ForwardOutput:
        x_emb, z_task, mask = self.encode_prelude(input_ids, attention_mask=attention_mask)

        if position_ids is None:
            if self.training and self.config.pos_jitter_prob > 0.0:
                pos_ids = sample_clause_jitter_positions(
                    input_ids,
                    mask,
                    max_pos=self.config.pos_jitter_max_pos,
                    prob=self.config.pos_jitter_prob,
                )
            else:
                bsz, seq_len = input_ids.shape
                pos_ids = (
                    torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(bsz, seq_len)
                )
        else:
            pos_ids = position_ids.to(device=input_ids.device, dtype=torch.long)

        h_enc = x_emb
        for block in self.trunk:
            h_enc = block(h_enc, mask, pos_ids)

        # Read out the contextualized terminal [ANS] position + global z_task residual
        bsz = input_ids.size(0)
        last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)
        h_ans = h_enc[torch.arange(bsz, device=h_enc.device), last_idx]
        h_final = h_ans + z_task
        logits = self.decode_coda(h_final)

        if not return_aux:
            return logits
        return ForwardOutput(
            logits=logits,
            h_final=h_final,
            z_task=z_task,
            aux={
                "n_ticks": 1,
                "h_trajectory": h_final.unsqueeze(1),  # (B, 1, D) matches M1 (B, T, D)
                "position_ids": pos_ids,
            },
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

        prelude = _cnt(self.prelude)
        trunk = _cnt(self.trunk)
        coda = _cnt(self.coda)
        return {
            "total": prelude + trunk + coda,
            "prelude": prelude,
            "trunk": trunk,
            "coda": coda,
        }

    @classmethod
    def from_checkpoint(
        cls,
        payload: dict[str, Any],
        *,
        map_location: str = "cpu",
    ) -> "BaselineOnePassModel":
        gearlang_schema = payload.get("gearlang_schema") or payload.get("schema_version")
        if gearlang_schema != SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint schema mismatch: expected {SCHEMA_VERSION!r}, got {gearlang_schema!r}"
            )
        model_type = payload.get("model_type")
        if model_type != "baseline_onepass":
            raise ValueError(
                f"Checkpoint model_type mismatch: expected 'baseline_onepass', got {model_type!r}"
            )
        cfg_dict = payload.get("model_config") or payload.get("config")
        if not isinstance(cfg_dict, dict):
            raise ValueError("Checkpoint is missing 'model_config' dict")
        cfg = BaselineOnePassConfig.from_dict(cfg_dict)
        model = cls(cfg)
        state = payload.get("state_dict") or payload.get("model_state_dict")
        if state is None:
            raise ValueError("Checkpoint is missing 'state_dict'")
        model.load_state_dict(state, strict=True)
        model.to(map_location)
        model.eval()
        return model
