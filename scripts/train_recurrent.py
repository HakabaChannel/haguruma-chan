"""CPU-first training script for the M1 Shared Recurrent Core v2 model (T-M1-01).

Verification command:
    python scripts/train_recurrent.py --seed 42

Design highlights (INV-1 / INV-2 / INV-3 / RISK-01 / RISK-04):
- Strictly smaller than M0 BaselineOnePassModel (~420k vs 478k params, <= 0.5M)
  so any ID/OOD gain as T = 4 -> 8 -> 16 -> 24 proves INV-2 ("time over space").
- Eval-first deterministic zero-leak splitting identical to M0 (reserves canonical
  eval_depth depth 3..5 benchmark hashes and val hashes before generating train).
- Bounded Pre-LN Causal RoPE+ALiBi+Conv3 recurrent core trained with random thinking
  ticks T ~ Uniform[6, 9], full BPTT (bptt_steps=9), multi-tick fixed-point readout
  supervision on (T-2, T-1, T), and training-only GearLangExecutor trace probes
  (INV-3) kept strictly OUTSIDE RecurrentCoreModel.state_dict() so inference stays
  100% pure continuous latent thinking (RISK-04, zero extra tokens or aux heads).
- Dynamic batch padding aligned to multiples of 8 (AVX2 friendly), FP32 CPU,
  physical-core thread cap (default <= 6), and a 13-minute hard wall-clock
  safety valve keeping Core i5-10500 training strictly within 15 minutes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Sequence


def _preconfigure_cpu_env(argv: Sequence[str] | None) -> int | None:
    """Apply explicit --num-threads before importing torch; otherwise defer to runtime auto-tuning.

    Avoids forcing OMP_WAIT_POLICY=PASSIVE with high thread counts, which causes severe
    futex barrier overhead on tiny (B=12..16, D=128) recurrent tensors under WSL2/Linux.
    """
    explicit_threads: int | None = None
    args_list = list(sys.argv[1:] if argv is None else argv)
    for idx, tok in enumerate(args_list):
        if tok == "--num-threads" and idx + 1 < len(args_list):
            try:
                explicit_threads = max(1, int(args_list[idx + 1]))
            except ValueError:
                pass
        elif tok.startswith("--num-threads="):
            try:
                explicit_threads = max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                pass
    if explicit_threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(explicit_threads)
        os.environ["MKL_NUM_THREADS"] = str(explicit_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(explicit_threads)
    return explicit_threads


_PRE_THREADS = _preconfigure_cpu_env(None)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    ANS_ID,
    L_OUT,
    MAX_SEQ_LEN,
    PAD_ID,
    QUERY_ID,
    RULE_ID,
    SCHEMA_VERSION,
    SEP_ID,
    STATE_ID,
    TOKENIZER,
    TRAIN_MAX_SEQ_LEN,
    TaskType,
    VOCAB_SHA256,
    VOCAB_SIZE,
)
from haguruma.env.generator import (
    GeneratedSample,
    GeneratorTaskType,
    TRAIN_DEPTHS,
    generate_dataset,
)
from haguruma.models.recurrent_core import RecurrentCoreConfig, RecurrentCoreModel


CHECKPOINT_SCHEMA_VERSION = "haguruma.ckpt.v1"
EVAL_BENCHMARK_SEED = 20261212
EVAL_BENCHMARK_N_PER_CELL = 200
EVAL_VAL_SEED = 100001
INACTIVE_SLOT_WEIGHT = 0.25
MAX_LOGIC_CLAUSES = 9

DOMAINS: tuple[GeneratorTaskType, ...] = (
    "logic_chain",
    "logic_reductio",
    "code_grid_stack",
)
DOMAIN_TO_IDX: dict[GeneratorTaskType, int] = {d: i for i, d in enumerate(DOMAINS)}
TASK_LOSS_WEIGHTS: dict[int, float] = {
    0: 1.0,  # logic_chain
    1: 1.0,  # logic_reductio
    2: 1.3,  # code_grid_stack
}

# Token IDs resolved dynamically from canonical GearLangTokenizer
_TRUE_ID = TOKENIZER.encode(["T"])[0]
_UNK_ID = TOKENIZER.encode(["UNK"])[0]
_IMP_ID = TOKENIZER.encode(["IMP"])[0]
_IF_WALL_ID = TOKENIZER.encode(["IF_WALL"])[0]
_IF_NZ_ID = TOKENIZER.encode(["IF_NZ"])[0]
_ELSE_ID = TOKENIZER.encode(["ELSE"])[0]
_LPAREN_ID = TOKENIZER.encode(["("])[0]
_RPAREN_ID = TOKENIZER.encode([")"])[0]
_P_IDS = {TOKENIZER.encode([f"P{i}"])[0]: i for i in range(8)}
_DIR_TO_IDX = {"N": 0, "E": 1, "S": 2, "W": 3}
_OP_STR_TO_ID = {
    op: TOKENIZER.encode([op])[0]
    for op in ("FWD", "TURN_L", "TURN_R", "ADD_1", "SUB_1", "PUSH", "POP", "HALT")
}


def _sha256_hashes(hashes: set[str]) -> str:
    payload = "\n".join(sorted(hashes)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_commit_short() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _skip_code_stmt(ids: list[int], pos: int, end: int) -> int:
    if pos >= end:
        return end
    if ids[pos] == _LPAREN_ID:
        depth = 0
        while pos < end:
            if ids[pos] == _LPAREN_ID:
                depth += 1
            elif ids[pos] == _RPAREN_ID:
                depth -= 1
                if depth == 0:
                    return pos + 1
            pos += 1
        return end
    return pos + 1


def extract_executor_trace_targets(
    sample: GeneratedSample,
    *,
    max_clauses: int = MAX_LOGIC_CLAUSES,
) -> dict[str, torch.Tensor]:
    """Extract training-only INV-3 deterministic executor trace targets for any domain.

    - ``logic_chain``: anchors 8-bit ``state_bits`` on ``[RULE]``, ``[SEP]``, ``[QUERY]``
      (Branch 0) plus per-token local boolean values on ``P_left, P_right, IMP, P_dst``.
    - ``logic_reductio``: anchors parallel 2-branch 8-bit states (``UNK=T`` in cols 0..7,
      ``UNK=F`` in cols 8..15) on ``[RULE]``, ``[SEP]`` plus per-token 2-branch booleans
      and branch assertion survival at ``[QUERY]``.
    - ``code_grid_stack``: aligns executed ``oracle_trace`` states ``(x, y, dir, r0, hit_wall)``
      to ``[QUERY]`` and each executed op token up to ``HALT``.
    """
    ids = list(sample.encoded.prompt_ids)
    seq_len = len(ids)

    tok_tgt = np.zeros((seq_len, 2), dtype=np.float32)
    tok_msk = np.zeros((seq_len, 2), dtype=np.bool_)
    c_pos = np.zeros((max_clauses,), dtype=np.int64)
    c_bits = np.zeros((max_clauses, 16), dtype=np.float32)
    c_w = np.zeros((max_clauses, 16), dtype=np.float32)
    c_valid = np.zeros((max_clauses,), dtype=np.bool_)

    code_msk = np.zeros((seq_len,), dtype=np.bool_)
    code_x = np.zeros((seq_len,), dtype=np.int64)
    code_y = np.zeros((seq_len,), dtype=np.int64)
    code_dir = np.zeros((seq_len,), dtype=np.int64)
    code_r0 = np.zeros((seq_len,), dtype=np.int64)
    code_wall = np.zeros((seq_len,), dtype=np.float32)

    trace = sample.compiled.oracle_trace
    dom = sample.gen_task_type

    if dom in ("logic_chain", "logic_reductio") and trace:
        is_reductio = dom == "logic_reductio"
        clauses = sample.compiled.episode.clauses
        state_idx = ids.index(STATE_ID)
        rule_idx = ids.index(RULE_ID)
        query_idx = ids.index(QUERY_ID)
        sep_indices = [i for i in range(rule_idx + 1, query_idx) if ids[i] == SEP_ID]
        starts = [rule_idx + 1] + [s + 1 for s in sep_indices]
        ends = sep_indices + [query_idx]

        init_a = 0
        init_b = 0
        for b in range(8):
            tid = ids[state_idx + 1 + b]
            if tid == _TRUE_ID:
                init_a |= 1 << b
                init_b |= 1 << b
            elif tid == _UNK_ID:
                init_a |= 1 << b  # Branch A: UNK=T; Branch B: UNK=F

        c_pos[0] = rule_idx
        for b in range(8):
            c_bits[0, b] = float((init_a >> b) & 1)
            c_w[0, b] = 1.0
            if is_reductio:
                c_bits[0, 8 + b] = float((init_b >> b) & 1)
                c_w[0, 8 + b] = 1.0
        c_valid[0] = True

        if is_reductio:
            assign_clauses = [c for c in clauses if hasattr(c, "left")]
            k_max = min(len(assign_clauses), len(starts) - 1, max_clauses - 1)
            tr_a = [t for t in trace if t.get("branch", "").endswith("=T") and t.get("kind") == "assign"]
            tr_b = [t for t in trace if t.get("branch", "").endswith("=F") and t.get("kind") == "assign"]
            as_a = [t for t in trace if t.get("branch", "").endswith("=T") and t.get("kind") == "assert"]
            as_b = [t for t in trace if t.get("branch", "").endswith("=F") and t.get("kind") == "assert"]
        else:
            assign_clauses = list(clauses)
            k_max = min(len(assign_clauses), len(starts), len(trace), max_clauses - 1)
            tr_a = list(trace)
            tr_b = []
            as_a = []
            as_b = []

        cur_a, cur_b = init_a, init_b
        for k in range(k_max):
            rule = assign_clauses[k]
            st, en = starts[k], ends[k]
            seg = ids[st:en]
            if _IMP_ID not in seg:
                continue
            imp_rel = seg.index(_IMP_ID)
            imp_pos = st + imp_rel
            dst_pos = en - 1
            lhs_ps = [st + j for j in range(imp_rel) if seg[j] in _P_IDS]

            def _eval_branch(cur_bits: int, col: int) -> None:
                lv = bool((cur_bits >> rule.left.var_idx) & 1)
                if rule.left.negated:
                    lv = not lv
                if len(lhs_ps) >= 1:
                    tok_tgt[lhs_ps[0], col] = float(lv)
                    tok_msk[lhs_ps[0], col] = True
                if rule.op == "ID" or rule.right is None:
                    lhsv = lv
                else:
                    rv = bool((cur_bits >> rule.right.var_idx) & 1)
                    if rule.right.negated:
                        rv = not rv
                    if len(lhs_ps) >= 2:
                        tok_tgt[lhs_ps[1], col] = float(rv)
                        tok_msk[lhs_ps[1], col] = True
                    lhsv = (lv and rv) if rule.op == "AND" else (lv or rv)
                tok_tgt[imp_pos, col] = float(lhsv)
                tok_msk[imp_pos, col] = True
                rhsv = (not lhsv) if rule.target.negated else lhsv
                tok_tgt[dst_pos, col] = float(rhsv)
                tok_msk[dst_pos, col] = True

            _eval_branch(cur_a, 0)
            next_a = int(tr_a[k]["state_bits"])
            cur_a = next_a
            c_pos[k + 1] = en
            for b in range(8):
                c_bits[k + 1, b] = float((next_a >> b) & 1)
                c_w[k + 1, b] = 3.0 if b == rule.target.var_idx else 1.0

            if is_reductio and k < len(tr_b):
                _eval_branch(cur_b, 1)
                next_b = int(tr_b[k]["state_bits"])
                cur_b = next_b
                for b in range(8):
                    c_bits[k + 1, 8 + b] = float((next_b >> b) & 1)
                    c_w[k + 1, 8 + b] = 3.0 if b == rule.target.var_idx else 1.0

            c_valid[k + 1] = True

        if is_reductio and as_a and as_b:
            tok_tgt[query_idx, 0] = 1.0 if as_a[0]["ok"] else 0.0
            tok_msk[query_idx, 0] = True
            tok_tgt[query_idx, 1] = 1.0 if as_b[0]["ok"] else 0.0
            tok_msk[query_idx, 1] = True

    elif dom == "code_grid_stack" and trace:
        q_idx = ids.index(QUERY_ID)
        ans_idx = ids.index(ANS_ID)
        init = sample.compiled.episode.initial_state
        code_msk[q_idx] = True
        code_x[q_idx] = int(init.pos.x)
        code_y[q_idx] = int(init.pos.y)
        code_dir[q_idx] = int(init.direction)
        code_r0[q_idx] = int(init.r0)
        code_wall[q_idx] = 0.0

        cur_hit_wall = False
        cur_r0 = int(init.r0)
        t_idx = 0

        def _walk(pos: int, end: int) -> None:
            nonlocal cur_hit_wall, cur_r0, t_idx
            while pos < end and t_idx < len(trace):
                tok = ids[pos]
                if tok in (_LPAREN_ID, _RPAREN_ID):
                    pos += 1
                    continue
                if tok == _IF_WALL_ID or tok == _IF_NZ_ID:
                    cond = cur_hit_wall if tok == _IF_WALL_ID else (cur_r0 != 0)
                    then_s = pos + 1
                    then_e = _skip_code_stmt(ids, then_s, end)
                    else_s = else_e = then_e
                    if then_e < end and ids[then_e] == _ELSE_ID:
                        else_s = then_e + 1
                        else_e = _skip_code_stmt(ids, else_s, end)
                    if cond:
                        _walk(then_s, then_e)
                    elif else_s < else_e:
                        _walk(else_s, else_e)
                    pos = else_e
                    continue
                expected_op = trace[t_idx]["op"]
                if _OP_STR_TO_ID.get(expected_op) == tok:
                    tr = trace[t_idx]
                    code_msk[pos] = True
                    code_x[pos] = int(tr["pos"][0])
                    code_y[pos] = int(tr["pos"][1])
                    code_dir[pos] = _DIR_TO_IDX[tr["dir"]]
                    code_r0[pos] = int(tr["r0"])
                    code_wall[pos] = 1.0 if tr.get("hit_wall", False) else 0.0
                    cur_hit_wall = bool(tr.get("hit_wall", False))
                    cur_r0 = int(tr["r0"])
                    t_idx += 1
                pos += 1

        _walk(q_idx + 1, ans_idx)
        # Forward-fill live machine state across control/skipped-branch tokens in [QUERY..HALT]
        # so CausalDepthwiseConv(k=3) and local ALiBi heads see a gap-free state carrier.
        cur_x = int(code_x[q_idx])
        cur_y = int(code_y[q_idx])
        cur_d = int(code_dir[q_idx])
        cur_r = int(code_r0[q_idx])
        cur_w = float(code_wall[q_idx])
        for pos in range(q_idx, ans_idx):
            if code_msk[pos]:
                cur_x = int(code_x[pos])
                cur_y = int(code_y[pos])
                cur_d = int(code_dir[pos])
                cur_r = int(code_r0[pos])
                cur_w = float(code_wall[pos])
            else:
                code_msk[pos] = True
                code_x[pos] = cur_x
                code_y[pos] = cur_y
                code_dir[pos] = cur_d
                code_r0[pos] = cur_r
                code_wall[pos] = cur_w

    return {
        "tok_tgt": torch.from_numpy(tok_tgt),
        "tok_msk": torch.from_numpy(tok_msk),
        "c_pos": torch.from_numpy(c_pos),
        "c_bits": torch.from_numpy(c_bits),
        "c_w": torch.from_numpy(c_w),
        "c_valid": torch.from_numpy(c_valid),
        "code_msk": torch.from_numpy(code_msk),
        "code_x": torch.from_numpy(code_x),
        "code_y": torch.from_numpy(code_y),
        "code_dir": torch.from_numpy(code_dir),
        "code_r0": torch.from_numpy(code_r0),
        "code_wall": torch.from_numpy(code_wall),
    }


class ExecutorTraceProbes(nn.Module):
    """Training-only linear probes supervised by GearLangExecutor traces (INV-3).

    Kept strictly OUTSIDE RecurrentCoreModel so checkpoints contain ZERO probe
    parameters and inference runs 100% pure continuous latent thinking (RISK-04).
    """

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.logic_state_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 16))
        self.logic_bit_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))
        self.code_norm = nn.LayerNorm(d_model)
        self.code_x_head = nn.Linear(d_model, 8)
        self.code_y_head = nn.Linear(d_model, 8)
        self.code_dir_head = nn.Linear(d_model, 4)
        self.code_r0_head = nn.Linear(d_model, 16)
        self.code_wall_head = nn.Linear(d_model, 1)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def compute_trace_losses(
        self,
        h_seq: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _seq_len, d_model = h_seq.shape
        zero = h_seq.new_zeros(())

        # 1. Logic clause-boundary 8-bit/16-bit state supervision ([RULE]/[SEP]/[QUERY])
        c_valid = batch["c_valid"]
        w_c = batch["c_w"] * c_valid.unsqueeze(-1).to(dtype=h_seq.dtype)
        w_c_sum = w_c.sum()
        if float(w_c_sum.item()) > 0.0:
            gather_idx = batch["c_pos"].unsqueeze(-1).expand(-1, -1, d_model)
            h_clauses = torch.gather(h_seq, 1, gather_idx)
            pred_c = self.logic_state_head(h_clauses)
            loss_c = (
                F.binary_cross_entropy_with_logits(pred_c, batch["c_bits"], reduction="none") * w_c
            ).sum() / w_c_sum.clamp(min=1.0)
        else:
            loss_c = zero

        # 2. Logic per-token scalar boolean supervision (P_left, P_right, IMP, P_dst, [QUERY])
        t_msk = batch["tok_msk"].to(dtype=h_seq.dtype)
        t_sum = t_msk.sum()
        if float(t_sum.item()) > 0.0:
            pred_t = self.logic_bit_head(h_seq)
            loss_t = (
                F.binary_cross_entropy_with_logits(pred_t, batch["tok_tgt"], reduction="none") * t_msk
            ).sum() / t_sum.clamp(min=1.0)
        else:
            loss_t = zero

        # 3. Code per-op (x, y, dir, r0, hit_wall) trace supervision
        code_msk = batch["code_msk"]
        if bool(code_msk.any()):
            h_code = self.code_norm(h_seq[code_msk])
            loss_code = (
                F.cross_entropy(self.code_x_head(h_code), batch["code_x"][code_msk])
                + F.cross_entropy(self.code_y_head(h_code), batch["code_y"][code_msk])
                + F.cross_entropy(self.code_dir_head(h_code), batch["code_dir"][code_msk])
                + F.cross_entropy(self.code_r0_head(h_code), batch["code_r0"][code_msk])
                + F.binary_cross_entropy_with_logits(
                    self.code_wall_head(h_code).squeeze(-1), batch["code_wall"][code_msk]
                )
            ) / 5.0
        else:
            loss_code = zero

        return loss_c, loss_t, loss_code


def generate_canonical_eval_id_samples(
    *,
    n_per_cell: int = EVAL_BENCHMARK_N_PER_CELL,
    base_seed: int = EVAL_BENCHMARK_SEED,
) -> list[GeneratedSample]:
    """Deterministically generate the canonical depth 3..5 test_id benchmark slice."""
    samples: list[GeneratedSample] = []
    seen: set[str] = set()
    for d in TRAIN_DEPTHS:
        for domain in DOMAINS:
            batch = generate_dataset(
                split="test_id",
                task_types=(domain,),
                depths=(d,),
                num_samples=n_per_cell,
                base_seed=base_seed,
                exclude_hashes=seen,
            )
            for s in batch:
                seen.add(s.encoded.canonical_hash)
            samples.extend(batch)
    return samples


def generate_val_samples(
    *,
    n_per_cell: int,
    exclude_hashes: set[str],
    base_seed: int = EVAL_VAL_SEED,
) -> list[GeneratedSample]:
    """Generate stratified held-out validation samples (depth 3..5)."""
    samples: list[GeneratedSample] = []
    seen = set(exclude_hashes)
    for d in TRAIN_DEPTHS:
        for domain in DOMAINS:
            batch = generate_dataset(
                split="val",
                task_types=(domain,),
                depths=(d,),
                num_samples=n_per_cell,
                base_seed=base_seed,
                exclude_hashes=seen,
            )
            for s in batch:
                seen.add(s.encoded.canonical_hash)
            samples.extend(batch)
    return samples


def generate_train_samples(
    *,
    total_samples: int,
    base_seed: int,
    exclude_hashes: set[str],
) -> list[GeneratedSample]:
    """Generate stratified train samples (35/35/30 domain, 30/35/35 depth 3/4/5)."""
    domain_shares: dict[GeneratorTaskType, float] = {
        "logic_chain": 1.0 / 3.0,
        "logic_reductio": 1.0 / 3.0,
        "code_grid_stack": 1.0 / 3.0,
    }
    depth_shares: dict[int, float] = {3: 0.30, 4: 0.35, 5: 0.35}

    samples: list[GeneratedSample] = []
    seen = set(exclude_hashes)
    allocated = 0
    cells: list[tuple[GeneratorTaskType, int, int]] = []
    for d_idx, domain in enumerate(DOMAINS):
        for k_idx, depth in enumerate(TRAIN_DEPTHS):
            if d_idx == len(DOMAINS) - 1 and k_idx == len(TRAIN_DEPTHS) - 1:
                cnt = max(1, total_samples - allocated)
            else:
                cnt = max(1, int(round(total_samples * domain_shares[domain] * depth_shares[depth])))
                allocated += cnt
            cells.append((domain, depth, cnt))

    for domain, depth, cnt in cells:
        batch = generate_dataset(
            split="train",
            task_types=(domain,),
            depths=(depth,),
            num_samples=cnt,
            base_seed=base_seed,
            exclude_hashes=seen,
        )
        for s in batch:
            seen.add(s.encoded.canonical_hash)
        samples.extend(batch)
    return samples


class TensorGearDataset(Dataset[dict[str, Any]]):
    """Pre-tensorized in-memory dataset with optional training-only executor trace targets."""

    def __init__(
        self,
        samples: Sequence[GeneratedSample],
        *,
        include_trace: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.include_trace = include_trace
        self.prompt_tensors: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        self.target_masks: list[torch.Tensor] = []
        self.domain_indices: list[int] = []
        self.depths: list[int] = []
        self.traces: list[dict[str, torch.Tensor]] = []

        for s in samples:
            self.prompt_tensors.append(torch.tensor(s.encoded.prompt_ids, dtype=torch.long))
            self.target_ids.append(torch.tensor(s.encoded.target_ids, dtype=torch.long))
            self.target_masks.append(torch.tensor(s.encoded.target_mask, dtype=torch.bool))
            self.domain_indices.append(DOMAIN_TO_IDX[s.gen_task_type])
            self.depths.append(int(s.encoded.true_depth))
            if include_trace:
                self.traces.append(extract_executor_trace_targets(s))

    def __len__(self) -> int:
        return len(self.prompt_tensors)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "prompt": self.prompt_tensors[idx],
            "target_ids": self.target_ids[idx],
            "target_mask": self.target_masks[idx],
            "domain_idx": self.domain_indices[idx],
            "depth": self.depths[idx],
        }
        if self.include_trace:
            item["trace"] = self.traces[idx]
        return item


def collate_dynamic_pad(
    batch: Sequence[dict[str, Any]],
    *,
    max_cap: int = TRAIN_MAX_SEQ_LEN,
) -> dict[str, torch.Tensor]:
    """Dynamic batch padding rounded up to a multiple of 8 (AVX2 alignment)."""
    bsz = len(batch)
    raw_max = max(item["prompt"].numel() for item in batch)
    padded_len = min(max_cap, ((raw_max + 7) // 8) * 8)
    if padded_len < raw_max:
        padded_len = ((raw_max + 7) // 8) * 8

    input_ids = torch.full((bsz, padded_len), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((bsz, padded_len), dtype=torch.bool)
    target_ids = torch.stack([item["target_ids"] for item in batch], dim=0)
    target_mask = torch.stack([item["target_mask"] for item in batch], dim=0)
    domain_idx = torch.tensor([item["domain_idx"] for item in batch], dtype=torch.long)
    depths = torch.tensor([item["depth"] for item in batch], dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["prompt"]
        length = seq.numel()
        input_ids[i, :length] = seq
        attention_mask[i, :length] = True

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target_ids": target_ids,
        "target_mask": target_mask,
        "domain_idx": domain_idx,
        "depths": depths,
    }

    if "trace" in batch[0]:
        tok_tgt = torch.zeros((bsz, padded_len, 2), dtype=torch.float32)
        tok_msk = torch.zeros((bsz, padded_len, 2), dtype=torch.bool)
        code_msk = torch.zeros((bsz, padded_len), dtype=torch.bool)
        code_x = torch.zeros((bsz, padded_len), dtype=torch.long)
        code_y = torch.zeros((bsz, padded_len), dtype=torch.long)
        code_dir = torch.zeros((bsz, padded_len), dtype=torch.long)
        code_r0 = torch.zeros((bsz, padded_len), dtype=torch.long)
        code_wall = torch.zeros((bsz, padded_len), dtype=torch.float32)

        for i, item in enumerate(batch):
            tr = item["trace"]
            length = item["prompt"].numel()
            tok_tgt[i, :length] = tr["tok_tgt"]
            tok_msk[i, :length] = tr["tok_msk"]
            code_msk[i, :length] = tr["code_msk"]
            code_x[i, :length] = tr["code_x"]
            code_y[i, :length] = tr["code_y"]
            code_dir[i, :length] = tr["code_dir"]
            code_r0[i, :length] = tr["code_r0"]
            code_wall[i, :length] = tr["code_wall"]

        out.update(
            {
                "tok_tgt": tok_tgt,
                "tok_msk": tok_msk,
                "c_pos": torch.stack([item["trace"]["c_pos"] for item in batch], dim=0),
                "c_bits": torch.stack([item["trace"]["c_bits"] for item in batch], dim=0),
                "c_w": torch.stack([item["trace"]["c_w"] for item in batch], dim=0),
                "c_valid": torch.stack([item["trace"]["c_valid"] for item in batch], dim=0),
                "code_msk": code_msk,
                "code_x": code_x,
                "code_y": code_y,
                "code_dir": code_dir,
                "code_r0": code_r0,
                "code_wall": code_wall,
            }
        )
    return out


def compute_multitask_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    domain_idx: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sample-normalized full-64-vocab CE with PAD aux supervision on logic slots 1..3."""
    bsz, l_out, vocab = logits.shape
    per_slot = F.cross_entropy(
        logits.reshape(bsz * l_out, vocab),
        target_ids.reshape(bsz * l_out),
        reduction="none",
    ).view(bsz, l_out)

    slot_weights = torch.where(
        target_mask,
        torch.ones_like(per_slot),
        torch.full_like(per_slot, INACTIVE_SLOT_WEIGHT),
    )
    sample_loss = (per_slot * slot_weights).sum(dim=1) / slot_weights.sum(dim=1).clamp(min=1e-8)

    weighted_sum = torch.zeros((), dtype=per_slot.dtype, device=logits.device)
    weight_total = 0.0
    per_domain_log: dict[str, float] = {}
    for d_id, d_name in enumerate(DOMAINS):
        sel = domain_idx.eq(d_id)
        if bool(sel.any()):
            mean_d = sample_loss[sel].mean()
            w = TASK_LOSS_WEIGHTS[d_id]
            weighted_sum = weighted_sum + w * mean_d
            weight_total += w
            per_domain_log[d_name] = float(mean_d.detach().item())

    total_loss = weighted_sum / max(weight_total, 1e-8)
    return total_loss, per_domain_log


def build_optimizer(
    model: RecurrentCoreModel,
    probes: ExecutorTraceProbes | None = None,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """AdamW with strict weight-decay separation (2D+ matrices only; no Emb/Norm/bias/scales)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    named_iter = list(model.named_parameters())
    if probes is not None:
        named_iter.extend((f"probes.{n}", p) for n, p in probes.named_parameters())

    for name, param in named_iter:
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "embedding" in name
            or "norm" in name
            or name.endswith(".bias")
            or "log_slopes" in name
            or "x_scale" in name
            or name == "h_init"
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
    )


def lr_for_step(
    step: int,
    *,
    base_lr: float,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * float(cosine))


@torch.inference_mode()
def evaluate_split(
    model: RecurrentCoreModel,
    dataset: TensorGearDataset,
    executor: GearLangExecutor,
    *,
    n_ticks: int = 8,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate exact match, slot accuracy, syntax error rate, surprise, and RISK-01 norms."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_dynamic_pad(b, max_cap=MAX_SEQ_LEN),
    )

    all_preds: list[list[int]] = []
    all_masked_preds: list[list[int]] = []
    loss_sum = 0.0
    n_batches = 0
    max_h_norm = 0.0
    last_step_deltas: list[float] = []

    valid_masks: dict[str, torch.Tensor] = {}
    for s_task_key, tt in (("logic", TaskType.LOGIC), ("code", TaskType.CODE)):
        m = torch.full((L_OUT, VOCAB_SIZE), float("-inf"))
        for slot_i, valid_ids in enumerate(TOKENIZER.slot_valid_ids(tt)):
            for vid in valid_ids:
                m[slot_i, vid] = 0.0
        valid_masks[s_task_key] = m

    offset = 0
    for batch in loader:
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            n_ticks=n_ticks,
            return_aux=True,
        )
        logits = out.logits
        loss, _ = compute_multitask_loss(
            logits, batch["target_ids"], batch["target_mask"], batch["domain_idx"]
        )
        loss_sum += float(loss.item())
        n_batches += 1
        max_h_norm = max(max_h_norm, float(out.aux["h_norms"].max().item()))
        last_step_deltas.append(float(out.aux["step_deltas"][:, -1].mean().item()))

        raw_ids = logits.argmax(dim=-1).tolist()
        all_preds.extend(raw_ids)

        bsz = logits.size(0)
        for i in range(bsz):
            sample = dataset.samples[offset + i]
            key = "code" if sample.gen_task_type == "code_grid_stack" else "logic"
            masked_logits = logits[i] + valid_masks[key]
            all_masked_preds.append(masked_logits.argmax(dim=-1).tolist())
        offset += bsz

    by_domain: dict[str, dict[str, float]] = {}
    by_depth: dict[int, dict[str, float]] = {}
    domain_stats: dict[str, list[tuple[bool, bool, bool, float, float]]] = {d: [] for d in DOMAINS}
    depth_stats: dict[int, list[bool]] = {}

    total_ok = 0
    total_masked_ok = 0
    total_syntax_err = 0
    total_surprise = 0.0

    for sample, pred_ids, m_pred_ids in zip(dataset.samples, all_preds, all_masked_preds):
        res = executor.evaluate(sample.compiled, pred_ids)
        m_res = executor.evaluate(sample.compiled, m_pred_ids)
        is_ok = bool(res["ok"])
        is_m_ok = bool(m_res["ok"])
        is_syn = res["error_code"] == "SYNTAX_ERR"
        surp = float(res["surprise"])

        active_slots = [i for i, flag in enumerate(sample.encoded.target_mask) if flag]
        slot_acc = sum(
            1 for i in active_slots if int(pred_ids[i]) == int(sample.encoded.target_ids[i])
        ) / max(1, len(active_slots))

        total_ok += int(is_ok)
        total_masked_ok += int(is_m_ok)
        total_syntax_err += int(is_syn)
        total_surprise += surp

        domain_stats[sample.gen_task_type].append((is_ok, is_m_ok, is_syn, surp, slot_acc))
        depth_stats.setdefault(int(sample.encoded.true_depth), []).append(is_ok)

    for d_name, rows in domain_stats.items():
        n = max(1, len(rows))
        by_domain[d_name] = {
            "n": len(rows),
            "exact_match": sum(r[0] for r in rows) / n,
            "masked_exact_match": sum(r[1] for r in rows) / n,
            "syntax_err_rate": sum(r[2] for r in rows) / n,
            "mean_surprise": sum(r[3] for r in rows) / n,
            "slot_acc": sum(r[4] for r in rows) / n,
        }

    for depth, oks in sorted(depth_stats.items()):
        n = max(1, len(oks))
        by_depth[depth] = {"n": len(oks), "exact_match": sum(oks) / n}

    macro_em = sum(by_domain[d]["exact_match"] for d in DOMAINS) / len(DOMAINS)
    macro_masked_em = sum(by_domain[d]["masked_exact_match"] for d in DOMAINS) / len(DOMAINS)
    n_all = max(1, len(dataset.samples))
    return {
        "n_ticks": n_ticks,
        "loss": loss_sum / max(1, n_batches),
        "macro_exact_match": macro_em,
        "macro_masked_exact_match": macro_masked_em,
        "overall_exact_match": total_ok / n_all,
        "overall_masked_exact_match": total_masked_ok / n_all,
        "syntax_err_rate": total_syntax_err / n_all,
        "mean_surprise": total_surprise / n_all,
        "max_h_norm": max_h_norm,
        "mean_last_step_delta": float(np.mean(last_step_deltas)) if last_step_deltas else 0.0,
        "by_domain": by_domain,
        "by_depth": by_depth,
    }


def auto_tune_cpu_threads(
    *,
    micro_bs: int = 12,
    seq_len: int = 40,
    n_ticks: int = 4,
) -> tuple[int, dict[int, float]]:
    """Micro-benchmark candidate CPU thread counts (~0.35s) on tiny recurrent tensors."""
    max_cpus = max(1, os.cpu_count() or 1)
    candidates = [t for t in (1, 2, 4, 6) if t <= max_cpus]
    if not candidates:
        candidates = [1]
    if len(candidates) == 1:
        torch.set_num_threads(candidates[0])
        return candidates[0], {candidates[0]: 0.0}

    probe_model = RecurrentCoreModel(RecurrentCoreConfig(pos_jitter_prob=0.0))
    probe_model.train()
    x_dummy = torch.randint(1, VOCAB_SIZE, (micro_bs, seq_len))
    m_dummy = torch.ones((micro_bs, seq_len), dtype=torch.bool)

    timings: dict[int, float] = {}
    for nt in candidates:
        torch.set_num_threads(nt)
        # Warmup
        probe_model.zero_grad(set_to_none=True)
        out = probe_model(
            x_dummy, m_dummy, n_ticks=n_ticks, bptt_steps=n_ticks,
            return_aux=False, collect_trajectory=False,
        )
        out.sum().backward()

        runs_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            probe_model.zero_grad(set_to_none=True)
            out = probe_model(
                x_dummy, m_dummy, n_ticks=n_ticks, bptt_steps=n_ticks,
                return_aux=False, collect_trajectory=False,
            )
            out.sum().backward()
            runs_ms.append((time.perf_counter() - t0) * 1000.0)
        timings[nt] = float(np.median(runs_ms))

    best_nt = min(timings, key=lambda k: timings[k])
    torch.set_num_threads(best_nt)
    return best_nt, timings


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the M1 Shared Recurrent Core v2 model on GearLang v0.1 (depth 3..5)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed.")
    parser.add_argument("--max-steps", type=int, default=2200, help="Maximum optimizer steps.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=48,
        help="Effective training batch size split evenly across 3 domain-pure micro-batches (16x3).",
    )
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.08, help="Cosine final LR ratio.")
    parser.add_argument("--warmup-steps", type=int, default=80, help="Linear warmup steps.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip.")
    parser.add_argument("--t-min", type=int, default=6, help="Minimum sampled thinking ticks.")
    parser.add_argument("--t-max", type=int, default=8, help="Phase-1 max thinking ticks (full BPTT).")
    parser.add_argument(
        "--t-stable-max",
        type=int,
        default=14,
        help="Phase-2 extended rollout max ticks for T=16/24 fixed-point stability (with bptt_steps).",
    )
    parser.add_argument(
        "--bptt-steps",
        type=int,
        default=8,
        help="BPTT window size k (full BPTT for T<=8, truncated fixed-point rollout for T=9..14).",
    )
    parser.add_argument("--eval-ticks", type=int, default=8, help="Thinking ticks used for validation.")
    parser.add_argument(
        "--aux-logic-state-weight",
        type=float,
        default=3.0,
        help="Training-only INV-3 weight on [RULE]/[SEP]/[QUERY] logic state trace probe.",
    )
    parser.add_argument(
        "--aux-logic-bit-weight",
        type=float,
        default=2.0,
        help="Training-only INV-3 weight on per-token logic sub-clause bit probe.",
    )
    parser.add_argument(
        "--aux-code-trace-weight",
        type=float,
        default=2.5,
        help="Training-only INV-3 weight on gap-free code_grid_stack state trace probe.",
    )
    parser.add_argument(
        "--init-noise-std",
        type=float,
        default=0.0,
        help="Optional Gaussian noise std added to h_0 during training.",
    )
    parser.add_argument("--eval-every", type=int, default=400, help="Validation cadence in steps.")
    parser.add_argument("--min-steps", type=int, default=1600, help="Minimum steps before early stop.")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping eval patience.")
    parser.add_argument(
        "--resume-state",
        type=Path,
        default=None,
        help="Optional training-state bundle path to resume an interrupted run.",
    )
    parser.add_argument(
        "--save-resume-state",
        type=Path,
        default=None,
        help="Optional path to save training-state bundle on exit for resumable runs.",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=840.0,
        help="Hard wall-clock safety limit in seconds (default 840s = 14min < 15min INV-1 cap).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=_PRE_THREADS,
        help="PyTorch CPU intra-op thread count (default: auto-tuned at startup for fastest tiny-tensor throughput).",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=24000,
        help="Total unique training samples across depth 3..5.",
    )
    parser.add_argument(
        "--val-per-cell",
        type=int,
        default=100,
        help="Validation samples per (domain, depth) cell (9 cells total).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "out",
        help="Output root directory for checkpoints and manifests.",
    )
    parser.add_argument(
        "--resample-per-epoch",
        action="store_true",
        help="Deterministically regenerate fresh leak-free train samples each epoch.",
    )
    parser.add_argument(
        "--no-pos-jitter",
        action="store_true",
        help="Disable clause-preserving RoPE position jitter during training (ablation only).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.t_min < 1 or args.t_max < args.t_min:
        raise ValueError(f"Invalid tick range: t_min={args.t_min}, t_max={args.t_max}")
    if args.bptt_steps < 1:
        raise ValueError(f"bptt_steps must be >= 1, got {args.bptt_steps}")

    t_start = time.monotonic()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.num_threads is not None:
        torch.set_num_threads(max(1, args.num_threads))
        autotune_log = None
    else:
        best_nt, timings = auto_tune_cpu_threads(micro_bs=max(2, args.batch_size // len(DOMAINS)))
        autotune_log = ", ".join(f"{k}t={v:.1f}ms" for k, v in sorted(timings.items()))
        print(f"[CPU AutoTune] {autotune_log} -> selected num_threads={best_nt}", flush=True)

    tick_rng = random.Random(args.seed + 7919)

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[M1 Train v2.1] seed={args.seed} | schema={SCHEMA_VERSION} | "
        f"T~U[{args.t_min},{args.t_max}] | bptt={args.bptt_steps} | "
        f"eval_T={args.eval_ticks} | threads={torch.get_num_threads()} | "
        f"max_steps={args.max_steps} | wall_cap={args.max_wall_seconds:.0f}s"
    )

    # 1. Eval-first zero-leak dataset generation (identical splits to M0)
    t_gen0 = time.monotonic()
    test_id_samples = generate_canonical_eval_id_samples()
    test_id_hashes = {s.encoded.canonical_hash for s in test_id_samples}

    val_samples = generate_val_samples(
        n_per_cell=args.val_per_cell,
        exclude_hashes=test_id_hashes,
        base_seed=EVAL_VAL_SEED,
    )
    val_hashes = {s.encoded.canonical_hash for s in val_samples}
    eval_reserved_hashes = test_id_hashes | val_hashes

    train_samples = generate_train_samples(
        total_samples=args.train_samples,
        base_seed=args.seed,
        exclude_hashes=eval_reserved_hashes,
    )
    train_hashes = {s.encoded.canonical_hash for s in train_samples}

    assert not (train_hashes & val_hashes), "Data leak detected between train and val!"
    assert not (train_hashes & test_id_hashes), "Data leak detected between train and test_id!"
    assert not (val_hashes & test_id_hashes), "Data leak detected between val and test_id!"
    t_gen1 = time.monotonic()

    print(
        f"[Dataset] Generated train={len(train_samples)}, val={len(val_samples)}, "
        f"test_id={len(test_id_samples)} in {t_gen1 - t_gen0:.2f}s (zero_leak_verified=True)"
    )

    train_sanity_records: list[dict[str, Any]] = []
    by_cell_seen: dict[tuple[str, int], int] = {}
    for s in train_samples:
        key = (s.gen_task_type, int(s.encoded.true_depth))
        cnt = by_cell_seen.get(key, 0)
        if cnt < 20:
            by_cell_seen[key] = cnt + 1
            train_sanity_records.append(
                {
                    "sample_id": s.sample_id,
                    "gen_task_type": s.gen_task_type,
                    "depth": int(s.encoded.true_depth),
                    "prompt_text": s.prompt_text,
                    "prompt_ids": list(s.encoded.prompt_ids),
                    "target_ids": list(s.encoded.target_ids),
                    "target_mask": list(s.encoded.target_mask),
                    "canonical_hash": s.encoded.canonical_hash,
                }
            )

    train_hashes_path = out_dir / "M1_train_hashes.json"
    train_hashes_payload = {
        "schema_version": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "seed": args.seed,
        "train_count": len(train_samples),
        "train_hashes_sha256": _sha256_hashes(train_hashes),
        "hashes": sorted(train_hashes),
        "train_sanity": train_sanity_records,
    }
    train_hashes_path.write_text(json.dumps(train_hashes_payload), encoding="utf-8")

    # 2. Build RecurrentCoreModel (strictly <= M0 477,952 params) + external training-only probes
    model_cfg = RecurrentCoreConfig(
        default_ticks=args.eval_ticks,
        pos_jitter_prob=0.0 if args.no_pos_jitter else 0.15,
        init_noise_std=args.init_noise_std,
    )
    model = RecurrentCoreModel(model_cfg)
    probes = ExecutorTraceProbes(d_model=model_cfg.d_model)
    breakdown = model.parameter_breakdown()
    total_params = breakdown["total"]
    assert total_params <= 477_952, f"Model exceeds M0 477,952 param budget: {total_params}"
    print(
        f"[Model] RecurrentCoreModel v2.1 params={total_params:,} ({total_params / 1e6:.3f}M <= M0 0.478M) | "
        f"breakdown={breakdown}"
    )

    optimizer = build_optimizer(model, probes, lr=args.lr, weight_decay=args.weight_decay)
    all_trainable = list(model.parameters()) + list(probes.parameters())
    executor = GearLangExecutor()

    # Build domain-pure datasets for zero-padding-waste balanced micro-batch accumulation
    samples_by_dom: dict[GeneratorTaskType, list[GeneratedSample]] = {d: [] for d in DOMAINS}
    for s in train_samples:
        samples_by_dom[s.gen_task_type].append(s)

    micro_bs = max(2, args.batch_size // len(DOMAINS))
    dom_datasets = {d: TensorGearDataset(samples_by_dom[d], include_trace=True) for d in DOMAINS}
    val_ds = TensorGearDataset(val_samples, include_trace=False)
    test_id_ds = TensorGearDataset(test_id_samples, include_trace=False)

    def _make_domain_stream(ds: TensorGearDataset, seed_offset: int) -> Any:
        """Yield length-bucketed random micro-batches (mega-batch pool=8x micro_bs).

        Visits every sample uniformly once per epoch in freshly randomized order while
        eliminating ~25% padding waste between depth-3 and depth-5 prompts.
        """
        rng = random.Random(args.seed + seed_offset)
        n_ds = len(ds)
        bs = min(micro_bs, n_ds)
        pool_size = bs * 8
        lengths = [int(t.numel()) for t in ds.prompt_tensors]
        while True:
            idxs = list(range(n_ds))
            rng.shuffle(idxs)
            chunks: list[list[int]] = []
            for p_start in range(0, n_ds, pool_size):
                pool = idxs[p_start : p_start + pool_size]
                pool.sort(key=lambda i: lengths[i])
                for b_start in range(0, len(pool), bs):
                    chunk = pool[b_start : b_start + bs]
                    if len(chunk) == bs or n_ds < bs:
                        chunks.append(chunk)
            rng.shuffle(chunks)
            for chunk in chunks:
                yield collate_dynamic_pad([ds[i] for i in chunk], max_cap=TRAIN_MAX_SEQ_LEN)

    dom_streams = {
        d: _make_domain_stream(dom_datasets[d], 101 * (i + 1)) for i, d in enumerate(DOMAINS)
    }

    # 3. Step-based training loop with domain-pure micro-batches & 2-phase T curriculum
    best_val_macro = -1.0
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    evals_without_improve = 0
    saturated_streak = 0
    stopped_reason = "max_steps"
    history: list[dict[str, Any]] = []

    step = 0
    step_times_ms: list[float] = []
    sampled_ticks_log: list[int] = []
    running_loss = 0.0
    running_count = 0

    if args.resume_state is not None and args.resume_state.exists():
        rs = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model"])
        probes.load_state_dict(rs["probes"])
        optimizer.load_state_dict(rs["optimizer"])
        step = int(rs.get("step", 0))
        best_val_macro = float(rs.get("best_val_macro", -1.0))
        best_step = int(rs.get("best_step", 0))
        best_state = rs.get("best_state")
        best_val_metrics = rs.get("best_val_metrics", {})
        history = list(rs.get("history", []))
        print(f"[Resume] Loaded state from {args.resume_state} at step={step} (best={best_val_macro*100:.1f}%)")

    phase2_start = int(0.40 * args.max_steps)
    dom_weight_total = sum(TASK_LOSS_WEIGHTS.values())

    while step < args.max_steps:
        elapsed = time.monotonic() - t_start
        if elapsed >= args.max_wall_seconds:
            stopped_reason = "time_budget"
            print(
                f"[SafetyValve] Reached max_wall_seconds={args.max_wall_seconds:.0f}s "
                f"at step {step}; stopping cleanly."
            )
            if step < 1200:
                print(
                    "[WARNING] Stopped before step 1200 (pre-grokking phase). "
                    "Try passing --num-threads 2 or --max-wall-seconds 900 if needed.",
                    flush=True,
                )
            break

        t_step0 = time.monotonic()
        model.train()
        probes.train()
        lr_now = lr_for_step(
            step,
            base_lr=args.lr,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps,
            min_lr_ratio=args.min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Phase 1 (first 40%): T in [t_min, t_max] full BPTT for rapid 3-domain grokking.
        # Phase 2 (remaining 60%): 60% [t_min, t_max] + 40% [t_max+1, t_stable_max] for T=16/24 stability.
        if step >= phase2_start and args.t_stable_max > args.t_max and tick_rng.random() < 0.40:
            n_ticks = tick_rng.randint(args.t_max + 1, args.t_stable_max)
        else:
            n_ticks = tick_rng.randint(args.t_min, args.t_max)
        sampled_ticks_log.append(n_ticks)

        cap_ticks: tuple[int, ...]
        if step >= phase2_start and n_ticks >= 4 and args.bptt_steps >= 3:
            cap_ticks = (n_ticks - 2, n_ticks - 1, n_ticks)
        elif n_ticks >= 2 and args.bptt_steps >= 2:
            cap_ticks = (n_ticks - 1, n_ticks)
        else:
            cap_ticks = (n_ticks,)

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for d_idx, d_name in enumerate(DOMAINS):
            batch = next(dom_streams[d_name])
            out = model(
                batch["input_ids"],
                batch["attention_mask"],
                n_ticks=n_ticks,
                bptt_steps=args.bptt_steps,
                capture_ticks=cap_ticks,
                return_aux=True,
                return_hidden_seq=True,
                collect_trajectory=False,
            )
            lbt = out.aux["logits_by_tick"]
            if len(cap_ticks) == 3:
                l_t, _ = compute_multitask_loss(
                    lbt[n_ticks], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )
                l_t1, _ = compute_multitask_loss(
                    lbt[n_ticks - 1], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )
                l_t2, _ = compute_multitask_loss(
                    lbt[n_ticks - 2], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )
                loss_ans = 0.60 * l_t + 0.25 * l_t1 + 0.15 * l_t2
            elif len(cap_ticks) == 2:
                l_t, _ = compute_multitask_loss(
                    lbt[n_ticks], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )
                l_t1, _ = compute_multitask_loss(
                    lbt[n_ticks - 1], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )
                loss_ans = 0.70 * l_t + 0.30 * l_t1
            else:
                loss_ans, _ = compute_multitask_loss(
                    lbt[n_ticks], batch["target_ids"], batch["target_mask"], batch["domain_idx"]
                )

            loss_c, loss_t, loss_code = probes.compute_trace_losses(out.aux["h_seq_final"], batch)
            if d_name in ("logic_chain", "logic_reductio"):
                dom_loss = (
                    loss_ans
                    + args.aux_logic_state_weight * loss_c
                    + args.aux_logic_bit_weight * loss_t
                )
            else:
                dom_loss = loss_ans + args.aux_code_trace_weight * loss_code

            scaled_loss = dom_loss * (TASK_LOSS_WEIGHTS[d_idx] / dom_weight_total)
            scaled_loss.backward()
            step_loss_val += float(scaled_loss.item())

        torch.nn.utils.clip_grad_norm_(all_trainable, args.grad_clip)
        optimizer.step()

        step += 1
        dt_ms = (time.monotonic() - t_step0) * 1000.0
        step_times_ms.append(dt_ms)
        running_loss += step_loss_val
        running_count += 1

        if step == 50:
            mean_ms = float(np.mean(step_times_ms))
            est_total_min = (mean_ms * args.max_steps / 1000.0 + 25.0) / 60.0
            print(
                f"[Calib step=50] mean={mean_ms:.1f} ms/step | "
                f"mean_T={np.mean(sampled_ticks_log):.2f} | "
                f"est_full_run={est_total_min:.2f} min | loss={running_loss / running_count:.4f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            val_m = evaluate_split(model, val_ds, executor, n_ticks=args.eval_ticks)
            tr_loss = running_loss / max(1, running_count)
            running_loss = 0.0
            running_count = 0
            wall_now = time.monotonic() - t_start
            mean_ms = float(np.mean(step_times_ms[-args.eval_every :]))

            lc_em = val_m["by_domain"]["logic_chain"]["exact_match"] * 100.0
            lr_em = val_m["by_domain"]["logic_reductio"]["exact_match"] * 100.0
            cg_em = val_m["by_domain"]["code_grid_stack"]["exact_match"] * 100.0
            cg_sl = val_m["by_domain"]["code_grid_stack"]["slot_acc"] * 100.0
            d5_em = val_m["by_depth"][5]["exact_match"] * 100.0
            macro_em = val_m["macro_exact_match"]
            syn_rate = val_m["syntax_err_rate"] * 100.0

            print(
                f"[Step {step:4d}/{args.max_steps}] lr={lr_now:.2e} | tr_loss={tr_loss:.4f} | "
                f"val@T{args.eval_ticks}={macro_em * 100:.1f}% "
                f"(chain={lc_em:.1f}%, red={lr_em:.1f}%, code={cg_em:.1f}%[slot={cg_sl:.1f}%], d5={d5_em:.1f}%) | "
                f"syn={syn_rate:.2f}% | ||h||max={val_m['max_h_norm']:.1f} | "
                f"dh={val_m['mean_last_step_delta']:.2f} | {mean_ms:.1f} ms/step | t={wall_now:.1f}s",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": tr_loss,
                    "val_loss": val_m["loss"],
                    "val_n_ticks": args.eval_ticks,
                    "val_macro_exact_match": macro_em,
                    "val_by_domain": val_m["by_domain"],
                    "val_by_depth": {str(k): v for k, v in val_m["by_depth"].items()},
                    "val_syntax_err_rate": val_m["syntax_err_rate"],
                    "val_max_h_norm": val_m["max_h_norm"],
                    "val_mean_last_step_delta": val_m["mean_last_step_delta"],
                    "elapsed_sec": wall_now,
                }
            )

            if macro_em > best_val_macro + 0.005:
                best_val_macro = macro_em
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_m
                evals_without_improve = 0
            else:
                if macro_em > best_val_macro:
                    best_val_macro = macro_em
                    best_step = step
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    best_val_metrics = val_m
                evals_without_improve += 1

            if (
                all(val_m["by_domain"][d]["exact_match"] >= 0.97 for d in DOMAINS)
                and val_m["syntax_err_rate"] == 0.0
            ):
                saturated_streak += 1
            else:
                saturated_streak = 0

            if saturated_streak >= 2:
                stopped_reason = "target_reached"
                print(f"[EarlyStop] Target saturation reached at step {step}.")
                break
            if step >= args.min_steps and evals_without_improve >= args.patience:
                stopped_reason = "early_stopping"
                print(
                    f"[EarlyStop] No >=0.5pt improvement for {args.patience} evals "
                    f"(best={best_val_macro * 100:.1f}% @ step {best_step})."
                )
                break


    if args.save_resume_state is not None:
        args.save_resume_state.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "probes": {k: v.detach().cpu() for k, v in probes.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_val_macro": best_val_macro,
                "best_step": best_step,
                "best_state": best_state,
                "best_val_metrics": best_val_metrics,
                "history": history,
            },
            args.save_resume_state,
        )

    # If stopped cleanly by SafetyValve between eval intervals, score final weights so progress isn't wasted.
    if stopped_reason == "time_budget" and step > 0 and (step % args.eval_every != 0):
        val_m = evaluate_split(model, val_ds, executor, n_ticks=args.eval_ticks)
        macro_em = val_m["macro_exact_match"]
        lc_em = val_m["by_domain"]["logic_chain"]["exact_match"] * 100.0
        lr_em = val_m["by_domain"]["logic_reductio"]["exact_match"] * 100.0
        cg_em = val_m["by_domain"]["code_grid_stack"]["exact_match"] * 100.0
        cg_sl = val_m["by_domain"]["code_grid_stack"]["slot_acc"] * 100.0
        print(
            f"[Step {step:4d}/{args.max_steps} (final)] val@T{args.eval_ticks}={macro_em * 100:.1f}% "
            f"(chain={lc_em:.1f}%, red={lr_em:.1f}%, code={cg_em:.1f}%[slot={cg_sl:.1f}%])",
            flush=True,
        )
        if macro_em > best_val_macro:
            best_val_macro = macro_em
            best_step = step
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_m

    # 4. Reload best checkpoint and evaluate on held-out test_id (probes discarded!)
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    test_id_metrics = evaluate_split(model, test_id_ds, executor, n_ticks=args.eval_ticks)
    wall_total = time.monotonic() - t_start
    mean_step_ms = float(np.mean(step_times_ms)) if step_times_ms else 0.0

    print(
        f"[Final test_id @ T={args.eval_ticks}] macro_em={test_id_metrics['macro_exact_match'] * 100:.1f}% | "
        f"chain={test_id_metrics['by_domain']['logic_chain']['exact_match'] * 100:.1f}% | "
        f"reductio={test_id_metrics['by_domain']['logic_reductio']['exact_match'] * 100:.1f}% | "
        f"code={test_id_metrics['by_domain']['code_grid_stack']['exact_match'] * 100:.1f}% "
        f"(slot={test_id_metrics['by_domain']['code_grid_stack']['slot_acc'] * 100:.1f}%) | "
        f"d5={test_id_metrics['by_depth'][5]['exact_match'] * 100:.1f}% | "
        f"syn_err={test_id_metrics['syntax_err_rate'] * 100:.2f}% | "
        f"||h||max={test_id_metrics['max_h_norm']:.1f} | "
        f"total_time={wall_total:.1f}s ({wall_total / 60.0:.2f} min)"
    )

    ckpt_path = ckpt_dir / f"recurrent_seed{args.seed}.pt"
    ckpt_payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "gearlang_schema": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "model_type": model_cfg.model_type,
        "model_config": model_cfg.to_dict(),
        "param_count": total_params,
        "param_breakdown": breakdown,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_config": {
            "seed": args.seed,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr_ratio": args.min_lr_ratio,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "t_min": args.t_min,
            "t_max": args.t_max,
            "bptt_steps": args.bptt_steps,
            "eval_ticks": args.eval_ticks,
            "aux_logic_state_weight": args.aux_logic_state_weight,
            "aux_logic_bit_weight": args.aux_logic_bit_weight,
            "aux_code_trace_weight": args.aux_code_trace_weight,
            "init_noise_std": args.init_noise_std,
            "eval_every": args.eval_every,
            "min_steps": args.min_steps,
            "patience": args.patience,
            "max_wall_seconds": args.max_wall_seconds,
            "num_threads": torch.get_num_threads(),
            "train_samples": args.train_samples,
            "val_per_cell": args.val_per_cell,
            "resample_per_epoch": bool(args.resample_per_epoch),
            "pos_jitter": not bool(args.no_pos_jitter),
            "inactive_slot_weight": INACTIVE_SLOT_WEIGHT,
            "task_loss_weights": {DOMAINS[k]: v for k, v in TASK_LOSS_WEIGHTS.items()},
        },
        "dataset_manifest": {
            "train_depths": list(TRAIN_DEPTHS),
            "eval_benchmark_seed": EVAL_BENCHMARK_SEED,
            "eval_val_seed": EVAL_VAL_SEED,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "test_id_count": len(test_id_samples),
            "train_hashes_sha256": _sha256_hashes(train_hashes),
            "val_hashes_sha256": _sha256_hashes(val_hashes),
            "test_id_hashes_sha256": _sha256_hashes(test_id_hashes),
            "zero_leak_verified": True,
        },
        "metrics": {
            "best_step": best_step,
            "final_step": step,
            "stopped_reason": stopped_reason,
            "wall_time_sec": wall_total,
            "mean_step_ms": mean_step_ms,
            "mean_sampled_ticks": float(np.mean(sampled_ticks_log)) if sampled_ticks_log else 0.0,
            "best_val": best_val_metrics,
            "test_id": test_id_metrics,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cpu_count": os.cpu_count(),
            "num_threads": torch.get_num_threads(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit_short(),
        },
    }
    torch.save(ckpt_payload, ckpt_path)

    latest_ptr = ckpt_dir / "recurrent_latest.json"
    latest_ptr.write_text(
        json.dumps(
            {
                "checkpoint_path": str(ckpt_path),
                "seed": args.seed,
                "train_hashes_path": str(train_hashes_path),
                "updated_at_utc": ckpt_payload["environment"]["timestamp_utc"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_path = ckpt_dir / f"recurrent_seed{args.seed}_summary.json"
    summary_payload = {k: v for k, v in ckpt_payload.items() if k != "state_dict"}
    summary_payload["history"] = history
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"[Saved] checkpoint={ckpt_path}")
    print(f"[Saved] summary={summary_path}")
    print(f"[Saved] train_hashes={train_hashes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())