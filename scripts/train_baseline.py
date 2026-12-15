"""CPU-first training script for the M0 1-pass baseline model (T-M0-02).

Verification command:
    python scripts/train_baseline.py --seed 42

Design highlights (INV-1 / INV-2 / INV-3):
- Eval-first deterministic zero-leak splitting (reserves canonical eval_depth
  depth 3..5 benchmark hashes and val hashes before generating train samples).
- Full 64-vocab CE across all 4 slots with PAD auxiliary supervision (weight
  0.25 on inactive logic slots) + static task weighting so SYNTAX_ERR drops to
  ~0% while keeping raw 64-vocab decoding observable.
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


def _preconfigure_cpu_env(argv: Sequence[str] | None) -> int:
    default_threads = min(6, os.cpu_count() or 1)
    threads = default_threads
    args_list = list(sys.argv[1:] if argv is None else argv)
    for idx, tok in enumerate(args_list):
        if tok == "--num-threads" and idx + 1 < len(args_list):
            try:
                threads = max(1, int(args_list[idx + 1]))
            except ValueError:
                pass
        elif tok.startswith("--num-threads="):
            try:
                threads = max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                pass
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    return threads


_PRE_THREADS = _preconfigure_cpu_env(None)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    SCHEMA_VERSION,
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
from haguruma.models.baseline_onepass import BaselineOnePassConfig, BaselineOnePassModel


CHECKPOINT_SCHEMA_VERSION = "haguruma.ckpt.v1"
EVAL_BENCHMARK_SEED = 20261212
EVAL_BENCHMARK_N_PER_CELL = 200
EVAL_VAL_SEED = 100001
INACTIVE_SLOT_WEIGHT = 0.25
DOMAINS: tuple[GeneratorTaskType, ...] = (
    "logic_chain",
    "logic_reductio",
    "code_grid_stack",
)
DOMAIN_TO_IDX: dict[GeneratorTaskType, int] = {d: i for i, d in enumerate(DOMAINS)}
TASK_LOSS_WEIGHTS: dict[int, float] = {
    0: 1.0,  # logic_chain
    1: 1.5,  # logic_reductio
    2: 1.2,  # code_grid_stack (4-slot structured grid/stack execution)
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
    """Generate stratified train samples (25/25/50 domain, 30/35/35 depth 3/4/5)."""
    domain_shares: dict[GeneratorTaskType, float] = {
        "logic_chain": 0.25,
        "logic_reductio": 0.25,
        "code_grid_stack": 0.50,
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


class TensorGearDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]]):
    """Pre-tensorized in-memory dataset to keep CPU training loop overhead near zero."""

    def __init__(self, samples: Sequence[GeneratedSample]) -> None:
        self.prompt_tensors: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        self.target_masks: list[torch.Tensor] = []
        self.domain_indices: list[int] = []
        self.depths: list[int] = []
        self.samples = list(samples)

        for s in samples:
            self.prompt_tensors.append(torch.tensor(s.encoded.prompt_ids, dtype=torch.long))
            self.target_ids.append(torch.tensor(s.encoded.target_ids, dtype=torch.long))
            self.target_masks.append(torch.tensor(s.encoded.target_mask, dtype=torch.bool))
            self.domain_indices.append(DOMAIN_TO_IDX[s.gen_task_type])
            self.depths.append(int(s.encoded.true_depth))

    def __len__(self) -> int:
        return len(self.prompt_tensors)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        return (
            self.prompt_tensors[idx],
            self.target_ids[idx],
            self.target_masks[idx],
            self.domain_indices[idx],
            self.depths[idx],
        )


def collate_dynamic_pad(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]],
    *,
    max_cap: int = TRAIN_MAX_SEQ_LEN,
) -> dict[str, torch.Tensor]:
    """Dynamic batch padding rounded up to a multiple of 8 (AVX2 alignment)."""
    bsz = len(batch)
    raw_max = max(item[0].numel() for item in batch)
    padded_len = min(max_cap, ((raw_max + 7) // 8) * 8)
    if padded_len < raw_max:
        padded_len = ((raw_max + 7) // 8) * 8

    input_ids = torch.full((bsz, padded_len), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((bsz, padded_len), dtype=torch.bool)
    target_ids = torch.stack([item[1] for item in batch], dim=0)
    target_mask = torch.stack([item[2] for item in batch], dim=0)
    domain_idx = torch.tensor([item[3] for item in batch], dtype=torch.long)
    depths = torch.tensor([item[4] for item in batch], dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item[0]
        length = seq.numel()
        input_ids[i, :length] = seq
        attention_mask[i, :length] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target_ids": target_ids,
        "target_mask": target_mask,
        "domain_idx": domain_idx,
        "depths": depths,
    }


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

    # Supervise active slots with weight 1.0 and inactive (PAD) slots with 0.25 so
    # LOGIC outputs [ans, PAD, PAD, PAD] cleanly without SYNTAX_ERR in raw decoding.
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
    model: BaselineOnePassModel,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """AdamW with strict weight-decay separation (2D+ matrices only; no Emb/Norm/bias)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "embedding" in name
            or "norm" in name
            or name.endswith(".bias")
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
    model: BaselineOnePassModel,
    dataset: TensorGearDataset,
    executor: GearLangExecutor,
    *,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate exact match, slot accuracy, syntax error rate, and mean surprise."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_dynamic_pad(b, max_cap=TRAIN_MAX_SEQ_LEN),
    )

    all_preds: list[list[int]] = []
    all_masked_preds: list[list[int]] = []
    loss_sum = 0.0
    n_batches = 0

    valid_masks: dict[str, torch.Tensor] = {}
    for s_task_key, tt in (("logic", TaskType.LOGIC), ("code", TaskType.CODE)):
        m = torch.full((L_OUT, VOCAB_SIZE), float("-inf"))
        for slot_i, valid_ids in enumerate(TOKENIZER.slot_valid_ids(tt)):
            for vid in valid_ids:
                m[slot_i, vid] = 0.0
        valid_masks[s_task_key] = m

    offset = 0
    for batch in loader:
        logits = model(batch["input_ids"], batch["attention_mask"])
        loss, _ = compute_multitask_loss(
            logits, batch["target_ids"], batch["target_mask"], batch["domain_idx"]
        )
        loss_sum += float(loss.item())
        n_batches += 1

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
    depth_stats: dict[int, list[bool]] = {d: [] for d in TRAIN_DEPTHS}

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
        depth_stats[int(sample.encoded.true_depth)].append(is_ok)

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

    for depth, oks in depth_stats.items():
        n = max(1, len(oks))
        by_depth[depth] = {"n": len(oks), "exact_match": sum(oks) / n}

    macro_em = sum(by_domain[d]["exact_match"] for d in DOMAINS) / len(DOMAINS)
    macro_masked_em = sum(by_domain[d]["masked_exact_match"] for d in DOMAINS) / len(DOMAINS)
    n_all = max(1, len(dataset.samples))
    return {
        "loss": loss_sum / max(1, n_batches),
        "macro_exact_match": macro_em,
        "macro_masked_exact_match": macro_masked_em,
        "overall_exact_match": total_ok / n_all,
        "overall_masked_exact_match": total_masked_ok / n_all,
        "syntax_err_rate": total_syntax_err / n_all,
        "mean_surprise": total_surprise / n_all,
        "by_domain": by_domain,
        "by_depth": by_depth,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the M0 1-pass tiny baseline model on GearLang v0.1 (depth 3..5)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed.")
    parser.add_argument("--max-steps", type=int, default=4200, help="Maximum optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=2.0e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05, help="Cosine final LR ratio.")
    parser.add_argument("--warmup-steps", type=int, default=150, help="Linear warmup steps.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip.")
    parser.add_argument("--eval-every", type=int, default=300, help="Validation cadence in steps.")
    parser.add_argument("--min-steps", type=int, default=2400, help="Minimum steps before early stop.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping eval patience.")
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=780.0,
        help="Hard wall-clock safety limit in seconds (default 780s = 13min < 15min INV-1 cap).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=_PRE_THREADS,
        help="PyTorch CPU intra-op thread count (default min(6, cpu_count)).",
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
        default=200,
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
    t_start = time.monotonic()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(max(1, args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[M0 Train] seed={args.seed} | schema={SCHEMA_VERSION} | "
        f"threads={torch.get_num_threads()} | max_steps={args.max_steps} | "
        f"wall_cap={args.max_wall_seconds:.0f}s"
    )

    # 1. Eval-first zero-leak dataset generation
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

    train_hashes_path = out_dir / "M0_train_hashes.json"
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

    # 2. Build model and assert INV-1 parameter budget (<= 0.5M)
    model_cfg = BaselineOnePassConfig(
        pos_jitter_prob=0.0 if args.no_pos_jitter else 0.25,
    )
    model = BaselineOnePassModel(model_cfg)
    breakdown = model.parameter_breakdown()
    total_params = breakdown["total"]
    assert total_params <= 500_000, f"Model exceeds 0.5M INV-1 budget: {total_params}"
    print(
        f"[Model] BaselineOnePassModel params={total_params:,} ({total_params / 1e6:.3f}M) | "
        f"breakdown={breakdown}"
    )

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    executor = GearLangExecutor()

    train_ds = TensorGearDataset(train_samples)
    val_ds = TensorGearDataset(val_samples)
    test_id_ds = TensorGearDataset(test_id_samples)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
        generator=dl_gen,
        collate_fn=lambda b: collate_dynamic_pad(b, max_cap=TRAIN_MAX_SEQ_LEN),
    )

    # 3. Step-based training loop with wall-clock safety valve & early stopping
    best_val_macro = -1.0
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    evals_without_improve = 0
    saturated_streak = 0
    stopped_reason = "max_steps"
    history: list[dict[str, Any]] = []

    step = 0
    epoch = 0
    step_times_ms: list[float] = []
    running_loss = 0.0
    running_count = 0

    while step < args.max_steps:
        epoch += 1
        if args.resample_per_epoch and epoch > 1:
            fresh = generate_train_samples(
                total_samples=args.train_samples,
                base_seed=args.seed + 10000 * epoch,
                exclude_hashes=eval_reserved_hashes,
            )
            train_ds = TensorGearDataset(fresh)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=False,
                drop_last=True,
                generator=dl_gen,
                collate_fn=lambda b: collate_dynamic_pad(b, max_cap=TRAIN_MAX_SEQ_LEN),
            )

        for batch in train_loader:
            if step >= args.max_steps:
                break
            elapsed = time.monotonic() - t_start
            if elapsed >= args.max_wall_seconds:
                stopped_reason = "time_budget"
                print(
                    f"[SafetyValve] Reached max_wall_seconds={args.max_wall_seconds:.0f}s "
                    f"at step {step}; stopping cleanly."
                )
                break

            t_step0 = time.monotonic()
            model.train()
            lr_now = lr_for_step(
                step,
                base_lr=args.lr,
                warmup_steps=args.warmup_steps,
                max_steps=args.max_steps,
                min_lr_ratio=args.min_lr_ratio,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss, _ = compute_multitask_loss(
                logits, batch["target_ids"], batch["target_mask"], batch["domain_idx"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            step += 1
            dt_ms = (time.monotonic() - t_step0) * 1000.0
            step_times_ms.append(dt_ms)
            running_loss += float(loss.item())
            running_count += 1

            if step == 50:
                mean_ms = float(np.mean(step_times_ms))
                est_total_min = (mean_ms * args.max_steps / 1000.0 + 15.0) / 60.0
                print(
                    f"[Calib step=50] mean={mean_ms:.1f} ms/step | "
                    f"est_full_run={est_total_min:.2f} min | loss={running_loss / running_count:.4f}"
                )

            if step % args.eval_every == 0 or step == args.max_steps:
                val_m = evaluate_split(model, val_ds, executor)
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
                    f"val_macro={macro_em * 100:.1f}% (chain={lc_em:.1f}%, red={lr_em:.1f}%, "
                    f"code={cg_em:.1f}%[slot={cg_sl:.1f}%], d5={d5_em:.1f}%) | "
                    f"syn_err={syn_rate:.2f}% | {mean_ms:.1f} ms/step | elapsed={wall_now:.1f}s"
                )
                history.append(
                    {
                        "step": step,
                        "lr": lr_now,
                        "train_loss": tr_loss,
                        "val_loss": val_m["loss"],
                        "val_macro_exact_match": macro_em,
                        "val_by_domain": val_m["by_domain"],
                        "val_by_depth": {str(k): v for k, v in val_m["by_depth"].items()},
                        "val_syntax_err_rate": val_m["syntax_err_rate"],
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
                    all(val_m["by_domain"][d]["exact_match"] >= 0.98 for d in DOMAINS)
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

        if stopped_reason != "max_steps":
            break

    # 4. Reload best checkpoint and evaluate on held-out test_id
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    test_id_metrics = evaluate_split(model, test_id_ds, executor)
    wall_total = time.monotonic() - t_start
    mean_step_ms = float(np.mean(step_times_ms)) if step_times_ms else 0.0

    print(
        f"[Final test_id] macro_em={test_id_metrics['macro_exact_match'] * 100:.1f}% | "
        f"chain={test_id_metrics['by_domain']['logic_chain']['exact_match'] * 100:.1f}% | "
        f"reductio={test_id_metrics['by_domain']['logic_reductio']['exact_match'] * 100:.1f}% | "
        f"code={test_id_metrics['by_domain']['code_grid_stack']['exact_match'] * 100:.1f}% "
        f"(slot={test_id_metrics['by_domain']['code_grid_stack']['slot_acc'] * 100:.1f}%) | "
        f"d5={test_id_metrics['by_depth'][5]['exact_match'] * 100:.1f}% | "
        f"syn_err={test_id_metrics['syntax_err_rate'] * 100:.2f}% | "
        f"total_time={wall_total:.1f}s ({wall_total / 60.0:.2f} min)"
    )

    ckpt_path = ckpt_dir / f"baseline_seed{args.seed}.pt"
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

    latest_ptr = ckpt_dir / "baseline_latest.json"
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

    summary_path = ckpt_dir / f"baseline_seed{args.seed}_summary.json"
    summary_payload = {k: v for k, v in ckpt_payload.items() if k != "state_dict"}
    summary_payload["history"] = history
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"[Saved] checkpoint={ckpt_path}")
    print(f"[Saved] summary={summary_path}")
    print(f"[Saved] train_hashes={train_hashes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
