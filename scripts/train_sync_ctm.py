"""CPU-first training script for M2 SyncCTM (T-M2-01).

Usage:
    python scripts/train_sync_ctm.py --seed 42
    python scripts/train_sync_ctm.py --seed 42 --from-scratch

Design highlights (INV-1 / INV-2 / INV-3 / RISK-01 / RISK-04):
- Automatically warm-starts from the verified M1 checkpoint
  ``out/checkpoints/recurrent_seed42.pt`` when present (preserving 99.8-100% logic
  wavefront circuits via differential learning rates while training the new Private
  NLMs, Decayed Synchrony Matrix S_t, SyncStepController, and SyncCodaReadout).
- Trains strictly on ID depths ``d=3..5`` with the identical eval-first zero-leak
  hash reservation used by M0 and M1 (``train_eval_overlap_count == 0``).
- Optimizes the CTM 2-point loss (minimum-loss tick + maximum-certainty tick) with
  lightweight wrong-tick overconfidence calibration so easy items halt promptly and
  harder items continue resonating until synchrony and certainty converge.
- Preserves M1 v2.1 CPU throughput optimizations: startup CPU AutoTune (no forced
  OMP_WAIT_POLICY=PASSIVE), mega-batch length bucketing, AVX2 multiples-of-8 padding,
  and a hard wall-clock safety valve (default 660s <= 15 min on Core i5-10500).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence


def _preconfigure_cpu_env(argv: Sequence[str] | None) -> int | None:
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
import torch.nn.functional as F

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    SCHEMA_VERSION,
    TOKENIZER,
    VOCAB_SHA256,
    VOCAB_SIZE,
)
from haguruma.env.generator import GeneratedSample, TRAIN_DEPTHS
from haguruma.models.sync_ctm import (
    SyncCTMConfig,
    SyncCTMModel,
    compute_ctm_two_point_loss,
)

# Reuse proven M1 zero-leak splitters, executor trace probes, and dynamic pad collator
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from train_recurrent import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    DOMAINS,
    EVAL_BENCHMARK_N_PER_CELL,
    EVAL_BENCHMARK_SEED,
    EVAL_VAL_SEED,
    INACTIVE_SLOT_WEIGHT,
    TASK_LOSS_WEIGHTS,
    ExecutorTraceProbes,
    TensorGearDataset,
    collate_dynamic_pad,
    generate_canonical_eval_id_samples,
    generate_train_samples,
    generate_val_samples,
)


def _sha256_hashes(hashes: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest()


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


def iter_length_bucketed_batches(
    dataset: TensorGearDataset,
    *,
    batch_size: int,
    seed: int,
    mega_factor: int = 16,
) -> Iterator[dict[str, torch.Tensor]]:
    """Infinite epoch generator with mega-batch length bucketing (reduces CPU pad waste)."""
    n = len(dataset)
    lengths = [int(t.numel()) for t in dataset.prompt_tensors]
    rng = random.Random(seed)
    mega_size = max(batch_size, batch_size * mega_factor)
    while True:
        indices = list(range(n))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, n, mega_size):
            chunk = indices[start : start + mega_size]
            chunk.sort(key=lambda idx: lengths[idx])
            for b_start in range(0, len(chunk), batch_size):
                b_idx = chunk[b_start : b_start + batch_size]
                if len(b_idx) == batch_size:
                    batches.append(b_idx)
        rng.shuffle(batches)
        for b_idx in batches:
            yield collate_dynamic_pad([dataset[i] for i in b_idx])


def autotune_cpu_threads(
    model: SyncCTMModel,
    *,
    explicit_threads: int | None,
    bench_ticks: int = 8,
    bench_batch: int = 16,
    bench_len: int = 40,
) -> int:
    """Measure real PyTorch CPU speed across candidate thread counts and pick fastest."""
    avail = os.cpu_count() or 2
    if explicit_threads is not None:
        chosen = max(1, min(avail, int(explicit_threads)))
        torch.set_num_threads(chosen)
        return chosen

    cands = sorted({t for t in (1, 2, 4, 6) if t <= avail})
    if len(cands) <= 1:
        chosen = cands[0] if cands else 1
        torch.set_num_threads(chosen)
        return chosen

    was_training = model.training
    model.eval()
    dummy_ids = torch.randint(1, VOCAB_SIZE, (bench_batch, bench_len), dtype=torch.long)
    dummy_mask = torch.ones((bench_batch, bench_len), dtype=torch.bool)
    timings: dict[int, float] = {}
    with torch.inference_mode():
        for nt in cands:
            torch.set_num_threads(nt)
            _ = model(dummy_ids, dummy_mask, max_ticks=bench_ticks)
            t0 = time.perf_counter()
            for _ in range(2):
                _ = model(dummy_ids, dummy_mask, max_ticks=bench_ticks)
            timings[nt] = (time.perf_counter() - t0) * 1000.0 / 2.0
    model.train(was_training)
    chosen = min(timings, key=timings.__getitem__)
    torch.set_num_threads(chosen)
    summary = ", ".join(f"{k}t={v:.1f}ms" for k, v in sorted(timings.items()))
    print(f"[CPU AutoTune] {summary} -> selected num_threads={chosen}", flush=True)
    return chosen


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def evaluate_sync_ctm(
    model: SyncCTMModel,
    samples: Sequence[GeneratedSample],
    executor: GearLangExecutor,
    *,
    max_ticks: int = 16,
    certainty_threshold: float = 0.92,
    min_halt_ticks: int = 2,
    halt_patience: int = 2,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate SyncCTM with adaptive halting on a dataset split (ID val/test)."""
    model.eval()
    by_dom: dict[str, dict[str, Any]] = {
        d: {"n": 0, "em": 0, "slot_sum": 0.0, "syn_err": 0, "ticks": []} for d in DOMAINS
    }
    by_depth: dict[int, dict[str, Any]] = {
        d: {"n": 0, "em": 0, "ticks": []} for d in sorted({int(s.encoded.true_depth) for s in samples})
    }
    all_ticks: list[int] = []
    halted_cnt = 0
    max_h_norm = 0.0
    total_loss = 0.0
    total_items = 0

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        max_len = ((max(len(s.encoded.prompt_ids) for s in chunk) + 7) // 8) * 8
        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        target_ids = torch.full((bsz, L_OUT), PAD_ID, dtype=torch.long)
        for i, s in enumerate(chunk):
            pids = s.encoded.prompt_ids
            input_ids[i, : len(pids)] = torch.tensor(pids, dtype=torch.long)
            attn_mask[i, : len(pids)] = True
            target_ids[i] = torch.tensor(s.encoded.target_ids, dtype=torch.long)

        out = model(
            input_ids,
            attn_mask,
            max_ticks=max_ticks,
            adaptive_halt=True,
            certainty_threshold=certainty_threshold,
            min_halt_ticks=min_halt_ticks,
            halt_patience=halt_patience,
            fallback_best_certainty=True,
            return_aux=True,
        )
        preds = out.logits.argmax(dim=-1).tolist()
        hticks = out.aux["halt_ticks"].tolist()
        hby = out.aux["halted_by_threshold"].tolist()
        max_h_norm = max(max_h_norm, float(out.aux["h_norms"].max().item()))

        ce = F.cross_entropy(
            out.logits.reshape(-1, VOCAB_SIZE),
            target_ids.reshape(-1),
            reduction="mean",
        )
        total_loss += float(ce.item()) * bsz
        total_items += bsz

        for i, s in enumerate(chunk):
            gold = list(s.encoded.target_ids)
            pred = list(preds[i])
            em = int(pred == gold)
            t_used = int(hticks[i])
            all_ticks.append(t_used)
            halted_cnt += int(bool(hby[i]))

            active_slots = [j for j, m in enumerate(s.encoded.target_mask) if m]
            slot_acc = (
                sum(1 for j in active_slots if pred[j] == gold[j]) / max(1, len(active_slots))
            )
            ver = executor.evaluate(s.compiled, TOKENIZER.decode(pred))
            syn_err = int(ver.get("error_code") == "SYNTAX_ERR")

            dm = by_dom[s.gen_task_type]
            dm["n"] += 1
            dm["em"] += em
            dm["slot_sum"] += slot_acc
            dm["syn_err"] += syn_err
            dm["ticks"].append(t_used)

            dep = int(s.encoded.true_depth)
            dp = by_depth[dep]
            dp["n"] += 1
            dp["em"] += em
            dp["ticks"].append(t_used)

    dom_summary: dict[str, Any] = {}
    for d, st in by_dom.items():
        n = max(1, st["n"])
        dom_summary[d] = {
            "n": st["n"],
            "exact_match": st["em"] / n,
            "slot_acc": st["slot_sum"] / n,
            "syntax_err_rate": st["syn_err"] / n,
            "mean_ticks": float(np.mean(st["ticks"])) if st["ticks"] else 0.0,
        }
    depth_summary: dict[str, Any] = {}
    for dep, st in sorted(by_depth.items()):
        n = max(1, st["n"])
        depth_summary[str(dep)] = {
            "n": st["n"],
            "exact_match": st["em"] / n,
            "mean_ticks": float(np.mean(st["ticks"])) if st["ticks"] else 0.0,
        }

    macro_em = float(np.mean([dom_summary[d]["exact_match"] for d in DOMAINS]))
    syn_rate = sum(by_dom[d]["syn_err"] for d in DOMAINS) / max(1, total_items)
    return {
        "loss": total_loss / max(1, total_items),
        "macro_exact_match": macro_em,
        "syntax_err_rate": syn_rate,
        "mean_ticks": float(np.mean(all_ticks)) if all_ticks else 0.0,
        "halted_rate": halted_cnt / max(1, total_items),
        "max_h_norm": max_h_norm,
        "by_domain": dom_summary,
        "by_depth": depth_summary,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train M2 SyncCTM model (CPU-first).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "out",
        help="Root output directory for checkpoints and hashes.",
    )
    parser.add_argument(
        "--m1-checkpoint",
        type=Path,
        default=None,
        help="Optional M1 RecurrentCore checkpoint for warm-start (defaults to <out-dir>/checkpoints/recurrent_seed<seed>.pt if present).",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Train SyncCTM from scratch instead of warm-starting from M1 checkpoint.",
    )
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-ticks", type=int, default=10)
    parser.add_argument("--bptt-steps", type=int, default=10)
    parser.add_argument("--eval-max-ticks", type=int, default=16)
    parser.add_argument("--certainty-threshold", type=float, default=0.92)
    parser.add_argument("--min-halt-ticks", type=int, default=2)
    parser.add_argument("--halt-patience", type=int, default=2)
    parser.add_argument("--lr-ctm", type=float, default=2.0e-3)
    parser.add_argument("--lr-backbone", type=float, default=2.5e-4)
    parser.add_argument("--lr-scratch", type=float, default=1.5e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--calib-weight", type=float, default=0.10)
    parser.add_argument("--trace-weight", type=float, default=0.20)
    parser.add_argument("--train-samples", type=int, default=18000)
    parser.add_argument("--val-per-cell", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--max-wall-seconds", type=float, default=660.0)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--nlm-hidden", type=int, default=8)
    parser.add_argument("--n-sync-groups", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Resolve optional M1 warm-start checkpoint
    m1_path: Path | None = None
    if not args.from_scratch:
        cand = args.m1_checkpoint or (ckpt_dir / f"recurrent_seed{args.seed}.pt")
        if cand.exists():
            m1_path = cand
        elif args.m1_checkpoint is not None:
            raise FileNotFoundError(f"Specified --m1-checkpoint not found: {cand}")

    sync_overrides = {
        "history_len": args.history_len,
        "nlm_hidden": args.nlm_hidden,
        "n_sync_groups": args.n_sync_groups,
        "default_train_ticks": args.train_ticks,
        "default_max_ticks": max(24, args.eval_max_ticks),
        "default_certainty_threshold": args.certainty_threshold,
        "default_min_halt_ticks": args.min_halt_ticks,
        "default_halt_patience": args.halt_patience,
    }

    warm_started = False
    if m1_path is not None:
        m1_payload = torch.load(m1_path, map_location="cpu", weights_only=False)
        model = SyncCTMModel.from_m1_checkpoint(m1_payload, map_location="cpu", **sync_overrides)
        warm_started = True
    else:
        cfg = SyncCTMConfig(**sync_overrides)
        model = SyncCTMModel(cfg)

    num_threads = autotune_cpu_threads(
        model,
        explicit_threads=args.num_threads if args.num_threads is not None else _PRE_THREADS,
        bench_ticks=min(8, args.train_ticks),
    )

    mode_str = f"warm_start({m1_path.name})" if warm_started and m1_path else "from_scratch"
    print(
        f"[M2 SyncCTM Train] seed={args.seed} | mode={mode_str} | schema={SCHEMA_VERSION} "
        f"| T_train={args.train_ticks} | tau={args.certainty_threshold:.2f} "
        f"| threads={num_threads} | max_steps={args.max_steps} | wall_cap={args.max_wall_seconds:.0f}s",
        flush=True,
    )

    # Eval-first deterministic zero-leak data split (identical to M0/M1)
    t_data0 = time.perf_counter()
    test_id_samples = generate_canonical_eval_id_samples(
        n_per_cell=EVAL_BENCHMARK_N_PER_CELL,
        base_seed=EVAL_BENCHMARK_SEED,
    )
    test_id_hashes = {s.encoded.canonical_hash for s in test_id_samples}
    val_samples = generate_val_samples(
        n_per_cell=args.val_per_cell,
        exclude_hashes=test_id_hashes,
        base_seed=EVAL_VAL_SEED,
    )
    val_hashes = {s.encoded.canonical_hash for s in val_samples}
    reserved_hashes = test_id_hashes | val_hashes
    train_samples = generate_train_samples(
        total_samples=args.train_samples,
        base_seed=args.seed,
        exclude_hashes=reserved_hashes,
    )
    train_hashes = {s.encoded.canonical_hash for s in train_samples}
    assert len(train_hashes & test_id_hashes) == 0, "Zero-leak violation: train/test overlap!"
    assert len(train_hashes & val_hashes) == 0, "Zero-leak violation: train/val overlap!"
    print(
        f"[Dataset] Generated train={len(train_samples)}, val={len(val_samples)}, "
        f"test_id={len(test_id_samples)} in {time.perf_counter() - t_data0:.2f}s (zero_leak_verified=True)",
        flush=True,
    )

    breakdown = model.parameter_breakdown()
    print(
        f"[Model] SyncCTMModel params={breakdown['total']:,} ({breakdown['total'] / 1e6:.3f}M) "
        f"| breakdown={breakdown}",
        flush=True,
    )

    # Optional external training-only trace probes (strictly outside model.state_dict())
    use_trace = args.trace_weight > 0.0
    trace_probes = ExecutorTraceProbes(model.config.d_model) if use_trace else None

    # Differential LR parameter groups
    ctm_modules = (model.nlm, model.synchrony, model.sync_ctrl, model.sync_readout)
    ctm_param_ids = {id(p) for mod in ctm_modules for p in mod.parameters()}
    ctm_params = [p for p in model.parameters() if id(p) in ctm_param_ids and p.requires_grad]
    backbone_params = [
        p for p in model.parameters() if id(p) not in ctm_param_ids and p.requires_grad
    ]
    probe_params = list(trace_probes.parameters()) if trace_probes is not None else []

    if warm_started:
        param_groups = [
            {"params": ctm_params, "lr": args.lr_ctm, "base_lr": args.lr_ctm},
            {"params": backbone_params, "lr": args.lr_backbone, "base_lr": args.lr_backbone},
        ]
        if probe_params:
            param_groups.append(
                {"params": probe_params, "lr": args.lr_ctm, "base_lr": args.lr_ctm}
            )
    else:
        all_p = backbone_params + ctm_params + probe_params
        param_groups = [{"params": all_p, "lr": args.lr_scratch, "base_lr": args.lr_scratch}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    dataset = TensorGearDataset(train_samples, include_trace=use_trace)
    executor = GearLangExecutor()
    batch_iter = iter_length_bucketed_batches(
        dataset, batch_size=args.batch_size, seed=args.seed
    )

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_step = 0
    step_times_ms: list[float] = []
    history_log: list[dict[str, Any]] = []
    stopped_reason = "max_steps"

    # Baseline check at step 0 if warm-started
    if warm_started:
        v0 = evaluate_sync_ctm(
            model,
            val_samples,
            executor,
            max_ticks=args.eval_max_ticks,
            certainty_threshold=args.certainty_threshold,
            min_halt_ticks=args.min_halt_ticks,
            halt_patience=args.halt_patience,
        )
        print(
            f"[Step    0/{args.max_steps} (init)] val_em={v0['macro_exact_match']*100:.1f}% "
            f"(chain={v0['by_domain']['logic_chain']['exact_match']*100:.1f}%, "
            f"red={v0['by_domain']['logic_reductio']['exact_match']*100:.1f}%, "
            f"code={v0['by_domain']['code_grid_stack']['exact_match']*100:.1f}%) "
            f"| mean_T={v0['mean_ticks']:.2f} "
            f"(d3={v0['by_depth']['3']['mean_ticks']:.1f}, d4={v0['by_depth']['4']['mean_ticks']:.1f}, "
            f"d5={v0['by_depth']['5']['mean_ticks']:.1f})",
            flush=True,
        )

    final_step = 0
    for step in range(1, args.max_steps + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed >= args.max_wall_seconds:
            stopped_reason = "wall_clock_safety_valve"
            print(
                f"[SafetyValve] Reached max_wall_seconds={args.max_wall_seconds:.0f}s "
                f"at step {step - 1}; stopping cleanly.",
                flush=True,
            )
            break

        final_step = step
        t_step0 = time.perf_counter()
        lr_mult = _cosine_lr_mult(step - 1, args.max_steps, args.warmup_steps, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        batch = next(batch_iter)
        model.train()
        if trace_probes is not None:
            trace_probes.train()

        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            max_ticks=args.train_ticks,
            bptt_steps=args.bptt_steps,
            adaptive_halt=False,
            return_aux=True,
            return_hidden_seq=use_trace,
        )

        dom_idx = batch["domain_idx"]
        sample_w = torch.tensor(
            [TASK_LOSS_WEIGHTS[int(i)] for i in dom_idx.tolist()], dtype=torch.float32
        )
        ctm_loss, ctm_stats = compute_ctm_two_point_loss(
            out.aux["logits_all"],
            out.aux["certainties"],
            batch["target_ids"],
            batch["target_mask"],
            sample_weights=sample_w,
            inactive_slot_weight=INACTIVE_SLOT_WEIGHT,
            calib_weight=args.calib_weight,
        )

        total_loss = ctm_loss
        trace_loss_val = 0.0
        if trace_probes is not None and "h_seq_final" in out.aux:
            lc, lt, lcode = trace_probes.compute_trace_losses(out.aux["h_seq_final"], batch)
            t_loss = lc + 0.5 * lt + 0.5 * lcode
            trace_loss_val = float(t_loss.detach().item())
            total_loss = total_loss + float(args.trace_weight) * t_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        all_train_params = list(model.parameters()) + (
            list(trace_probes.parameters()) if trace_probes is not None else []
        )
        torch.nn.utils.clip_grad_norm_(all_train_params, args.grad_clip)
        optimizer.step()

        step_ms = (time.perf_counter() - t_step0) * 1000.0
        step_times_ms.append(step_ms)

        if step == 50:
            mean_ms = float(np.mean(step_times_ms))
            est_min = (mean_ms * args.max_steps) / 60000.0
            print(
                f"[Calib step=50] mean={mean_ms:.1f} ms/step | est_full_run={est_min:.2f} min "
                f"| 2pt_loss={ctm_stats['two_point_loss']:.4f} (t1={ctm_stats['mean_t1']:.2f}, "
                f"t2={ctm_stats['mean_t2']:.2f}) | overconf={ctm_stats['overconf_loss']:.4f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            val_m = evaluate_sync_ctm(
                model,
                val_samples,
                executor,
                max_ticks=args.eval_max_ticks,
                certainty_threshold=args.certainty_threshold,
                min_halt_ticks=args.min_halt_ticks,
                halt_patience=args.halt_patience,
            )
            d3_t = val_m["by_depth"]["3"]["mean_ticks"]
            d5_t = val_m["by_depth"]["5"]["mean_ticks"]
            stretch_bonus = 0.015 * max(0.0, min(2.0, d5_t - d3_t))
            score = val_m["macro_exact_match"] + stretch_bonus
            if score >= best_score:
                best_score = score
                best_step = step
                best_val_metrics = val_m
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            rec = {
                "step": step,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "lr_ctm": optimizer.param_groups[0]["lr"],
                "train_2pt_loss": ctm_stats["two_point_loss"],
                "train_trace_loss": trace_loss_val,
                "mean_t1": ctm_stats["mean_t1"],
                "mean_t2": ctm_stats["mean_t2"],
                "val": val_m,
            }
            history_log.append(rec)
            print(
                f"[Step {step:4d}/{args.max_steps}] lr={optimizer.param_groups[0]['lr']:.2e} "
                f"| 2pt={ctm_stats['two_point_loss']:.4f} (t1={ctm_stats['mean_t1']:.1f}, t2={ctm_stats['mean_t2']:.1f}) "
                f"| val_em={val_m['macro_exact_match']*100:.1f}% "
                f"(chain={val_m['by_domain']['logic_chain']['exact_match']*100:.1f}%, "
                f"red={val_m['by_domain']['logic_reductio']['exact_match']*100:.1f}%, "
                f"code={val_m['by_domain']['code_grid_stack']['exact_match']*100:.1f}%) "
                f"| mean_T={val_m['mean_ticks']:.2f} "
                f"(d3={d3_t:.1f}, d4={val_m['by_depth']['4']['mean_ticks']:.1f}, d5={d5_t:.1f}) "
                f"| halted={val_m['halted_rate']*100:.0f}% | {np.mean(step_times_ms[-50:]):.1f} ms/step "
                f"| t={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    # Safety-valve final eval so late progress is never discarded
    if stopped_reason == "wall_clock_safety_valve" and final_step > best_step:
        val_m = evaluate_sync_ctm(
            model,
            val_samples,
            executor,
            max_ticks=args.eval_max_ticks,
            certainty_threshold=args.certainty_threshold,
            min_halt_ticks=args.min_halt_ticks,
            halt_patience=args.halt_patience,
        )
        d3_t = val_m["by_depth"]["3"]["mean_ticks"]
        d5_t = val_m["by_depth"]["5"]["mean_ticks"]
        score = val_m["macro_exact_match"] + 0.015 * max(0.0, min(2.0, d5_t - d3_t))
        if score >= best_score or best_state is None:
            best_score = score
            best_step = final_step
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[Step {final_step:4d}/{args.max_steps} (final)] val_em={val_m['macro_exact_match']*100:.1f}% "
            f"| mean_T={val_m['mean_ticks']:.2f} (d3={d3_t:.1f}, d5={d5_t:.1f})",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    test_id_metrics = evaluate_sync_ctm(
        model,
        test_id_samples,
        executor,
        max_ticks=args.eval_max_ticks,
        certainty_threshold=args.certainty_threshold,
        min_halt_ticks=args.min_halt_ticks,
        halt_patience=args.halt_patience,
    )
    total_time = time.perf_counter() - t_start
    print(
        f"[Final test_id (adaptive)] macro_em={test_id_metrics['macro_exact_match']*100:.1f}% "
        f"| chain={test_id_metrics['by_domain']['logic_chain']['exact_match']*100:.1f}% "
        f"| reductio={test_id_metrics['by_domain']['logic_reductio']['exact_match']*100:.1f}% "
        f"| code={test_id_metrics['by_domain']['code_grid_stack']['exact_match']*100:.1f}% "
        f"(slot={test_id_metrics['by_domain']['code_grid_stack']['slot_acc']*100:.1f}%) "
        f"| mean_T={test_id_metrics['mean_ticks']:.2f} "
        f"(d3={test_id_metrics['by_depth']['3']['mean_ticks']:.2f}, "
        f"d4={test_id_metrics['by_depth']['4']['mean_ticks']:.2f}, "
        f"d5={test_id_metrics['by_depth']['5']['mean_ticks']:.2f}) "
        f"| syn_err={test_id_metrics['syntax_err_rate']*100:.2f}% "
        f"| ||h||max={test_id_metrics['max_h_norm']:.1f} "
        f"| total_time={total_time:.1f}s ({total_time / 60.0:.2f} min)",
        flush=True,
    )

    ckpt_path = ckpt_dir / f"sync_ctm_seed{args.seed}.pt"
    summary_path = ckpt_dir / f"sync_ctm_seed{args.seed}_summary.json"
    latest_path = ckpt_dir / "sync_ctm_latest.json"
    hashes_path = out_dir / "M2_train_hashes.json"

    train_hashes_sha = _sha256_hashes(train_hashes)
    summary_payload: dict[str, Any] = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "gearlang_schema": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "model_type": "sync_ctm",
        "model_config": model.config.to_dict(),
        "param_count": model.count_parameters(),
        "param_breakdown": breakdown,
        "warm_started_from": str(m1_path) if warm_started and m1_path else None,
        "train_config": {
            "seed": args.seed,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "train_ticks": args.train_ticks,
            "bptt_steps": args.bptt_steps,
            "eval_max_ticks": args.eval_max_ticks,
            "certainty_threshold": args.certainty_threshold,
            "min_halt_ticks": args.min_halt_ticks,
            "halt_patience": args.halt_patience,
            "lr_ctm": args.lr_ctm,
            "lr_backbone": args.lr_backbone,
            "lr_scratch": args.lr_scratch,
            "calib_weight": args.calib_weight,
            "trace_weight": args.trace_weight,
            "train_samples": args.train_samples,
            "num_threads": num_threads,
            "max_wall_seconds": args.max_wall_seconds,
        },
        "dataset_manifest": {
            "train_depths": list(TRAIN_DEPTHS),
            "eval_benchmark_seed": EVAL_BENCHMARK_SEED,
            "eval_val_seed": EVAL_VAL_SEED,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "test_id_count": len(test_id_samples),
            "train_hashes_sha256": train_hashes_sha,
            "val_hashes_sha256": _sha256_hashes(val_hashes),
            "test_id_hashes_sha256": _sha256_hashes(test_id_hashes),
            "zero_leak_verified": True,
        },
        "metrics": {
            "best_step": best_step,
            "final_step": final_step,
            "stopped_reason": stopped_reason,
            "wall_time_sec": round(total_time, 2),
            "mean_step_ms": round(float(np.mean(step_times_ms)) if step_times_ms else 0.0, 2),
            "best_val": best_val_metrics,
            "test_id": test_id_metrics,
        },
        "history": history_log,
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cpu_count": os.cpu_count(),
            "num_threads": num_threads,
            "git_commit": _git_commit_short(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        },
    }

    ckpt_payload = {
        **summary_payload,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(ckpt_payload, ckpt_path)
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_path.write_text(
        json.dumps(
            {
                "checkpoint_path": str(ckpt_path),
                "summary_path": str(summary_path),
                "seed": args.seed,
                "saved_at": summary_payload["environment"]["saved_at"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    hashes_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "train_hashes_sha256": train_hashes_sha,
                "count": len(train_hashes),
                "hashes": sorted(train_hashes),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] checkpoint={ckpt_path}", flush=True)
    print(f"[Saved] summary={summary_path}", flush=True)
    print(f"[Saved] train_hashes={hashes_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
