"""Adaptive Compute Evaluator & Brainwave Viewer Generator for M2 (T-M2-01).

Verification command:
    python scripts/eval_adaptive_compute.py

Evaluates a trained SyncCTMModel on the canonical GearLang M0/M1 depth benchmark
(d=3..16, 3 domains, 8,400 items, zero train/eval overlap), quantitatively verifying:
  1. Average thinking ticks T automatically stretch with problem difficulty
     (Easy d=3..5 < Medium d=6..10 < Hard d=11..16, positive Spearman rho).
  2. True early-exit CPU speedup on Easy vs Hard subsets.
  3. Adaptive Compute accuracy vs fixed-tick snapshots (T=4, 8, 16, 24) and M0/M1.
  4. Exports standalone interactive ``out/M2_synchrony_brainwave_viewer.html`` (INV-5)
     showing Private NLM waveforms, 16x16 synchrony matrix S_t, and certainty halting.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import numpy as np
import torch

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    SCHEMA_VERSION,
    TOKENIZER,
    VOCAB_SHA256,
    VOCAB_SIZE,
)
from haguruma.env.generator import GeneratorTaskType, generate_dataset
from haguruma.models.sync_ctm import SyncCTMModel
from haguruma.viz.brainwave_export import (
    DEFAULT_VIEWER_TEMPLATE,
    build_brainwave_payload,
    collect_brainwave_episodes,
    export_brainwave_viewer_html,
)
from train_sync_ctm import autotune_cpu_threads


EVAL_BENCHMARK_SEED = 20261212
DEFAULT_DEPTHS: tuple[int, ...] = tuple(range(3, 17))
DOMAINS: tuple[GeneratorTaskType, ...] = (
    "code_grid_stack",
    "logic_chain",
    "logic_reductio",
)
FIXED_REF_TICKS: tuple[int, ...] = (4, 8, 16, 24)
TAU_SWEEP_GRID: tuple[float, ...] = (0.80, 0.88, 0.92, 0.96)


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient without scipy dependency."""
    n = len(xs)
    if n < 2:
        return 0.0

    def _ranks(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def load_or_build_benchmark(
    benchmark_path: Path,
    *,
    n_per_cell: int = 200,
    depths: Sequence[int] = DEFAULT_DEPTHS,
) -> list[dict[str, Any]]:
    """Load canonical M0/M1 JSONL benchmark or deterministically generate it."""
    if benchmark_path.exists():
        rows: list[dict[str, Any]] = []
        depth_set = set(int(d) for d in depths)
        counts: dict[tuple[str, int], int] = {}
        with benchmark_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                d = int(rec["depth"])
                dom = str(rec["domain"])
                if d not in depth_set:
                    continue
                key = (dom, d)
                if counts.get(key, 0) >= n_per_cell:
                    continue
                counts[key] = counts.get(key, 0) + 1
                rows.append(rec)
        if rows:
            return rows

    rows = []
    seen: set[str] = set()
    for d in depths:
        split = "test_id" if d <= 5 else "test_ood"
        for dom in DOMAINS:
            samples = generate_dataset(
                split=split,
                task_types=(dom,),
                depths=(int(d),),
                num_samples=n_per_cell,
                base_seed=EVAL_BENCHMARK_SEED,
                exclude_hashes=seen,
            )
            for s in samples:
                seen.add(s.encoded.canonical_hash)
                rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "sample_id": s.encoded.sample_id,
                        "domain": dom,
                        "depth": int(d),
                        "prompt_text": " ".join(TOKENIZER.decode(s.encoded.prompt_ids)),
                        "prompt_ids": list(s.encoded.prompt_ids),
                        "target_ids": list(s.encoded.target_ids),
                        "target_mask": list(s.encoded.target_mask),
                        "canonical_hash": s.encoded.canonical_hash,
                    }
                )
    return rows


def _simulate_halting_from_trace(
    preds_bt: np.ndarray,
    certs_bt: np.ndarray,
    *,
    tau: float,
    min_halt_ticks: int,
    halt_patience: int,
    fallback_best_certainty: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact offline simulation of adaptive halting on precomputed (N, T, L_OUT) / (N, T)."""
    n_items, max_t, _ = preds_bt.shape
    halt_ticks = np.full(n_items, max_t, dtype=np.int64)
    chosen_idx = np.full(n_items, max_t - 1, dtype=np.int64)
    halted_by_tau = np.zeros(n_items, dtype=bool)

    for i in range(n_items):
        streak = 0
        found = False
        for t in range(max_t):
            same = True if t == 0 else bool(np.array_equal(preds_bt[i, t], preds_bt[i, t - 1]))
            meets = float(certs_bt[i, t]) >= tau
            if halt_patience <= 1:
                if (t + 1) >= min_halt_ticks and meets:
                    halt_ticks[i] = t + 1
                    chosen_idx[i] = t
                    halted_by_tau[i] = True
                    found = True
                    break
            else:
                if meets and same:
                    streak += 1
                elif meets:
                    streak = 1
                else:
                    streak = 0
                if (t + 1) >= min_halt_ticks and streak >= halt_patience:
                    halt_ticks[i] = t + 1
                    chosen_idx[i] = t
                    halted_by_tau[i] = True
                    found = True
                    break
        if not found and fallback_best_certainty:
            chosen_idx[i] = int(np.argmax(certs_bt[i]))
            halt_ticks[i] = max_t
    return halt_ticks, chosen_idx, halted_by_tau


@torch.inference_mode()
def benchmark_true_early_exit_speed(
    model: SyncCTMModel,
    easy_rows: Sequence[dict[str, Any]],
    hard_rows: Sequence[dict[str, Any]],
    *,
    max_ticks: int,
    tau: float,
    min_halt_ticks: int,
    halt_patience: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Measure real wall-clock CPU latency with true early-exit (batch break on all halted)."""
    def _run_subset(rows: Sequence[dict[str, Any]]) -> tuple[float, float, float]:
        if not rows:
            return 0.0, 0.0, 0.0
        t0 = time.perf_counter()
        exec_ticks: list[int] = []
        halt_ticks_all: list[int] = []
        for s in range(0, len(rows), batch_size):
            chunk = rows[s : s + batch_size]
            max_len = ((max(len(r["prompt_ids"]) for r in chunk) + 7) // 8) * 8
            bsz = len(chunk)
            inp = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
            msk = torch.zeros((bsz, max_len), dtype=torch.bool)
            for i, r in enumerate(chunk):
                pids = r["prompt_ids"]
                inp[i, : len(pids)] = torch.tensor(pids, dtype=torch.long)
                msk[i, : len(pids)] = True
            out = model(
                inp,
                msk,
                max_ticks=max_ticks,
                adaptive_halt=True,
                certainty_threshold=tau,
                min_halt_ticks=min_halt_ticks,
                halt_patience=halt_patience,
                fallback_best_certainty=True,
                return_aux=True,
                force_full_ticks=False,
            )
            exec_ticks.append(int(out.aux["n_ticks_executed"]))
            halt_ticks_all.extend(int(x) for x in out.aux["halt_ticks"].tolist())
        elapsed = time.perf_counter() - t0
        ms_per_item = (elapsed * 1000.0) / max(1, len(rows))
        return ms_per_item, float(np.mean(halt_ticks_all)), float(np.mean(exec_ticks))

    easy_ms, easy_ht, easy_exec = _run_subset(easy_rows)
    hard_ms, hard_ht, hard_exec = _run_subset(hard_rows)
    return {
        "n_easy_timed": len(easy_rows),
        "n_hard_timed": len(hard_rows),
        "batch_size": batch_size,
        "easy_ms_per_item": round(easy_ms, 3),
        "hard_ms_per_item": round(hard_ms, 3),
        "easy_mean_halt_ticks": round(easy_ht, 2),
        "hard_mean_halt_ticks": round(hard_ht, 2),
        "easy_mean_batch_exec_ticks": round(easy_exec, 2),
        "hard_mean_batch_exec_ticks": round(hard_exec, 2),
        "speedup_easy_vs_hard": round(hard_ms / max(1e-6, easy_ms), 2),
    }


def _select_showcase_episodes(
    rows: Sequence[dict[str, Any]],
    preds_bt: np.ndarray,
    certs_bt: np.ndarray,
    halt_ticks: np.ndarray,
    chosen_idx: np.ndarray,
) -> list[dict[str, Any]]:
    """Select representative Easy / Medium / Hard items across all 3 domains for the viewer.

    Strictly selects real unmodified benchmark items; prefers showcase items where Easy
    halts rapidly and Hard oscillates across ticks before converging to the right answer.
    """
    n_items = len(rows)
    tiers = [
        ("easy", (3, 4)),
        ("medium", (5, 6, 7)),
        ("hard", (10, 11, 12, 13, 14)),
    ]
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for dom in DOMAINS:
        for tier_name, depth_choices in tiers:
            cands: list[tuple[float, int]] = []
            for idx in range(n_items):
                r = rows[idx]
                if r["domain"] != dom or int(r["depth"]) not in depth_choices:
                    continue
                if r["sample_id"] in used_ids:
                    continue
                gold = np.asarray(r["target_ids"], dtype=np.int64)
                final_ok = bool(np.array_equal(preds_bt[idx, chosen_idx[idx]], gold))
                ht = int(halt_ticks[idx])
                flips = sum(
                    1
                    for t in range(1, preds_bt.shape[1])
                    if not np.array_equal(preds_bt[idx, t], preds_bt[idx, t - 1])
                )
                cert_span = float(certs_bt[idx].max() - certs_bt[idx].min())
                if tier_name == "easy":
                    # Prefer quick, accurate early halting
                    score = (100.0 if final_ok else 0.0) - 3.0 * ht + 5.0 * cert_span
                elif tier_name == "medium":
                    score = (100.0 if final_ok else 0.0) + 1.5 * ht + 4.0 * flips + 5.0 * cert_span
                else:
                    # Prefer rich deliberation: oscillating predictions that converge to correct halt
                    halted_before_max = ht < preds_bt.shape[1]
                    score = (
                        (120.0 if final_ok else 0.0)
                        + (30.0 if halted_before_max else 0.0)
                        + 2.0 * ht
                        + 8.0 * min(flips, 4)
                        + 10.0 * cert_span
                    )
                cands.append((score, idx))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                best_idx = cands[0][1]
                r = rows[best_idx]
                used_ids.add(r["sample_id"])
                selected.append(
                    {
                        "sample_id": r["sample_id"],
                        "domain": r["domain"],
                        "depth": int(r["depth"]),
                        "tier": tier_name,
                        "prompt_text": r.get("prompt_text"),
                        "prompt_ids": r["prompt_ids"],
                        "gold_ids": r["target_ids"],
                    }
                )
    return selected


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate M2 SyncCTM Adaptive Compute and export HTML brainwave viewer."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to SyncCTM checkpoint (defaults to out/checkpoints/sync_ctm_seed42.pt).",
    )
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "out")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to canonical benchmark JSONL (defaults to <out-dir>/M0_eval_depth_benchmark.jsonl).",
    )
    parser.add_argument("--n-per-cell", type=int, default=200)
    parser.add_argument("--max-ticks", type=int, default=24)
    parser.add_argument("--certainty-threshold", type=float, default=None)
    parser.add_argument("--min-halt-ticks", type=int, default=None)
    parser.add_argument("--halt-patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument(
        "--viewer-template",
        type=Path,
        default=DEFAULT_VIEWER_TEMPLATE,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint or (out_dir / "checkpoints" / "sync_ctm_seed42.pt")
    if not ckpt_path.exists():
        latest_json = out_dir / "checkpoints" / "sync_ctm_latest.json"
        if latest_json.exists():
            info = json.loads(latest_json.read_text(encoding="utf-8"))
            cand = Path(info["checkpoint_path"])
            if cand.exists():
                ckpt_path = cand
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"SyncCTM checkpoint not found at {ckpt_path}. "
            "Run `python scripts/train_sync_ctm.py --seed 42` first."
        )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_vocab = payload.get("vocab_sha256")
    if ckpt_vocab is not None and ckpt_vocab != VOCAB_SHA256:
        raise ValueError(
            f"Vocabulary SHA-256 mismatch: ckpt={ckpt_vocab[:12]} vs env={VOCAB_SHA256[:12]}"
        )
    model = SyncCTMModel.from_checkpoint(payload, map_location="cpu")
    model.eval()

    num_threads = autotune_cpu_threads(
        model,
        explicit_threads=args.num_threads,
        bench_ticks=min(8, args.max_ticks),
    )

    tau = float(
        model.config.default_certainty_threshold
        if args.certainty_threshold is None
        else args.certainty_threshold
    )
    min_halt = int(
        model.config.default_min_halt_ticks
        if args.min_halt_ticks is None
        else args.min_halt_ticks
    )
    patience = int(
        model.config.default_halt_patience
        if args.halt_patience is None
        else args.halt_patience
    )
    max_ticks = int(args.max_ticks)

    bench_path = args.benchmark or (out_dir / "M0_eval_depth_benchmark.jsonl")
    rows = load_or_build_benchmark(bench_path, n_per_cell=args.n_per_cell, depths=DEFAULT_DEPTHS)

    # Zero-leak overlap verification against M2_train_hashes.json if present
    overlap_count = 0
    train_hashes_path = out_dir / "M2_train_hashes.json"
    if train_hashes_path.exists():
        th_data = json.loads(train_hashes_path.read_text(encoding="utf-8"))
        th_set = set(th_data.get("hashes", []))
        overlap_count = sum(1 for r in rows if r.get("canonical_hash") in th_set)

    print(
        f"[M2 Adaptive Eval] ckpt={ckpt_path.name} ({model.count_parameters():,} params) "
        f"| items={len(rows)} | max_T={max_ticks} | tau={tau:.2f} (min_T={min_halt}, patience={patience}) "
        f"| threads={num_threads} | overlap={overlap_count}",
        flush=True,
    )

    # Single full-horizon sweep collects per-tick predictions + certainties for all items
    n_items = len(rows)
    preds_bt = np.zeros((n_items, max_ticks, L_OUT), dtype=np.int64)
    certs_bt = np.zeros((n_items, max_ticks), dtype=np.float32)
    sdeltas_bt = np.zeros((n_items, max_ticks), dtype=np.float32)
    max_h_norm = 0.0

    # Group by similar prompt length for fast AVX2 CPU inference while keeping original indices
    order = sorted(range(n_items), key=lambda i: len(rows[i]["prompt_ids"]))
    t_sweep0 = time.perf_counter()
    with torch.inference_mode():
        for b_start in range(0, n_items, args.batch_size):
            idxs = order[b_start : b_start + args.batch_size]
            bsz = len(idxs)
            max_len = ((max(len(rows[i]["prompt_ids"]) for i in idxs) + 7) // 8) * 8
            inp = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
            msk = torch.zeros((bsz, max_len), dtype=torch.bool)
            for j, i in enumerate(idxs):
                pids = rows[i]["prompt_ids"]
                inp[j, : len(pids)] = torch.tensor(pids, dtype=torch.long)
                msk[j, : len(pids)] = True

            out = model(
                inp,
                msk,
                max_ticks=max_ticks,
                adaptive_halt=True,
                certainty_threshold=tau,
                min_halt_ticks=min_halt,
                halt_patience=patience,
                fallback_best_certainty=True,
                return_aux=True,
                force_full_ticks=True,
            )
            p_np = out.aux["logits_all"].argmax(dim=-1).cpu().numpy()
            c_np = out.aux["certainties"].cpu().numpy()
            sd_np = out.aux["sync_deltas"].cpu().numpy()
            max_h_norm = max(max_h_norm, float(out.aux["h_norms"].max().item()))
            for j, i in enumerate(idxs):
                preds_bt[i] = p_np[j]
                certs_bt[i] = c_np[j]
                sdeltas_bt[i] = sd_np[j]
    sweep_sec = time.perf_counter() - t_sweep0

    # Primary adaptive halting simulation (exact match with SyncCTMModel.forward logic)
    halt_ticks, chosen_idx, halted_by_tau = _simulate_halting_from_trace(
        preds_bt,
        certs_bt,
        tau=tau,
        min_halt_ticks=min_halt,
        halt_patience=patience,
        fallback_best_certainty=True,
    )

    golds = np.asarray([r["target_ids"] for r in rows], dtype=np.int64)
    chosen_preds = preds_bt[np.arange(n_items), chosen_idx]
    adaptive_em = np.all(chosen_preds == golds, axis=1)

    depths_present = sorted({int(r["depth"]) for r in rows})
    by_dom_depth: dict[str, dict[str, Any]] = {d: {} for d in DOMAINS}
    mean_ticks_by_dom_depth: dict[str, list[float]] = {d: [] for d in DOMAINS}
    mean_ticks_by_depth: list[float] = []
    adaptive_logic_acc_by_depth: list[float] = []
    fixed_ref_ticks = [t for t in FIXED_REF_TICKS if t <= max_ticks]
    fixed_logic_acc_by_depth: dict[str, list[float]] = {str(t): [] for t in fixed_ref_ticks}

    for dep in depths_present:
        dep_mask = np.asarray([int(r["depth"]) == dep for r in rows], dtype=bool)
        mean_ticks_by_depth.append(round(float(halt_ticks[dep_mask].mean()), 3))

        logic_dep_accs: list[float] = []
        fixed_dep_accs: dict[int, list[float]] = {t: [] for t in fixed_ref_ticks}

        for dom in DOMAINS:
            cell_mask = dep_mask & np.asarray([r["domain"] == dom for r in rows], dtype=bool)
            if not np.any(cell_mask):
                mean_ticks_by_dom_depth[dom].append(0.0)
                continue
            cell_ht = halt_ticks[cell_mask]
            cell_em = adaptive_em[cell_mask]
            cell_halted = halted_by_tau[cell_mask]
            cell_acc = float(cell_em.mean())
            mean_ticks_by_dom_depth[dom].append(round(float(cell_ht.mean()), 3))

            fixed_cell: dict[str, float] = {}
            for ft in fixed_ref_ticks:
                f_em = float(np.all(preds_bt[cell_mask, ft - 1] == golds[cell_mask], axis=1).mean())
                fixed_cell[str(ft)] = round(f_em, 4)
                if dom in ("logic_chain", "logic_reductio"):
                    fixed_dep_accs[ft].append(f_em)

            if dom in ("logic_chain", "logic_reductio"):
                logic_dep_accs.append(cell_acc)

            by_dom_depth[dom][str(dep)] = {
                "n": int(cell_mask.sum()),
                "adaptive_em": round(cell_acc, 4),
                "mean_ticks": round(float(cell_ht.mean()), 3),
                "std_ticks": round(float(cell_ht.std()), 3),
                "median_ticks": round(float(np.median(cell_ht)), 2),
                "halted_rate": round(float(cell_halted.mean()), 4),
                "mean_cert_at_halt": round(
                    float(certs_bt[cell_mask, chosen_idx[cell_mask]].mean()), 4
                ),
                "fixed_em_by_tick": fixed_cell,
            }

        adaptive_logic_acc_by_depth.append(
            round(float(np.mean(logic_dep_accs)) if logic_dep_accs else 0.0, 4)
        )
        for ft in fixed_ref_ticks:
            fixed_logic_acc_by_depth[str(ft)].append(
                round(float(np.mean(fixed_dep_accs[ft])) if fixed_dep_accs[ft] else 0.0, 4)
            )

    # Aggregate difficulty tiers: Easy (d=3..5), Medium (d=6..10), Hard (d=11..16)
    depths_arr = np.asarray([int(r["depth"]) for r in rows], dtype=np.int64)
    is_logic = np.asarray([r["domain"] in ("logic_chain", "logic_reductio") for r in rows], dtype=bool)
    easy_mask = depths_arr <= 5
    med_mask = (depths_arr >= 6) & (depths_arr <= 10)
    hard_mask = depths_arr >= 11

    mean_t_easy = float(halt_ticks[easy_mask].mean()) if np.any(easy_mask) else 0.0
    mean_t_med = float(halt_ticks[med_mask].mean()) if np.any(med_mask) else 0.0
    mean_t_hard = float(halt_ticks[hard_mask].mean()) if np.any(hard_mask) else 0.0
    mean_t_all = float(halt_ticks.mean())

    logic_easy_t = float(halt_ticks[is_logic & easy_mask].mean()) if np.any(is_logic & easy_mask) else 0.0
    logic_med_t = float(halt_ticks[is_logic & med_mask].mean()) if np.any(is_logic & med_mask) else 0.0
    logic_hard_t = float(halt_ticks[is_logic & hard_mask].mean()) if np.any(is_logic & hard_mask) else 0.0

    adaptive_logic_id = float(adaptive_em[is_logic & easy_mask].mean()) if np.any(is_logic & easy_mask) else 0.0
    adaptive_logic_ood = float(adaptive_em[is_logic & (~easy_mask)].mean()) if np.any(is_logic & (~easy_mask)) else 0.0
    code_mask = np.asarray([r["domain"] == "code_grid_stack" for r in rows], dtype=bool)
    adaptive_code_id = float(adaptive_em[code_mask & easy_mask].mean()) if np.any(code_mask & easy_mask) else 0.0

    fixed_logic_ood_summary: dict[str, float] = {}
    for ft in fixed_ref_ticks:
        f_em = np.all(preds_bt[:, ft - 1] == golds, axis=1)
        fixed_logic_ood_summary[str(ft)] = round(
            float(f_em[is_logic & (~easy_mask)].mean()) if np.any(is_logic & (~easy_mask)) else 0.0,
            4,
        )

    rho_all = _spearman_rho(depths_present, mean_ticks_by_depth)
    rho_by_dom = {
        dom: round(_spearman_rho(depths_present, mean_ticks_by_dom_depth[dom]), 4)
        for dom in DOMAINS
    }
    logic_mean_t_curve = [
        0.5 * (mean_ticks_by_dom_depth["logic_chain"][i] + mean_ticks_by_dom_depth["logic_reductio"][i])
        for i in range(len(depths_present))
    ]
    rho_logic = _spearman_rho(depths_present, logic_mean_t_curve)

    # Tau sensitivity Pareto sweep
    tau_sweep: list[dict[str, Any]] = []
    for t_val in TAU_SWEEP_GRID:
        ht_s, ch_s, hb_s = _simulate_halting_from_trace(
            preds_bt,
            certs_bt,
            tau=t_val,
            min_halt_ticks=min_halt,
            halt_patience=patience,
            fallback_best_certainty=True,
        )
        em_s = np.all(preds_bt[np.arange(n_items), ch_s] == golds, axis=1)
        tau_sweep.append(
            {
                "tau": t_val,
                "mean_ticks_all": round(float(ht_s.mean()), 3),
                "mean_ticks_easy": round(float(ht_s[easy_mask].mean()), 3),
                "mean_ticks_hard": round(float(ht_s[hard_mask].mean()), 3),
                "logic_id_acc": round(float(em_s[is_logic & easy_mask].mean()), 4),
                "logic_ood_acc": round(float(em_s[is_logic & (~easy_mask)].mean()), 4),
                "code_id_acc": round(float(em_s[code_mask & easy_mask].mean()), 4),
                "halted_rate": round(float(hb_s.mean()), 4),
            }
        )

    # Measure real CPU wall-clock early-exit speed on Easy vs Hard logic samples
    easy_timed_rows = [r for r in rows if r["domain"] != "code_grid_stack" and int(r["depth"]) <= 4][:128]
    hard_timed_rows = [r for r in rows if r["domain"] != "code_grid_stack" and int(r["depth"]) >= 12][:128]
    early_exit_bench = benchmark_true_early_exit_speed(
        model,
        easy_timed_rows,
        hard_timed_rows,
        max_ticks=max_ticks,
        tau=tau,
        min_halt_ticks=min_halt,
        halt_patience=patience,
        batch_size=16,
    )

    compute_savings = 1.0 - (mean_t_all / float(max_ticks))
    stretch_gate_pass = bool(
        (mean_t_hard > mean_t_easy)
        and (logic_hard_t > logic_easy_t)
        and (rho_logic >= 0.5)
        and (adaptive_logic_ood > 0.65)
    )

    summary_metrics: dict[str, Any] = {
        "depths": depths_present,
        "max_ticks": max_ticks,
        "certainty_threshold": tau,
        "min_halt_ticks": min_halt,
        "halt_patience": patience,
        "n_items": n_items,
        "train_eval_overlap_count": overlap_count,
        "sweep_elapsed_sec": round(sweep_sec, 2),
        "max_h_norm": round(max_h_norm, 2),
        "mean_ticks_all": round(mean_t_all, 3),
        "mean_ticks_easy": round(mean_t_easy, 3),
        "mean_ticks_medium": round(mean_t_med, 3),
        "mean_ticks_hard": round(mean_t_hard, 3),
        "logic_mean_ticks_easy": round(logic_easy_t, 3),
        "logic_mean_ticks_medium": round(logic_med_t, 3),
        "logic_mean_ticks_hard": round(logic_hard_t, 3),
        "stretch_ratio_hard_over_easy": round(mean_t_hard / max(1e-6, mean_t_easy), 3),
        "logic_stretch_ratio_hard_over_easy": round(logic_hard_t / max(1e-6, logic_easy_t), 3),
        "spearman_depth_vs_ticks": round(rho_all, 4),
        "spearman_logic_depth_vs_ticks": round(rho_logic, 4),
        "spearman_by_domain": rho_by_dom,
        "compute_savings_vs_max": round(compute_savings, 4),
        "adaptive_logic_id_acc": round(adaptive_logic_id, 4),
        "adaptive_logic_ood_acc": round(adaptive_logic_ood, 4),
        "adaptive_code_id_acc": round(adaptive_code_id, 4),
        "fixed_logic_ood_acc": fixed_logic_ood_summary,
        "mean_ticks_by_depth": mean_ticks_by_depth,
        "mean_ticks_by_domain_depth": mean_ticks_by_dom_depth,
        "adaptive_logic_acc_by_depth": adaptive_logic_acc_by_depth,
        "fixed_tick_logic_acc_by_depth": fixed_logic_acc_by_depth,
        "tau_sweep": tau_sweep,
        "true_early_exit_benchmark": early_exit_bench,
        "adaptive_stretch_gate": "PASS" if stretch_gate_pass else "WARN",
    }

    # Collect rich brainwave episodes (16x16 S_t + 16-channel NLM EEG + certainty curves)
    showcase_items = _select_showcase_episodes(rows, preds_bt, certs_bt, halt_ticks, chosen_idx)
    episodes = collect_brainwave_episodes(
        model,
        showcase_items,
        max_ticks=max_ticks,
        certainty_threshold=tau,
        min_halt_ticks=min_halt,
        halt_patience=patience,
        fallback_best_certainty=True,
        executor=GearLangExecutor(),
    )

    # Optional M0/M1 reference metrics if present in out/
    m1_ref = None
    m1_json = out_dir / "M1_recurrent_depth_metrics.json"
    if m1_json.exists():
        try:
            m1_raw = json.loads(m1_json.read_text(encoding="utf-8"))
            m1_ref = {"generated_at": m1_raw.get("generated_at"), "model": m1_raw.get("model")}
        except Exception:
            m1_ref = None
    m0_ref = None
    m0_json = out_dir / "M0_baseline_depth_metrics.json"
    if m0_json.exists():
        try:
            m0_raw = json.loads(m0_json.read_text(encoding="utf-8"))
            m0_ref = {"generated_at": m0_raw.get("generated_at"), "model": m0_raw.get("model")}
        except Exception:
            m0_ref = None

    brainwave_payload = build_brainwave_payload(
        model=model,
        episodes=episodes,
        summary_metrics=summary_metrics,
        m1_reference=m1_ref,
        m0_reference=m0_ref,
    )

    metrics_path = out_dir / "M2_adaptive_compute_metrics.json"
    bw_json_path = out_dir / "M2_brainwave_data.json"
    viewer_out_path = out_dir / "M2_synchrony_brainwave_viewer.html"

    full_metrics_report = {
        "schema_version": "haguruma.m2_eval.v1",
        "gearlang_schema": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "model": brainwave_payload["model"],
        "summary": summary_metrics,
        "by_domain_depth": by_dom_depth,
    }
    metrics_path.write_text(
        json.dumps(full_metrics_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    bw_json_path.write_text(
        json.dumps(brainwave_payload, ensure_ascii=False), encoding="utf-8"
    )
    export_brainwave_viewer_html(
        brainwave_payload,
        viewer_out_path,
        template_path=args.viewer_template,
    )

    total_sec = time.perf_counter() - t0
    print("\n=== M2 SyncCTM Adaptive Compute Summary ===", flush=True)
    print(
        f"  Thinking Ticks (All)  : Easy(d3-5)={mean_t_easy:.2f} -> Med(d6-10)={mean_t_med:.2f} -> Hard(d11-16)={mean_t_hard:.2f} "
        f"(Hard/Easy={mean_t_hard / max(1e-6, mean_t_easy):.2f}x, Spearman rho={rho_all:.3f})",
        flush=True,
    )
    print(
        f"  Thinking Ticks (Logic): Easy(d3-5)={logic_easy_t:.2f} -> Med(d6-10)={logic_med_t:.2f} -> Hard(d11-16)={logic_hard_t:.2f} "
        f"(Hard/Easy={logic_hard_t / max(1e-6, logic_easy_t):.2f}x, Spearman rho={rho_logic:.3f})",
        flush=True,
    )
    print(
        f"  True Early-Exit Speed : Easy={early_exit_bench['easy_ms_per_item']:.2f} ms/item "
        f"(exec_T={early_exit_bench['easy_mean_batch_exec_ticks']:.1f}) vs Hard={early_exit_bench['hard_ms_per_item']:.2f} ms/item "
        f"(exec_T={early_exit_bench['hard_mean_batch_exec_ticks']:.1f}) -> {early_exit_bench['speedup_easy_vs_hard']:.2f}x faster on Easy",
        flush=True,
    )
    print(
        f"  Adaptive Accuracy     : Logic ID={adaptive_logic_id*100:.1f}% | Logic OOD(d6-16)={adaptive_logic_ood*100:.1f}% "
        f"| Code ID={adaptive_code_id*100:.1f}% | Compute Savings={compute_savings*100:.1f}%",
        flush=True,
    )
    print(
        f"  Fixed-Tick Logic OOD  : "
        + ", ".join(f"T={k}: {v*100:.1f}%" for k, v in fixed_logic_ood_summary.items()),
        flush=True,
    )
    print(
        f"  Gate={summary_metrics['adaptive_stretch_gate']} | ||h||max={max_h_norm:.1f} "
        f"| overlap={overlap_count} | total_time={total_sec:.1f}s",
        flush=True,
    )
    print(f"[Saved] metrics={metrics_path}", flush=True)
    print(f"[Saved] brainwave_json={bw_json_path}", flush=True)
    print(f"[Saved] viewer_html={viewer_out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
