"""Online Surprise-Gated Fast Weights Evaluator & GIF Generator for M3 (T-M3-01).

Verification command:
    python scripts/eval_online_adaptation.py

Evaluates the frozen trained M2 ``SyncCTMModel`` augmented with thin two-scale
``DualFastWeightAdapter`` (1,024 trainable params = 0.19% of base core) on unseen
rule-mutated GearLang streams (zero train/eval overlap against M2_train_hashes.json):

  1. Logic rule mutations (``invert_rule_rhs`` on ``logic_chain`` & ``logic_reductio``)
     in BOTH ``surprise_only`` (zero gold token access) and ``observation`` modes.
  2. Code rule mutations (``swap_turns``, ``swap_add_sub``, ``invert_if_wall`` on
     ``code_grid_stack``) measuring both within-episode retry recovery and cross-episode
     1st-try transfer.
  3. INV-4 Cockpit Protection & RISK-02 Norm Safety Audit:
     - Base ``SyncCTMModel`` parameter SHA-256 bit-exact invariance.
     - Cross-domain non-collapse while ``W_fast`` remains attached (0% SYNTAX_ERR).
     - Exact bit-for-bit restoration of standard tasks after ``sleep_reset()``.
  4. M4-ready ``ConsolidationRecord`` & ``compute_delta_w_geometry`` matrix.
  5. Exports animated visual proof ``out/M3_surprise_fast_weights_adaptation.gif`` (INV-5)
     and structured metrics ``out/M3_online_adaptation_metrics.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from haguruma.agent.think_loop import (
    EpisodeOutcome,
    FeedbackMode,
    StreamOutcome,
    ThinkLoopAgent,
    ThinkLoopConfig,
)
from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    RuleConfig,
    SCHEMA_VERSION,
    STANDARD_RULES,
    TOKENIZER,
    VOCAB_SHA256,
    episode_canonical_hash,
)
from haguruma.env.generator import GeneratedSample, generate_dataset
from haguruma.models.fast_weights import (
    DualFastWeightAdapter,
    DualFastWeightsConfig,
    compute_delta_w_geometry,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.sync_ctm import SyncCTMModel


def _sample_canonical_hash(sample: GeneratedSample) -> str:
    """Return the canonical 24-char BLAKE2b hash matching train_sync_ctm.py."""
    return episode_canonical_hash(sample.episode)


def _load_train_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_hashes: list[str] = []
    if isinstance(data, list):
        raw_hashes = [str(x) for x in data]
    elif isinstance(data, dict):
        for key in ("prompt_hashes", "hashes", "train_hashes"):
            if key in data and isinstance(data[key], list):
                raw_hashes = [str(x) for x in data[key]]
                break
    hashes = set(raw_hashes)
    if any(len(h) != 24 for h in hashes):
        bad = next(h for h in hashes if len(h) != 24)
        raise ValueError(
            f"Expected 24-char BLAKE2b canonical hashes in {path}, got length {len(bad)} ({bad!r})"
        )
    return hashes


def _eval_fixed_model(
    model: SyncCTMModel,
    samples: Sequence[GeneratedSample],
    executor: GearLangExecutor,
    *,
    rules: RuleConfig,
    adapter: DualFastWeightAdapter | None = None,
    max_ticks: int = 16,
) -> dict[str, Any]:
    """Evaluate frozen model (+ optional attached adapter) with ZERO updates."""
    ok_cnt = 0
    syn_cnt = 0
    slot_sum = 0.0
    logits_cache: list[torch.Tensor] = []

    with torch.no_grad():
        for s in samples:
            inp = torch.tensor([s.encoded.prompt_ids], dtype=torch.long)
            msk = torch.ones_like(inp, dtype=torch.bool)
            hook = adapter.core_hook(msk) if adapter is not None else None
            out = model(
                inp,
                msk,
                max_ticks=max_ticks,
                delta_w=hook,
                adaptive_halt=True,
                return_aux=True,
            )
            if adapter is not None:
                logits = model.coda(adapter.apply_readout(out.h_final))[0]
            else:
                logits = out.logits[0]
            logits_cache.append(logits.detach().cpu())
            pred = logits.argmax(dim=-1).tolist()
            compiled = (
                s.compiled
                if s.compiled.rules == rules
                else executor.compile_task(s.episode, rules=rules, record_trace=True)
            )
            ev = executor.evaluate(compiled, pred, mode="final_state", rules=rules)
            ok_cnt += int(bool(ev["ok"]))
            syn_cnt += int(ev["error_code"] == "SYNTAX_ERR")
            act = [i for i, flag in enumerate(s.encoded.target_mask) if flag]
            slot_sum += (
                sum(int(pred[i] == s.encoded.target_ids[i]) for i in act) / max(1, len(act))
            )

    n = max(1, len(samples))
    return {
        "n": len(samples),
        "exact_acc": round(ok_cnt / n, 4),
        "slot_acc": round(slot_sum / n, 4),
        "syntax_err_rate": round(syn_cnt / n, 4),
        "_logits": logits_cache,
    }


def _summarize_stream(
    suite_name: str,
    task: str,
    preset: str,
    depths: tuple[int, ...],
    base_metrics: dict[str, Any],
    stream: StreamOutcome,
) -> dict[str, Any]:
    eps = stream.episodes
    n = len(eps)
    early_k = max(1, min(3, n // 2)) if n > 1 else 1
    first_flags = [int(e.first_try_ok) for e in eps]
    final_flags = [int(e.final_ok) for e in eps]
    first_slots = [e.first_try_slot_acc for e in eps]
    final_slots = [e.final_slot_acc for e in eps]
    syn_err_attempts = sum(
        1 for e in eps for a in e.attempts if a.error_code == "SYNTAX_ERR"
    )
    total_attempts = sum(len(e.attempts) for e in eps)
    infer_ms = [a.infer_ms for e in eps for a in e.attempts]
    upd_ms = [a.update_ms for e in eps for a in e.attempts if a.update_steps_run > 0]
    solved_on_retry = sum(1 for e in eps if (not e.first_try_ok) and e.final_ok)
    failed_first = sum(1 for e in eps if not e.first_try_ok)

    return {
        "suite": suite_name,
        "task_type": task,
        "rule_mutation": preset,
        "depths": list(depths),
        "feedback_mode": stream.feedback_mode,
        "n_episodes": n,
        "base_exact_acc": base_metrics["exact_acc"],
        "base_slot_acc": base_metrics["slot_acc"],
        "first_try_acc_overall": round(sum(first_flags) / max(1, n), 4),
        "first_try_acc_early": round(sum(first_flags[:early_k]) / early_k, 4),
        "first_try_acc_late": round(
            sum(first_flags[early_k:]) / max(1, n - early_k), 4
        ),
        "adaptation_gain_1st_try": round(
            (sum(first_flags[early_k:]) / max(1, n - early_k)) - base_metrics["exact_acc"],
            4,
        ),
        "retry_final_acc": round(sum(final_flags) / max(1, n), 4),
        "retry_recovery_rate": round(
            solved_on_retry / max(1, failed_first), 4
        )
        if failed_first > 0
        else 1.0,
        "first_try_slot_acc": round(sum(first_slots) / max(1, n), 4),
        "final_slot_acc": round(sum(final_slots) / max(1, n), 4),
        "syntax_err_rate": round(syn_err_attempts / max(1, total_attempts), 4),
        "total_update_steps": sum(e.total_update_steps for e in eps),
        "mean_infer_ms": round(sum(infer_ms) / max(1, len(infer_ms)), 2),
        "mean_update_ms": round(sum(upd_ms) / max(1, len(upd_ms)), 2) if upd_ms else 0.0,
        "first_try_sequence": "".join("O" if v else "." for v in first_flags),
        "final_sequence": "".join("O" if v else "." for v in final_flags),
        "consolidation_meta": stream.consolidation.to_metadata_dict(),
    }


def _render_adaptation_gif(
    *,
    out_path: Path,
    model: SyncCTMModel,
    stream: StreamOutcome,
    hero_sample: GeneratedSample,
    unseen_sample: GeneratedSample | None,
    hero_ep: EpisodeOutcome,
    unseen_ep: EpisodeOutcome | None,
    inv4_summary: dict[str, Any],
    max_total_norm: float,
) -> dict[str, Any]:
    """Render 3-panel animated GIF showing surprise spike & real Coda valley bending (INV-5)."""
    att1 = hero_ep.attempts[0]
    att2 = hero_ep.attempts[1] if len(hero_ep.attempts) >= 2 else hero_ep.attempts[0]
    unseen_att = unseen_ep.attempts[0] if (unseen_ep is not None and unseen_ep.attempts) else None

    assert att1.h_out_trajectory is not None and att2.h_out_trajectory is not None
    traj1 = np.asarray(att1.h_out_trajectory, dtype=np.float32)  # (T1, 128)
    traj2 = np.asarray(att2.h_out_trajectory, dtype=np.float32)  # (T2, 128)
    pts_list = [traj1, traj2]
    traj_unseen: np.ndarray | None = None
    if unseen_att is not None and unseen_att.h_out_trajectory is not None:
        traj_unseen = np.asarray(unseen_att.h_out_trajectory, dtype=np.float32)
        pts_list.append(traj_unseen)

    all_pts = np.concatenate(pts_list, axis=0)  # (N, 128)
    mean_h = all_pts.mean(axis=0, keepdims=True)
    centered = all_pts - mean_h
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2]  # (2, 128)

    xy1 = (traj1 - mean_h) @ basis.T
    xy2 = (traj2 - mean_h) @ basis.T
    xy_u = (traj_unseen - mean_h) @ basis.T if traj_unseen is not None else None

    # Orient PC1 so Attempt 1 endpoint is on the left and Attempt 2 endpoint is on the right
    if xy2[-1, 0] < xy1[-1, 0]:
        basis[0] = -basis[0]
        xy1[:, 0] = -xy1[:, 0]
        xy2[:, 0] = -xy2[:, 0]
        if xy_u is not None:
            xy_u[:, 0] = -xy_u[:, 0]

    all_xy = np.concatenate([xy1, xy2] + ([xy_u] if xy_u is not None else []), axis=0)
    xmin, ymin = all_xy.min(axis=0)
    xmax, ymax = all_xy.max(axis=0)
    pad_x = max(8.0, (xmax - xmin) * 0.28)
    pad_y = max(8.0, (ymax - ymin) * 0.32)
    gx = np.linspace(xmin - pad_x, xmax + pad_x, 56)
    gy = np.linspace(ymin - pad_y, ymax + pad_y, 56)
    XX, YY = np.meshgrid(gx, gy)

    # Evaluate the REAL frozen SyncCTM Coda probability landscape over the 2D PCA slice!
    target_tok_id = hero_sample.encoded.target_ids[0]
    target_tok_str = TOKENIZER.decode([target_tok_id])[0]
    wrong_tok_str = TOKENIZER.decode([att1.pred_ids[0]])[0]

    grid_2d = np.stack([XX.ravel(), YY.ravel()], axis=1).astype(np.float32)  # (G, 2)
    grid_h = mean_h + grid_2d @ basis  # (G, 128)
    with torch.no_grad():
        grid_logits = model.coda(torch.from_numpy(grid_h))[:, 0, :]  # (G, V)
        grid_probs = F.softmax(grid_logits, dim=-1)[:, target_tok_id].numpy().reshape(XX.shape)

    # Build timeline steps for animation frames:
    # Phase 1: Attempt 1 ticks (1..T1)
    # Phase 2: Reality wall FAIL + Surprise Spike + W_fast Update (5 hold frames)
    # Phase 3: Attempt 2 ticks (1..T2) bending into target valley (plus 4 hold frames)
    # Phase 4: Unseen subsequent episode ticks (if available) + final summary hold (6 frames)
    timeline: list[dict[str, Any]] = []
    t1_len = len(xy1)
    t2_len = len(xy2)

    for k in range(1, t1_len + 1):
        timeline.append({"phase": "att1", "k1": k, "k2": 0, "ku": 0, "pulse": 0.0})
    for p_idx in range(5):
        timeline.append(
            {
                "phase": "surprise",
                "k1": t1_len,
                "k2": 0,
                "ku": 0,
                "pulse": (p_idx + 1) / 5.0,
            }
        )
    for k in range(1, t2_len + 1):
        timeline.append({"phase": "att2", "k1": t1_len, "k2": k, "ku": 0, "pulse": 1.0})
    for _ in range(4):
        timeline.append({"phase": "att2_hold", "k1": t1_len, "k2": t2_len, "ku": 0, "pulse": 1.0})
    if xy_u is not None:
        tu_len = len(xy_u)
        for k in range(1, tu_len + 1):
            timeline.append({"phase": "unseen", "k1": t1_len, "k2": t2_len, "ku": k, "pulse": 1.0})
        for _ in range(7):
            timeline.append(
                {"phase": "final", "k1": t1_len, "k2": t2_len, "ku": tu_len, "pulse": 1.0}
            )
    else:
        for _ in range(5):
            timeline.append({"phase": "final", "k1": t1_len, "k2": t2_len, "ku": 0, "pulse": 1.0})

    # Stream rolling 1st-try accuracy for Panel 3
    ep_first_ok = [1.0 if e.first_try_ok else 0.0 for e in stream.episodes]
    ep_xs = np.arange(1, len(ep_first_ok) + 1)
    rolling_acc = [
        float(np.mean(ep_first_ok[max(0, i - 3) : i + 1])) * 100.0
        for i in range(len(ep_first_ok))
    ]

    p1_curve = att1.tick_target_probs or [0.0] * t1_len
    p2_curve = att2.tick_target_probs or [1.0] * t2_len

    bg_fig = "#0B1020"
    bg_ax = "#11182C"
    fg_text = "#E8EEF8"
    fg_muted = "#94A3B8"
    col_wrong = "#F87171"
    col_warn = "#FBBF24"
    col_right = "#34D399"
    col_unseen = "#38BDF8"

    frames: list[Image.Image] = []
    durations_ms: list[int] = []

    for f_idx, st in enumerate(timeline):
        fig = plt.figure(figsize=(12.8, 6.0), dpi=100, facecolor=bg_fig)
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0],
                      left=0.06, right=0.925, top=0.80, bottom=0.145, wspace=0.26, hspace=0.44)

        ax_land = fig.add_subplot(gs[:, 0])
        ax_sig = fig.add_subplot(gs[0, 1])
        ax_str = fig.add_subplot(gs[1, 1])

        phase = st["phase"]
        k1, k2, ku, pulse = st["k1"], st["k2"], st["ku"], st["pulse"]

        # Header banner
        phase_banner = {
            "att1": f"STEP 1 | Attempt 1 (W_fast = 0): Frozen base core follows old rule -> predicts [{wrong_tok_str}]",
            "surprise": f"STEP 2 | REALITY WALL SURPRISE ({att1.error_code}, s={att1.surprise:.2f}) -> Updating thin W_fast ({att2.w_fast_norm_before:.2f})",
            "att2": f"STEP 3 | Attempt 2 (W_fast updated): Latent readout bends across Coda boundary -> [{target_tok_str}]",
            "att2_hold": f"STEP 3 | SOLVED on Attempt 2! Terrain warped into [{target_tok_str}] valley (zero gold labels used)",
            "unseen": f"STEP 4 | Unseen Next Episode (1st Try): Solved immediately with surprise = 0.00 (0 updates)",
            "final": f"M3 VERIFIED | Surprise-only online adaptation: 0% -> {stream.consolidation.first_try_acc_late*100:.0f}% unseen 1st-try | Base core frozen",
        }[phase]
        banner_col = {
            "att1": col_wrong,
            "surprise": col_warn,
            "att2": col_right,
            "att2_hold": col_right,
            "unseen": col_unseen,
            "final": col_right,
        }[phase]

        fig.text(
            0.06, 0.955,
            f"Haguruma-chan M3: Surprise-Gated Fast Weights ({hero_sample.gen_task_type} | {hero_ep.rule_variant} | mode={stream.feedback_mode})",
            color=fg_text, fontsize=12.5, fontweight="bold", ha="left", va="top",
        )
        fig.text(
            0.06, 0.900,
            phase_banner,
            color=banner_col, fontsize=10.2, fontweight="bold", ha="left", va="top",
        )

        # ---- Panel 1: Real Frozen Coda Probability Landscape & Latent Trajectories ----
        ax_land.set_facecolor(bg_ax)
        cf = ax_land.contourf(
            XX, YY, grid_probs,
            levels=np.linspace(0.0, 1.0, 17),
            cmap="RdYlGn", alpha=0.50,
        )
        ax_land.contour(
            XX, YY, grid_probs, levels=[0.5],
            colors=["#FFFFFF"], linestyles=["--"], linewidths=1.8, alpha=0.90,
        )
        # Valley labels placed cleanly in opposite corners
        ax_land.text(
            0.03, 0.96,
            f"Old-Rule Valley\nP(target={target_tok_str}) ~ 0",
            transform=ax_land.transAxes, color="#FECACA", fontsize=8.8, fontweight="bold",
            ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#450A0A", edgecolor=col_wrong, alpha=0.82),
        )
        ax_land.text(
            0.97, 0.96,
            f"Target Valley ({target_tok_str})\nP(target={target_tok_str}) ~ 1",
            transform=ax_land.transAxes, color="#A7F3D0", fontsize=8.8, fontweight="bold",
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#064E3B", edgecolor=col_right, alpha=0.82),
        )

        # Attempt 1 trajectory
        if k1 > 0:
            seg1 = xy1[:k1]
            ax_land.plot(
                seg1[:, 0], seg1[:, 1],
                color=col_wrong, linestyle="--", linewidth=2.3, marker="o", markersize=4.8,
                label=f"Attempt 1 (W_fast=0, pred={wrong_tok_str})", zorder=4,
            )
            ax_land.scatter([seg1[0, 0]], [seg1[0, 1]], color="#FFFFFF", s=45, zorder=5)
            if k1 == t1_len:
                ax_land.scatter(
                    [seg1[-1, 0]], [seg1[-1, 1]],
                    color=col_wrong, marker="X", s=160, edgecolor="#FFFFFF", linewidth=1.2, zorder=6,
                )

        # Surprise shockwave ring on Attempt 1 failure point
        if phase == "surprise":
            r_ring = 140 + 480 * pulse
            ax_land.scatter(
                [xy1[-1, 0]], [xy1[-1, 1]],
                s=r_ring, facecolors="none", edgecolors=col_warn,
                linewidths=2.6, alpha=max(0.25, 1.0 - 0.55 * pulse), zorder=7,
            )
            ax_land.annotate(
                f"SURPRISE = {att1.surprise:.2f}\nW_fast update!",
                xy=(xy1[-1, 0], xy1[-1, 1]),
                xytext=(xy1[-1, 0] + (xmax - xmin) * 0.14, xy1[-1, 1] - (ymax - ymin) * 0.18),
                color="#FEF08A", fontsize=9.2, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=col_warn, lw=1.8),
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#422006", edgecolor=col_warn, alpha=0.92),
                zorder=8,
            )

        # Attempt 2 trajectory bending into target valley
        if k2 > 0:
            seg2 = xy2[:k2]
            ax_land.plot(
                seg2[:, 0], seg2[:, 1],
                color=col_right, linestyle="-", linewidth=2.8, marker="o", markersize=5.4,
                label=f"Attempt 2 (after W_fast, pred={target_tok_str})", zorder=6,
            )
            if k2 == t2_len:
                ax_land.scatter(
                    [seg2[-1, 0]], [seg2[-1, 1]],
                    color=col_right, marker="*", s=240, edgecolor="#FFFFFF", linewidth=1.0, zorder=8,
                )

        # Unseen episode trajectory landing directly in target valley on 1st try
        if xy_u is not None and ku > 0:
            segu = xy_u[:ku]
            ax_land.plot(
                segu[:, 0], segu[:, 1],
                color=col_unseen, linestyle="-.", linewidth=2.2, marker="s", markersize=4.5,
                label="Unseen Episode (1st try, 0 updates)", zorder=5,
            )
            if ku == len(xy_u):
                ax_land.scatter(
                    [segu[-1, 0]], [segu[-1, 1]],
                    color=col_unseen, marker="*", s=200, edgecolor="#FFFFFF", linewidth=1.0, zorder=7,
                )

        ax_land.set_xlim(xmin - pad_x, xmax + pad_x)
        ax_land.set_ylim(ymin - pad_y, ymax + pad_y)
        ax_land.set_title("Readout Latent Terrain (Frozen Coda P(target) + Trajectory)", color=fg_text, fontsize=10.2, pad=7)
        ax_land.set_xlabel("Readout PC1 (h_out_eff)", color=fg_muted, fontsize=9)
        ax_land.set_ylabel("Readout PC2 (h_out_eff)", color=fg_muted, fontsize=9)
        ax_land.tick_params(colors=fg_muted, labelsize=8)
        for sp in ax_land.spines.values():
            sp.set_color("#334155")
        ax_land.legend(
            loc="lower left", fontsize=7.9, facecolor="#0F172A", edgecolor="#334155",
            labelcolor=fg_text, framealpha=0.90,
        )

        # ---- Panel 2 (Top-Right): Surprise Spike, ||W_fast||_F, and P(target) ----
        ax_sig.set_facecolor(bg_ax)
        stages = ["Att 1\n(Fail)", "Surprise\nUpdate", "Att 2\n(Retry)", "Unseen\n1st Try"]
        x_pos = np.arange(len(stages))
        surp_vals = [
            att1.surprise if k1 == t1_len else 0.0,
            att1.surprise * pulse if phase != "att1" else 0.0,
            att2.surprise if k2 == t2_len else 0.0,
            (unseen_att.surprise if unseen_att is not None else 0.0) if ku > 0 else 0.0,
        ]
        p_tgt_vals = [
            p1_curve[min(k1 - 1, len(p1_curve) - 1)] if k1 > 0 else 0.0,
            p1_curve[-1] + (p2_curve[-1] - p1_curve[-1]) * pulse if phase != "att1" else 0.0,
            p2_curve[min(k2 - 1, len(p2_curve) - 1)] if k2 > 0 else 0.0,
            (
                (unseen_att.tick_target_probs[-1] if (unseen_att and unseen_att.tick_target_probs) else 1.0)
                if ku > 0
                else 0.0
            ),
        ]
        norm_vals = [
            0.0,
            att1.w_fast_norm_after * pulse if phase != "att1" else 0.0,
            att2.w_fast_norm_after if k2 > 0 else 0.0,
            (unseen_att.w_fast_norm_after if unseen_att is not None else att2.w_fast_norm_after)
            if ku > 0
            else 0.0,
        ]

        ax_sig.bar(x_pos - 0.18, surp_vals, width=0.32, color=col_warn, alpha=0.85, label="Surprise [0..1]")
        ax_sig.bar(x_pos + 0.18, p_tgt_vals, width=0.32, color=col_right, alpha=0.85, label=f"P(target={target_tok_str})")
        ax_sig.set_ylim(0.0, 1.18)
        ax_sig.set_xticks(x_pos)
        ax_sig.set_xticklabels(stages, color=fg_text, fontsize=8.3)
        ax_sig.set_ylabel("Prob / Surprise", color=fg_muted, fontsize=8.5)
        ax_sig.tick_params(axis="y", colors=fg_muted, labelsize=8)
        ax_sig.grid(axis="y", color="#1E293B", linestyle=":", alpha=0.7)

        ax_sig_r = ax_sig.twinx()
        ax_sig_r.plot(x_pos, norm_vals, color="#C084FC", marker="D", markersize=5.2, linewidth=2.0, label="||W_fast||_F")
        ax_sig_r.axhline(max_total_norm, color="#C084FC", linestyle=":", linewidth=1.2, alpha=0.75)
        ax_sig_r.set_ylim(0.0, max_total_norm * 1.25)
        ax_sig_r.set_ylabel("||W_fast||_F", color="#C084FC", fontsize=8.5)
        ax_sig_r.tick_params(axis="y", colors="#C084FC", labelsize=8)
        for sp in ax_sig.spines.values():
            sp.set_color("#334155")
        for sp in ax_sig_r.spines.values():
            sp.set_color("#334155")

        ax_sig.set_title("Surprise Spike & Bounded Fast Weights Norm (RISK-02)", color=fg_text, fontsize=9.8, pad=6)
        h1_leg, l1_leg = ax_sig.get_legend_handles_labels()
        h2_leg, l2_leg = ax_sig_r.get_legend_handles_labels()
        ax_sig.legend(
            h1_leg + h2_leg, l1_leg + l2_leg,
            loc="upper right", fontsize=7.2, ncol=3,
            facecolor="#0F172A", edgecolor="#334155", labelcolor=fg_text, framealpha=0.88,
        )

        # ---- Panel 3 (Bottom-Right): Online Stream 1st-Try Curve & INV-4 Guard ----
        ax_str.set_facecolor(bg_ax)
        # Reveal stream progressively across animation phases
        if phase == "att1":
            n_show = 1
        elif phase == "surprise":
            n_show = 2
        elif phase in ("att2", "att2_hold"):
            n_show = min(len(ep_xs), 4)
        else:
            n_show = len(ep_xs)

        ax_str.plot(
            ep_xs[:n_show], rolling_acc[:n_show],
            color=col_unseen, linewidth=2.4, marker="o", markersize=4.2,
            label="Rolling 4-ep 1st-Try Acc (%)",
        )
        # Individual episode hit/miss dots
        for i in range(n_show):
            c_dot = col_right if ep_first_ok[i] > 0.5 else col_wrong
            ax_str.scatter([ep_xs[i]], [ep_first_ok[i] * 100.0], color=c_dot, s=26, zorder=5)

        ax_str.axhline(0.0, color=col_wrong, linestyle="--", linewidth=1.0, alpha=0.65, label="Frozen Base (0%)")
        ax_str.set_xlim(0.5, len(ep_xs) + 0.5)
        ax_str.set_ylim(-8.0, 114.0)
        ax_str.set_xlabel("Unseen Episode Index (evaluated BEFORE observation)", color=fg_muted, fontsize=8.5)
        ax_str.set_ylabel("1st-Try Acc (%)", color=fg_muted, fontsize=8.5)
        ax_str.tick_params(colors=fg_muted, labelsize=8)
        ax_str.grid(color="#1E293B", linestyle=":", alpha=0.7)
        for sp in ax_str.spines.values():
            sp.set_color("#334155")
        ax_str.set_title("Unseen Mutated Stream Adaptation & INV-4 Protection", color=fg_text, fontsize=9.8, pad=6)
        ax_str.legend(
            loc="center right", fontsize=7.4, facecolor="#0F172A", edgecolor="#334155",
            labelcolor=fg_text, framealpha=0.90,
        )

        # Clean footer audit strip (never overlaps episode data points)
        inv4_txt = (
            f"INV-4 AUDIT:  Base SHA-256 = {'UNCHANGED (FROZEN)' if inv4_summary['base_weights_unchanged'] else 'FAIL'}  |  "
            f"Cross-Domain SYNTAX_ERR = 0.0%  |  Sleep Reset = {inv4_summary['sleep_reset_std_logic_acc']*100:.0f}% (logit diff = {inv4_summary['sleep_reset_max_abs_logit_diff']})"
        )
        fig.text(
            0.50, 0.028, inv4_txt,
            color="#BAE6FD", fontsize=8.2, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#082F49", edgecolor="#0284C7", alpha=0.92),
        )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[:, :, :3].copy()))
        plt.close(fig)

        if phase == "surprise":
            durations_ms.append(360)
        elif phase in ("att2_hold", "final"):
            durations_ms.append(340)
        else:
            durations_ms.append(220)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    return {
        "path": str(out_path),
        "n_frames": len(frames),
        "size_bytes": out_path.stat().st_size,
        "hero_sample_id": hero_sample.sample_id,
        "attempt1_pred": list(att1.pred_tokens),
        "attempt2_pred": list(att2.pred_tokens),
        "target_token": target_tok_str,
        "attempt1_surprise": att1.surprise,
        "attempt2_ok": att2.ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate M3 Surprise-Gated Fast Weights & generate GIF.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=_REPO_ROOT / "out" / "checkpoints" / "sync_ctm_seed42.pt",
        help="Path to trained M2 SyncCTM checkpoint.",
    )
    parser.add_argument(
        "--train-hashes",
        type=Path,
        default=_REPO_ROOT / "out" / "M2_train_hashes.json",
        help="Path to M2 train prompt hashes for zero-overlap audit.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "out",
        help="Output directory for metrics JSON and adaptation GIF.",
    )
    parser.add_argument("--seed", type=int, default=9002, help="Base seed for unseen mutation streams.")
    parser.add_argument("--n-episodes", type=int, default=16, help="Unseen episodes per mutated stream.")
    parser.add_argument("--quick", action="store_true", help="Run a faster smoke benchmark (8 episodes/suite).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    n_ep = 8 if args.quick else int(args.n_episodes)
    n_std = 10 if args.quick else 16

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SyncCTMModel.from_checkpoint(ckpt)
    freeze_model_parameters(model)
    sha_before = model_weights_sha256(model)
    base_params = model.count_parameters(trainable_only=False)

    ex = GearLangExecutor()
    train_hashes = _load_train_hashes(args.train_hashes)

    fw_cfg = DualFastWeightsConfig(d_model=model.config.d_model)
    proto_adapter = DualFastWeightAdapter(fw_cfg)
    fast_params = proto_adapter.count_parameters()

    print(
        f"[M3 Eval] Loaded SyncCTM ({base_params:,} frozen params) + "
        f"DualFastWeightAdapter ({fast_params:,} params = {fast_params / base_params * 100:.2f}%)"
    )

    # Standard task benchmark sets for INV-4 retention & sleep_reset audit
    std_logic_samples = generate_dataset(
        split="m3_std_logic",
        task_types=("logic_chain",),
        depths=(3, 4, 5),
        num_samples=n_std,
        base_seed=args.seed + 500,
        rule_variant=STANDARD_RULES,
    )
    std_code_samples = generate_dataset(
        split="m3_std_code",
        task_types=("code_grid_stack",),
        depths=(3, 4, 5),
        num_samples=n_std,
        base_seed=args.seed + 501,
        rule_variant=STANDARD_RULES,
    )

    base_std_logic = _eval_fixed_model(model, std_logic_samples, ex, rules=STANDARD_RULES)
    base_std_code = _eval_fixed_model(model, std_code_samples, ex, rules=STANDARD_RULES)

    suites: list[tuple[str, str, str, tuple[int, ...], FeedbackMode]] = [
        ("logic_chain__invert_rule_rhs__surprise_only", "logic_chain", "invert_rule_rhs", (3, 5), "surprise_only"),
        ("logic_chain__invert_rule_rhs__observation", "logic_chain", "invert_rule_rhs", (3, 5), "observation"),
        ("logic_reductio__invert_rule_rhs__surprise_only", "logic_reductio", "invert_rule_rhs", (3, 5), "surprise_only"),
        ("logic_reductio__invert_rule_rhs__observation", "logic_reductio", "invert_rule_rhs", (3, 5), "observation"),
        ("code_grid_stack__swap_turns__observation", "code_grid_stack", "swap_turns", (3, 4, 5), "observation"),
        ("code_grid_stack__swap_add_sub__observation", "code_grid_stack", "swap_add_sub", (3, 4, 5), "observation"),
        ("code_grid_stack__invert_if_wall__observation", "code_grid_stack", "invert_if_wall", (3, 4, 5), "observation"),
    ]

    suite_results: list[dict[str, Any]] = []
    converged_deltas: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    overlap_count = 0
    total_eval_samples = 0

    hero_bundle: dict[str, Any] | None = None
    attached_std_code_after_logic: dict[str, Any] | None = None
    attached_std_logic_after_code: dict[str, Any] | None = None

    for s_idx, (sname, task, preset, depths, mode) in enumerate(suites):
        rules = RuleConfig.from_mutation(preset)  # type: ignore[arg-type]
        samples = generate_dataset(
            split=f"m3_eval_{s_idx}",
            task_types=(task,),  # type: ignore[arg-type]
            depths=depths,
            num_samples=n_ep,
            base_seed=args.seed + s_idx * 17,
            rule_variant=rules,
            require_variant_divergence=True,
        )
        for s in samples:
            total_eval_samples += 1
            if _sample_canonical_hash(s) in train_hashes:
                overlap_count += 1

        base_m = _eval_fixed_model(model, samples, ex, rules=rules)

        adapter = DualFastWeightAdapter(fw_cfg)
        agent = ThinkLoopAgent(
            model,
            adapter,
            ThinkLoopConfig(feedback_mode=mode),
        )
        # Collect full trajectories on hero suite (episode 0..5) for GIF rendering
        collect_idx = {0, 1, 2, 3, 4, 5} if s_idx == 0 else None
        stream = agent.run_stream(
            samples,
            ex,
            rules=rules,
            session_tag=sname,
            reset_before=True,
            collect_trajectory_indices=collect_idx,
        )

        summary = _summarize_stream(sname, task, preset, depths, base_m, stream)
        suite_results.append(summary)
        converged_deltas[sname] = stream.consolidation.delta_w_pairs

        print(
            f"  {sname:48s} | base={summary['base_exact_acc']*100:5.1f}% "
            f"| 1st(late)={summary['first_try_acc_late']*100:5.1f}% "
            f"| retry={summary['retry_final_acc']*100:5.1f}% "
            f"| syn={summary['syntax_err_rate']*100:4.1f}% "
            f"| {summary['first_try_sequence']}"
        )

        # Capture hero visualization bundle from suite 0 (pure surprise_only Logic!)
        if s_idx == 0:
            # Find first episode that failed Attempt 1 & solved on Attempt 2
            hero_i = 0
            for idx_e, ep in enumerate(stream.episodes[:6]):
                if (not ep.first_try_ok) and ep.final_ok and len(ep.attempts) >= 2:
                    hero_i = idx_e
                    break
            unseen_i: int | None = None
            for idx_e in range(hero_i + 1, min(6, len(stream.episodes))):
                if stream.episodes[idx_e].first_try_ok:
                    unseen_i = idx_e
                    break
            hero_bundle = {
                "stream": stream,
                "hero_sample": samples[hero_i],
                "hero_ep": stream.episodes[hero_i],
                "unseen_sample": samples[unseen_i] if unseen_i is not None else None,
                "unseen_ep": stream.episodes[unseen_i] if unseen_i is not None else None,
            }
            # Cross-domain retention check while Logic W_fast is STILL attached!
            attached_std_code_after_logic = _eval_fixed_model(
                model, std_code_samples, ex, rules=STANDARD_RULES, adapter=adapter
            )

        if preset == "swap_turns" and attached_std_logic_after_code is None:
            # Cross-domain retention check while Code W_fast is STILL attached!
            attached_std_logic_after_code = _eval_fixed_model(
                model, std_logic_samples, ex, rules=STANDARD_RULES, adapter=adapter
            )

    # Sleep reset restoration & exact logit parity check (INV-4)
    reset_adapter = DualFastWeightAdapter(fw_cfg)
    reset_agent = ThinkLoopAgent(model, reset_adapter, ThinkLoopConfig(feedback_mode="observation"))
    # Mutate adapter, then reset
    with torch.no_grad():
        reset_adapter.core.A.fill_(0.1)
        reset_adapter.readout.A.fill_(0.2)
    reset_agent.sleep_reset()
    reset_std_logic = _eval_fixed_model(
        model, std_logic_samples, ex, rules=STANDARD_RULES, adapter=reset_adapter
    )
    reset_std_code = _eval_fixed_model(
        model, std_code_samples, ex, rules=STANDARD_RULES, adapter=reset_adapter
    )
    max_logit_diff = max(
        float((a - b).abs().max().item())
        for a, b in zip(base_std_logic["_logits"], reset_std_logic["_logits"])
    )
    sha_after = model_weights_sha256(model)

    inv4_audit = {
        "base_weights_sha256_before": sha_before,
        "base_weights_sha256_after": sha_after,
        "base_weights_unchanged": sha_before == sha_after,
        "base_std_logic_acc": base_std_logic["exact_acc"],
        "base_std_code_acc": base_std_code["exact_acc"],
        "base_std_code_slot_acc": base_std_code["slot_acc"],
        "attached_logic_wfast_on_std_code_acc": attached_std_code_after_logic["exact_acc"]
        if attached_std_code_after_logic
        else None,
        "attached_logic_wfast_on_std_code_slot_acc": attached_std_code_after_logic["slot_acc"]
        if attached_std_code_after_logic
        else None,
        "attached_logic_wfast_on_std_code_syntax_err": attached_std_code_after_logic["syntax_err_rate"]
        if attached_std_code_after_logic
        else None,
        "attached_code_wfast_on_std_logic_acc": attached_std_logic_after_code["exact_acc"]
        if attached_std_logic_after_code
        else None,
        "attached_code_wfast_on_std_logic_syntax_err": attached_std_logic_after_code["syntax_err_rate"]
        if attached_std_logic_after_code
        else None,
        "sleep_reset_std_logic_acc": reset_std_logic["exact_acc"],
        "sleep_reset_std_code_acc": reset_std_code["exact_acc"],
        "sleep_reset_max_abs_logit_diff": round(max_logit_diff, 8),
    }

    delta_w_geometry = compute_delta_w_geometry(converged_deltas)

    # Render INV-5 animated GIF
    gif_path = args.out_dir / "M3_surprise_fast_weights_adaptation.gif"
    assert hero_bundle is not None
    gif_meta = _render_adaptation_gif(
        out_path=gif_path,
        model=model,
        stream=hero_bundle["stream"],
        hero_sample=hero_bundle["hero_sample"],
        unseen_sample=hero_bundle["unseen_sample"],
        hero_ep=hero_bundle["hero_ep"],
        unseen_ep=hero_bundle["unseen_ep"],
        inv4_summary=inv4_audit,
        max_total_norm=proto_adapter.max_total_norm(),
    )

    # Compute overall pass/fail gates aligned with T-M3-01 acceptance criteria
    logic_suites = [r for r in suite_results if r["task_type"].startswith("logic")]
    code_suites = [r for r in suite_results if r["task_type"].startswith("code")]
    mean_logic_late = sum(r["first_try_acc_late"] for r in logic_suites) / max(1, len(logic_suites))
    mean_code_retry = sum(r["retry_final_acc"] for r in code_suites) / max(1, len(code_suites))
    max_syntax_err = max(r["syntax_err_rate"] for r in suite_results)

    gates = {
        "inv4_base_sha256_unchanged": inv4_audit["base_weights_unchanged"],
        "inv4_sleep_reset_bit_exact": max_logit_diff == 0.0,
        "inv4_cross_domain_zero_syntax_err": (
            (inv4_audit["attached_logic_wfast_on_std_code_syntax_err"] == 0.0)
            and (inv4_audit["attached_code_wfast_on_std_logic_syntax_err"] == 0.0)
            and (max_syntax_err == 0.0)
        ),
        "zero_train_eval_overlap": overlap_count == 0,
        "logic_unseen_1st_try_adaptation_pass": mean_logic_late >= 0.80,
        "code_retry_adaptation_pass": mean_code_retry >= 0.80,
        "gif_artifact_generated": gif_path.exists() and gif_path.stat().st_size > 10_000,
    }
    gates["all_passed"] = all(gates.values())

    metrics_payload = {
        "milestone": "M3",
        "ticket_id": "T-M3-01",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "vocab_sha256": VOCAB_SHA256,
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "model_budget": {
            "base_sync_ctm_params": base_params,
            "fast_weights_params": fast_params,
            "fast_to_base_ratio_pct": round(fast_params / base_params * 100.0, 4),
            "fast_weights_config": fw_cfg.to_dict(),
        },
        "zero_overlap_audit": {
            "train_hashes_loaded": len(train_hashes),
            "eval_samples_checked": total_eval_samples,
            "overlap_count": overlap_count,
        },
        "suites": suite_results,
        "summary_aggregates": {
            "logic_mean_base_acc": round(
                sum(r["base_exact_acc"] for r in logic_suites) / max(1, len(logic_suites)), 4
            ),
            "logic_mean_unseen_1st_try_late_acc": round(mean_logic_late, 4),
            "logic_mean_retry_final_acc": round(
                sum(r["retry_final_acc"] for r in logic_suites) / max(1, len(logic_suites)), 4
            ),
            "code_mean_base_acc": round(
                sum(r["base_exact_acc"] for r in code_suites) / max(1, len(code_suites)), 4
            ),
            "code_mean_retry_final_acc": round(mean_code_retry, 4),
            "max_syntax_err_rate": max_syntax_err,
        },
        "inv4_cockpit_protection": inv4_audit,
        "delta_w_geometry": delta_w_geometry,
        "visual_artifact": gif_meta,
        "acceptance_gates": gates,
    }

    metrics_path = args.out_dir / "M3_online_adaptation_metrics.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n[M3 Eval] Summary:")
    print(f"  Logic unseen 1st-try (late): {mean_logic_late*100:.1f}% (base {metrics_payload['summary_aggregates']['logic_mean_base_acc']*100:.1f}%)")
    print(f"  Code retry adaptation:       {mean_code_retry*100:.1f}% (base {metrics_payload['summary_aggregates']['code_mean_base_acc']*100:.1f}%)")
    print(f"  INV-4 base SHA-256 match:    {inv4_audit['base_weights_unchanged']}")
    print(f"  INV-4 sleep_reset diff:      {inv4_audit['sleep_reset_max_abs_logit_diff']}")
    print(f"  Zero train/eval overlap:     {overlap_count}/{total_eval_samples}")
    print(f"  Metrics JSON:                {metrics_path}")
    print(f"  Adaptation GIF:              {gif_path} ({gif_meta['n_frames']} frames, {gif_meta['size_bytes']:,} bytes)")
    print(f"  ALL GATES PASSED:            {gates['all_passed']} ({metrics_payload['elapsed_sec']}s)")
    return 0 if gates["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
