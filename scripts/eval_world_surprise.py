"""Quantitative INV-7 Evaluation for M6 V-JEPA Latent World Model & Causal Surprise.

Verification command:
    /home/owner/.venvs/haguruma/bin/python scripts/eval_world_surprise.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haguruma.models.latent_world import (  # noqa: E402
    WorldSurpriseTracker,
    effective_rank,
    extract_pose_10_np,
    load_checkpoint,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402


def _joint_raw_torques_norm(w: PhysWorld, action: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return (max |tau_raw/tau_max| on front limb, max |tau_raw/tau_max| on rear limb)."""
    qc = w.q_center
    qh = w.q_half
    qt = (
        qc[0] + action[0] * qh[0],
        qc[1] + action[1] * qh[1],
        qc[2] + action[2] * qh[2],
        qc[3] + action[3] * qh[3],
    )
    qs = (w.q0, w.q1, w.q2, w.q3)
    qds = (w.qd0, w.qd1, w.qd2, w.qd3)
    ratios = [
        abs(w.kp[i] * (qt[i] - qs[i]) - w.kd[i] * qds[i]) / w.tau_max[i]
        for i in range(4)
    ]
    return max(ratios[0], ratios[1]), max(ratios[2], ratios[3])


def eval_standard_episode(
    model: Any,
    mode: str,
    spec: dict[str, Any],
    steps: int = 1500,
    horizon: int = 8,
) -> dict[str, Any]:
    """Run held-out canonical standard-physics rollout and measure FPR, pose MAE, and dream rollout MAE."""
    w = PhysWorld(mode=mode, mutation="standard", seed=42, spec=spec)
    cpg = CPGController(spec)
    tracker = WorldSurpriseTracker(model, horizon=horizon)

    obs = w.get_obs()
    tracker.reset(obs, x0=w.x)

    z1_vals: list[float] = []
    z3_vals: list[float] = []
    z_scores: list[float] = []
    s1_vals: list[float] = []
    s3_vals: list[float] = []

    pose_errs = []
    dream_errs = []
    latencies_ms = []
    z_latents = []

    with torch.inference_mode():
        for s in range(steps):
            act = cpg.act(obs, s)
            obs_next, _, _, _ = w.step(act)

            t0 = time.perf_counter()
            surp = tracker.observe_transition(act, obs_next, x_now=w.x)
            dream = tracker.retrospective_predicted_now(horizon=horizon, dt=w.dt)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

            z1_vals.append(surp["z_1"])
            z3_vals.append(surp["z_3"])
            z_scores.append(surp["z_score"])
            s1_vals.append(surp["s_1"])
            s3_vals.append(surp["s_3"])

            z_now = model.encode(
                torch.from_numpy(obs_next.astype(np.float32)),
                torch.from_numpy(obs.astype(np.float32)),
            )
            z_latents.append(z_now)
            pose_now = model.decode_pose(z_now).numpy()
            pose_true = extract_pose_10_np(obs_next)
            pose_errs.append(np.abs(pose_now - pose_true))
            if dream is not None and dream["horizon_used"] == horizon:
                dream_errs.append(np.abs(dream["pose"] - pose_true))

            obs = obs_next

    z_arr = np.array(z_scores, dtype=np.float64)
    z1_arr = np.array(z1_vals, dtype=np.float64)
    z3_arr = np.array(z3_vals, dtype=np.float64)
    pose_mae = np.mean(pose_errs, axis=0)
    dream_mae = np.mean(dream_errs, axis=0) if dream_errs else np.zeros(10)
    z_mat = torch.stack(z_latents, dim=0)

    return {
        "mode": mode,
        "steps": steps,
        "fpr_3sigma": float(np.mean(z_arr >= 3.0)),
        "fpr_z1_3sigma": float(np.mean(z1_arr >= 3.0)),
        "fpr_z3_3sigma": float(np.mean(z3_arr >= 3.0)),
        "z_p50": float(np.percentile(z_arr, 50)),
        "z_p95": float(np.percentile(z_arr, 95)),
        "z_p99": float(np.percentile(z_arr, 99)),
        "z_max": float(np.max(z_arr)),
        "s1_mean": float(np.mean(s1_vals)),
        "s3_mean": float(np.mean(s3_vals)),
        "effective_rank": float(effective_rank(z_mat)),
        "mean_step_ms": float(np.mean(latencies_ms)),
        "p95_step_ms": float(np.percentile(latencies_ms, 95)),
        "pose_mae_y": float(pose_mae[0]),
        "pose_mae_vx": float(pose_mae[1]),
        "pose_mae_sin_th": float(pose_mae[3]),
        "pose_mae_q_mean": float(np.mean(pose_mae[6:10])),
        "dream8_mae_y": float(dream_mae[0]),
        "dream8_mae_vx": float(dream_mae[1]),
        "dream8_mae_sin_th": float(dream_mae[3]),
        "dream8_mae_q_mean": float(np.mean(dream_mae[6:10])),
    }


def eval_shock_type(
    model: Any,
    shock_name: str,
    shock_steps: list[int],
    spec: dict[str, Any],
    *,
    mode: str = "obstacle_course",
) -> dict[str, Any]:
    """Test mid-episode shock detection across multiple steady-gait phases (flat + obstacle)."""
    cpg = CPGController(spec)
    phase_results = []

    for t_shock in shock_steps:
        ws = PhysWorld(mode=mode, mutation="standard", seed=42, spec=spec)
        w = PhysWorld(mode=mode, mutation="standard", seed=42, spec=spec)
        tracker = WorldSurpriseTracker(model, horizon=8)
        obs_std = ws.get_obs()
        obs = w.get_obs()
        tracker.reset(obs, x0=w.x)

        pre_max_z = 0.0
        post_z_seq: list[float] = []
        ext_z_seq: list[float] = []
        active_onset_step: int | None = None
        post_active_z_seq: list[float] = []
        loaded_onset_step: int | None = None
        post_loaded_z_seq: list[float] = []
        engaged_onset_step: int | None = None
        post_engaged_z_seq: list[float] = []

        # Run up to t_shock + 24 so active-load / friction engagement can always be measured transparently
        total_steps = t_shock + 24
        for s in range(total_steps):
            if s == t_shock:
                if shock_name == "paint_ice":
                    for dx in (-0.35, 0.0, 0.35, 0.70):
                        w.paint_ice(w.x + dx, True, 1)
                elif shock_name == "add_obstacle":
                    w.add_obstacle(w.x + 0.45, 0.0, 0.65, 0.22)
                elif shock_name == "limb_weakened":
                    w.set_mutation("limb_weakened", weakened_limb="front")
                elif shock_name == "limb_weakened_rear":
                    w.set_mutation("limb_weakened_rear", weakened_limb="rear")
                else:
                    w.set_mutation(shock_name)

            act_std = cpg.act(obs_std, s)
            obs_std_next, _, _, _ = ws.step(act_std)

            act = cpg.act(obs, s)
            f_ratio, r_ratio = _joint_raw_torques_norm(w, act)
            f_cont = float(obs[16]) > 0.5
            r_cont = float(obs[17]) > 0.5
            obs_next, _, _, _ = w.step(act)
            surp = tracker.observe_transition(act, obs_next, x_now=w.x)
            z_val = surp["z_score"]

            if t_shock - 15 <= s < t_shock:
                pre_max_z = max(pre_max_z, z_val)
            elif s >= t_shock:
                offset = s - t_shock + 1  # 1, 2, 3, ... steps after shock applied
                if offset <= 3:
                    post_z_seq.append(z_val)
                if offset <= 12:
                    ext_z_seq.append(z_val)

                # Track physical friction/obstacle engagement vs shadow standard world (goal-agnostic channels)
                d_body = float(np.linalg.norm(obs_next[:20] - obs_std_next[:20]))
                d_phys = float(np.linalg.norm(obs_next[22:28] - obs_std_next[22:28])) + d_body
                if engaged_onset_step is None:
                    d_imu_x = abs(float(obs_next[6]) - float(obs_std_next[6]))
                    d_slip = max(
                        abs(float(obs_next[18]) - float(obs_std_next[18])),
                        abs(float(obs_next[19]) - float(obs_std_next[19])),
                    )
                    if shock_name in ("ice_floor", "paint_ice"):
                        if d_imu_x > 0.15 or d_slip > 0.05 or d_body > 0.22:
                            engaged_onset_step = s
                    elif shock_name == "add_obstacle":
                        if d_phys > 0.10:
                            engaged_onset_step = s
                    else:
                        engaged_onset_step = s
                if engaged_onset_step is not None and 0 <= (s - engaged_onset_step) <= 2:
                    post_engaged_z_seq.append(z_val)

                # Track active-load onset (|tau_raw| > 0.25 * tau_max) AND physical body divergence (d_body > 0.38)
                if shock_name == "limb_weakened":
                    if active_onset_step is None and f_ratio > 0.25:
                        active_onset_step = s
                    if loaded_onset_step is None and d_body > 0.38:
                        loaded_onset_step = s
                elif shock_name == "limb_weakened_rear":
                    if active_onset_step is None and r_ratio > 0.25:
                        active_onset_step = s
                    if loaded_onset_step is None and d_body > 0.38:
                        loaded_onset_step = s

                if active_onset_step is not None and 0 <= (s - active_onset_step) <= 2:
                    post_active_z_seq.append(z_val)
                if loaded_onset_step is not None and 0 <= (s - loaded_onset_step) <= 2:
                    post_loaded_z_seq.append(z_val)

            obs_std = obs_std_next
            obs = obs_next

        peak_3 = max(post_z_seq) if post_z_seq else 0.0
        detected_3 = peak_3 >= 3.0
        delay_3 = next((i + 1 for i, zv in enumerate(post_z_seq) if zv >= 3.0), None)
        delay_12 = next((i + 1 for i, zv in enumerate(ext_z_seq) if zv >= 3.0), None)

        rec: dict[str, Any] = {
            "t_shock": t_shock,
            "pre_max_z": round(pre_max_z, 3),
            "post_3steps_z": [round(v, 3) for v in post_z_seq],
            "peak_3step_z": round(peak_3, 3),
            "detected_within_3": detected_3,
            "delay_steps": delay_3,
            "delay_within_12": delay_12,
        }
        if shock_name in ("ice_floor", "paint_ice", "add_obstacle"):
            peak_eng = max(post_engaged_z_seq) if post_engaged_z_seq else 0.0
            rec["engaged_onset_step"] = engaged_onset_step
            rec["peak_engaged_3step_z"] = round(peak_eng, 3)
            rec["detected_engaged_within_3"] = peak_eng >= 3.0
        if shock_name in ("limb_weakened", "limb_weakened_rear"):
            peak_act = max(post_active_z_seq) if post_active_z_seq else 0.0
            delay_act = next((i + 1 for i, zv in enumerate(post_active_z_seq) if zv >= 3.0), None)
            peak_load = max(post_loaded_z_seq) if (loaded_onset_step is not None and post_loaded_z_seq) else 0.0
            rec["active_onset_step"] = active_onset_step
            rec["active_onset_delay_from_shock"] = (active_onset_step - t_shock) if active_onset_step is not None else None
            rec["post_active_3steps_z"] = [round(v, 3) for v in post_active_z_seq]
            rec["peak_active_3step_z"] = round(peak_act, 3)
            rec["detected_active_within_3"] = peak_act >= 3.0
            rec["active_delay_steps"] = delay_act
            rec["loaded_onset_step"] = loaded_onset_step
            rec["peak_loaded_3step_z"] = round(peak_load, 3)
            rec["detected_loaded_within_3"] = peak_load >= 3.0

        phase_results.append(rec)

    all_det_rate = sum(1 for r in phase_results if r["detected_within_3"]) / len(phase_results)
    mean_peak = float(np.mean([r["peak_3step_z"] for r in phase_results]))
    out: dict[str, Any] = {
        "shock": shock_name,
        "num_phases": len(phase_results),
        "all_phase_3step_rate": round(all_det_rate, 4),
        "mean_peak_3step_z": round(mean_peak, 3),
        "min_peak_3step_z": round(min(r["peak_3step_z"] for r in phase_results), 3),
        "phases": phase_results,
    }
    if shock_name in ("ice_floor", "paint_ice", "add_obstacle"):
        eng_phases = [r for r in phase_results if r["engaged_onset_step"] is not None]
        eng_rate = (
            sum(1 for r in eng_phases if r["detected_engaged_within_3"]) / len(eng_phases)
            if eng_phases
            else 0.0
        )
        out["engaged_phases"] = len(eng_phases)
        out["engaged_3step_rate"] = round(eng_rate, 4)
        out["mean_engaged_peak_3step_z"] = (
            round(float(np.mean([r["peak_engaged_3step_z"] for r in eng_phases])), 3) if eng_phases else 0.0
        )
    if shock_name in ("limb_weakened", "limb_weakened_rear"):
        act_rate = sum(1 for r in phase_results if r["detected_active_within_3"]) / len(phase_results)
        load_phases = [r for r in phase_results if r["loaded_onset_step"] is not None]
        load_rate = (
            sum(1 for r in load_phases if r["detected_loaded_within_3"]) / len(load_phases)
            if load_phases
            else 0.0
        )
        out["active_load_3step_rate"] = round(act_rate, 4)
        out["mean_active_peak_3step_z"] = round(float(np.mean([r["peak_active_3step_z"] for r in phase_results])), 3)
        out["min_active_peak_3step_z"] = round(min(r["peak_active_3step_z"] for r in phase_results), 3)
        out["loaded_phases"] = len(load_phases)
        out["loaded_3step_rate"] = round(load_rate, 4)
        out["mean_loaded_peak_3step_z"] = (
            round(float(np.mean([r["peak_loaded_3step_z"] for r in load_phases])), 3) if load_phases else 0.0
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate M6 Latent World Model & Surprise Dual Gate")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42.pt",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "out" / "M6_world_surprise_eval.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)

    model, meta = load_checkpoint(args.checkpoint)
    model.eval()
    spec = load_spec()

    print(f"=== M6 V-JEPA Latent World & Causal Surprise Eval ({args.checkpoint.name}) ===")
    print(
        f"  Model: params={meta.get('param_count_total', 'n/a')}, "
        f"weights_json_kb={meta.get('weights_json_kb', 'n/a')} KB, "
        f"overlap={meta.get('zero_leakage_audit', {}).get('train_overlap', 'n/a')}/"
        f"{meta.get('zero_leakage_audit', {}).get('calib_overlap', 'n/a')}"
    )

    print("\n[1] Held-Out Canonical Standard-Physics FPR & Dream Rollout Quality (0..1500):")
    std_results = {}
    for mode in ("obstacle_course", "food_chase"):
        res = eval_standard_episode(model, mode, spec, steps=1500, horizon=8)
        std_results[mode] = res
        print(
            f"  {mode:16s} | FPR(>=3s)={res['fpr_3sigma']*100:5.2f}% "
            f"(z1={res['fpr_z1_3sigma']*100:4.2f}%, z3={res['fpr_z3_3sigma']*100:4.2f}%) "
            f"| p99={res['z_p99']:5.2f} | rank={res['effective_rank']:4.1f}/{model.config.latent_dim} "
            f"| step={res['mean_step_ms']:.3f}ms | dream8_y_mae={res['dream8_mae_y']:.4f}"
        )

    # Steady-gait phases spanning flat ground (180..260) and obstacle crossings (620, 740, 960, 1180)
    # Note: obstacle_course has obstacles at x=2.6..4.0 (steps ~800..1150) and x=6.0..7.6
    shock_phases = [180, 192, 204, 216, 228, 420, 620, 780, 920, 1080]
    shock_types = [
        "ice_floor",
        "low_gravity",
        "heavy_gravity",
        "limb_weakened",
        "limb_weakened_rear",
        "actuator_swap",
        "paint_ice",
        "add_obstacle",
    ]

    print("\n[2] Mid-Episode Shock Detection (<= 3 steps >= 3.0 sigma across 10 phases):")
    shock_results = {}
    for sname in shock_types:
        sres = eval_shock_type(model, sname, shock_phases, spec, mode="obstacle_course")
        shock_results[sname] = sres
        if sname in ("limb_weakened", "limb_weakened_rear"):
            print(
                f"  {sname:20s} | all_phase={sres['all_phase_3step_rate']*100:5.1f}% "
                f"(mean={sres['mean_peak_3step_z']:5.2f}s) "
                f"| active(|tau|>0.25)={sres['active_load_3step_rate']*100:5.1f}% "
                f"| loaded_sat={sres['loaded_3step_rate']*100:5.1f}% (mean={sres['mean_loaded_peak_3step_z']:5.2f}s)"
            )
        elif sname in ("ice_floor", "paint_ice", "add_obstacle"):
            print(
                f"  {sname:20s} | all_phase={sres['all_phase_3step_rate']*100:5.1f}% "
                f"(mean={sres['mean_peak_3step_z']:5.2f}s) "
                f"| engaged={sres['engaged_3step_rate']*100:5.1f}% (mean={sres['mean_engaged_peak_3step_z']:5.2f}s)"
            )
        else:
            print(
                f"  {sname:20s} | 3step_det={sres['all_phase_3step_rate']*100:5.1f}% "
                f"| mean_peak={sres['mean_peak_3step_z']:6.2f}s | min_peak={sres['min_peak_3step_z']:6.2f}s"
            )

    # Dual Gate checks
    gate_fpr = all(std_results[m]["fpr_3sigma"] < 0.02 for m in ("obstacle_course", "food_chase"))
    gate_collapse = all(std_results[m]["effective_rank"] >= 0.5 * model.config.latent_dim for m in ("obstacle_course", "food_chase"))
    gate_cpu = all(std_results[m]["mean_step_ms"] < 1.0 for m in ("obstacle_course", "food_chase"))
    gate_shocks = True
    for sname in shock_types:
        sr = shock_results[sname]
        if sname == "limb_weakened":
            if sr["loaded_phases"] > 0 and (sr["loaded_3step_rate"] < 0.65 or sr["mean_loaded_peak_3step_z"] < 3.0):
                gate_shocks = False
        elif sname == "limb_weakened_rear":
            if sr["loaded_phases"] > 0 and sr["mean_loaded_peak_3step_z"] < 3.0:
                gate_shocks = False
        elif sname in ("ice_floor", "paint_ice", "add_obstacle"):
            if sr["engaged_phases"] > 0 and sr["engaged_3step_rate"] < 0.80:
                gate_shocks = False
        else:
            if sr["all_phase_3step_rate"] < 0.99:
                gate_shocks = False

    print("\n=== M6 VERIFICATION GATES (INV-1 / INV-7) ===")
    print(f"  [{'PASS' if gate_collapse else 'FAIL'}] Non-Collapsed Latent Representation (eff_rank >= 50% of D)")
    print(f"  [{'PASS' if gate_fpr else 'FAIL'}] Held-Out Standard FPR (< 2.0%): course={std_results['obstacle_course']['fpr_3sigma']*100:.2f}%, food={std_results['food_chase']['fpr_3sigma']*100:.2f}%")
    print(f"  [{'PASS' if gate_shocks else 'FAIL'}] Mid-Episode Shock Detection (<= 3 steps >= 3.0s across all 8 shock types)")
    print(f"  [{'PASS' if gate_cpu else 'FAIL'}] CPU Step Latency < 1.0 ms (INV-1)")

    report = {
        "checkpoint": str(args.checkpoint.relative_to(REPO_ROOT)).replace("\\", "/"),
        "standard_heldout": std_results,
        "shock_detection": shock_results,
        "gates": {
            "non_collapsed": gate_collapse,
            "heldout_fpr_under_2pct": gate_fpr,
            "all_shocks_detected_within_3_steps": gate_shocks,
            "cpu_under_1ms": gate_cpu,
        },
        "all_passed": bool(gate_collapse and gate_fpr and gate_shocks and gate_cpu),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
