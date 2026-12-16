"""Quantitative INV-2 / INV-7 Evaluation & 2x2 Ablation for M7 EmbodiedSyncCTM + 4-Step Flow Policy.

Verification command:
    /home/owner/.venvs/haguruma/bin/python scripts/eval_embodied_policy.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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

from haguruma.models.embodied_ctm import (  # noqa: E402
    EmbodiedPolicy,
    MSEEmbodiedPolicy,
    build_embodied_input_68_np,
    extract_z_ctx_np,
    latent_gradient_refine,
    load_checkpoint as load_embodied_checkpoint,
    score_chunks_with_world_model,
)
from haguruma.models.flow_action_head import ACTION_DIM, ACTION_HORIZON, CHUNK_DIM  # noqa: E402
from haguruma.models.latent_world import (  # noqa: E402
    WorldSurpriseTracker,
    load_checkpoint as load_world_checkpoint,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402


def _make_step_input(
    wm: Any,
    tracker: WorldSurpriseTracker,
    obs_prev: np.ndarray | None,
    act_prev: np.ndarray,
    obs_curr: np.ndarray,
    x_now: float,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, dict[str, float]]:
    if obs_prev is None:
        z_t = tracker.push_initial(obs_curr, x0=x_now)
        r1 = torch.zeros_like(z_t)
        surp = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
    else:
        with torch.no_grad():
            o_prev_t = torch.from_numpy(obs_prev.astype(np.float32))
            o_curr_t = torch.from_numpy(obs_curr.astype(np.float32))
            a_prev_t = torch.from_numpy(act_prev.astype(np.float32))
            z_prev = torch.as_tensor(tracker._buf[-1]["z"], dtype=torch.float32)
            z_pred1 = wm.predict_next(z_prev, a_prev_t)
            z_tgt = wm.encode_target(o_curr_t, o_prev_t)
            r1 = z_tgt - z_pred1
        surp = tracker.observe_transition(act_prev, obs_curr, x_now=x_now)
        z_t = torch.as_tensor(tracker._buf[-1]["z"], dtype=torch.float32)

    z_ctx = extract_z_ctx_np(z_t.detach().cpu().numpy(), r1.detach().cpu().numpy(), surp)
    x68 = build_embodied_input_68_np(obs_curr, act_prev, z_ctx)
    return x68, z_t, r1, surp


def run_fork_episode(
    *,
    variant: str,
    ep_idx: int,
    flow_policy: EmbodiedPolicy,
    mse_policy: MSEEmbodiedPolicy,
    wm: Any,
    spec: dict[str, Any],
    seed: int,
    max_steps: int = 300,
    exec_horizon: int = 4,
    escape_dist: float = 0.55,
) -> dict[str, Any]:
    """Run one held-out Alternating Wall-Blocked Multimodal Fork episode.

    Even `ep_idx`: tall wall blocks Right (+x) -> must escape Left (x <= -escape_dist).
    Odd `ep_idx`: tall wall blocks Left (-x) -> must escape Right (x >= +escape_dist).
    """
    front_blocked = (ep_idx % 2) == 0
    w = PhysWorld(mode="food_chase", mutation="standard", seed=9000 + ep_idx, spec=spec)
    w.clear_obstacles()
    if front_blocked:
        w.add_obstacle(0.85, 0.0, 0.70, 0.24)
    else:
        w.add_obstacle(-1.20, 0.0, 0.70, 0.24)
    w.set_food(0.0, 1.45)

    tracker = WorldSurpriseTracker(wm, horizon=8)
    obs_curr = w.get_obs().astype(np.float32)
    obs_prev: np.ndarray | None = None
    act_prev = np.zeros(ACTION_DIM, dtype=np.float32)

    rng_torch = torch.Generator().manual_seed(seed * 100 + ep_idx)
    cached_chunk: np.ndarray | None = None
    chunk_ptr = 0
    ticks_used: list[int] = []

    escaped = False
    tipped = False
    for s in range(max_steps):
        w.set_food(w.x, 1.45)
        obs_curr = w.get_obs().astype(np.float32)
        x68, z_t, r1, surp = _make_step_input(wm, tracker, obs_prev, act_prev, obs_curr, w.x)

        if cached_chunk is None or chunk_ptr >= exec_horizon:
            x68_t = torch.from_numpy(x68)
            with torch.no_grad():
                if variant in ("MSE", "MSE+MPC"):
                    aux = mse_policy.ctm(x68_t, adaptive_halt=True, return_aux=True)
                    ticks_used.append(int(aux["halt_ticks"].item()))
                    pred_chunk = mse_policy.mse_head(aux["cond"]).unsqueeze(0)  # (1, 8, 4)
                    if variant == "MSE+MPC":
                        # Small local perturbation around MSE mean (cannot recover collapsed modes)
                        eps = torch.randn((5, ACTION_HORIZON, ACTION_DIM), generator=rng_torch) * 0.06
                        cands = torch.cat([pred_chunk, (pred_chunk + eps).clamp(-1.0, 1.0)], dim=0)
                        mpc = score_chunks_with_world_model(
                            wm, z_t, cands, obs_curr, z_score=float(surp["z_score"])
                        )
                        cached_chunk = mpc["best_chunk"].cpu().numpy()
                    else:
                        cached_chunk = pred_chunk[0].cpu().numpy()
                elif variant in ("Flow(K=1)", "Flow+MPC(K=6)"):
                    k = 1 if variant == "Flow(K=1)" else 6
                    noise = torch.randn((1, k, CHUNK_DIM), generator=rng_torch, dtype=torch.float32)
                    res = flow_policy.act_with_mpc(
                        wm,
                        z_t,
                        r1,
                        surp,
                        obs_curr,
                        act_prev,
                        num_samples=k,
                        adaptive_halt=True,
                        noise=noise,
                        use_mpc=(variant == "Flow+MPC(K=6)"),
                    )
                    ticks_used.append(int(res["halt_ticks"]))
                    cached_chunk = res["chunk"].cpu().numpy()
                else:
                    raise ValueError(f"Unknown variant {variant!r}")
            chunk_ptr = 0

        act = cached_chunk[chunk_ptr]
        chunk_ptr += 1
        obs_next, _, _, _ = w.step(act)
        obs_prev = obs_curr
        obs_curr = obs_next.astype(np.float32)
        act_prev = act.astype(np.float32)

        if abs(w.theta) > 1.05:
            tipped = True
            break
        if front_blocked and w.x <= -escape_dist and abs(w.theta) < 0.85:
            escaped = True
            break
        if (not front_blocked) and w.x >= escape_dist and abs(w.theta) < 0.85:
            escaped = True
            break

    return {
        "ep_idx": ep_idx,
        "blocked_side": "front" if front_blocked else "rear",
        "escaped": escaped,
        "tipped": tipped,
        "final_x": round(float(w.x), 3),
        "mean_ticks": round(float(np.mean(ticks_used)) if ticks_used else 0.0, 2),
    }


@torch.no_grad()
def eval_fork_mode_fidelity_and_entropy(
    flow_policy: EmbodiedPolicy,
    mse_policy: MSEEmbodiedPolicy,
    wm: Any,
    spec: dict[str, Any],
    *,
    num_samples: int = 16,
    num_trials: int = 20,
) -> dict[str, Any]:
    """Measure min-of-K mode fidelity & bimodal entropy at the exact symmetric fork state."""
    w = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
    w.clear_obstacles()
    w.set_food(0.0, 1.45)
    obs0 = w.get_obs().astype(np.float32)
    tracker = WorldSurpriseTracker(wm, horizon=8)
    x68, _, _, _ = _make_step_input(wm, tracker, None, np.zeros(4, dtype=np.float32), obs0, w.x)
    x68_t = torch.from_numpy(x68)

    # Generate clean ground-truth Mode R (+x, off=15) and Mode L (-x, off=6) 8-step chunks from identical init
    def _gt_chunk(direction: float) -> np.ndarray:
        w_gt = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
        w_gt.clear_obstacles()
        w_gt.set_food(4.0 * direction, 1.45)
        cpg = CPGController(spec)
        off = 15 if direction > 0 else 6
        acts = []
        o = w_gt.get_obs()
        for s in range(ACTION_HORIZON):
            o_cpg = o.copy()
            o_cpg[20] = direction
            a = np.array(cpg.act(o_cpg, s + off), dtype=np.float32)
            acts.append(a)
            o, _, _, _ = w_gt.step(a)
        return np.stack(acts, axis=0)

    c_right = torch.from_numpy(_gt_chunk(1.0))  # (8, 4)
    c_left = torch.from_numpy(_gt_chunk(-1.0))  # (8, 4)

    cond_flow = flow_policy.ctm(x68_t, adaptive_halt=True)
    cond_mse = mse_policy.ctm(x68_t, adaptive_halt=True)

    mse_pred = mse_policy.mse_head(cond_mse)
    mse_err_r = float(torch.sqrt(((mse_pred - c_right) ** 2).mean()).item())
    mse_err_l = float(torch.sqrt(((mse_pred - c_left) ** 2).mean()).item())

    g = torch.Generator().manual_seed(2026)
    noise = torch.randn((1, num_samples, CHUNK_DIM), generator=g, dtype=torch.float32)
    flow_cands = flow_policy.flow_head.sample(cond_flow, num_samples=num_samples, noise=noise)
    assert isinstance(flow_cands, torch.Tensor)
    d_r = torch.sqrt(((flow_cands - c_right.unsqueeze(0)) ** 2).mean(dim=(-2, -1)))
    d_l = torch.sqrt(((flow_cands - c_left.unsqueeze(0)) ** 2).mean(dim=(-2, -1)))
    flow_err_r = float(d_r.min().item())
    flow_err_l = float(d_l.min().item())

    p_r = float((d_r < d_l).float().mean().item())
    p_l = 1.0 - p_r
    entropy_bits = 0.0
    for p in (p_r, p_l):
        if p > 1e-9:
            entropy_bits -= p * math.log2(p)

    # K=6 coverage trials (how often a K=6 Fan spans both Mode R and Mode L)
    both_covered = 0
    for tr in range(num_trials):
        n6 = torch.randn((1, 6, CHUNK_DIM), generator=g, dtype=torch.float32)
        c6 = flow_policy.flow_head.sample(cond_flow, num_samples=6, noise=n6)
        assert isinstance(c6, torch.Tensor)
        dr6 = ((c6 - c_right.unsqueeze(0)) ** 2).mean(dim=(-2, -1))
        dl6 = ((c6 - c_left.unsqueeze(0)) ** 2).mean(dim=(-2, -1))
        is_r = dr6 < dl6
        if bool(is_r.any()) and bool((~is_r).any()):
            both_covered += 1

    return {
        "mse_right_rmse": round(mse_err_r, 4),
        "mse_left_rmse": round(mse_err_l, 4),
        "mse_mean_min_of_k": round(0.5 * (mse_err_r + mse_err_l), 4),
        "mse_entropy_bits": 0.0,
        "flow_min_of_k_right_rmse": round(flow_err_r, 4),
        "flow_min_of_k_left_rmse": round(flow_err_l, 4),
        "flow_mean_min_of_k": round(0.5 * (flow_err_r + flow_err_l), 4),
        "flow_mode_frac_right": round(p_r, 3),
        "flow_entropy_bits": round(entropy_bits, 4),
        "k6_both_modes_covered_rate": round(both_covered / float(num_trials), 3),
    }


@torch.no_grad()
def eval_inv2_heldout(
    flow_policy: EmbodiedPolicy,
    wm: Any,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate INV-2 adaptive tick stretching (T_hard > T_calm) and fixed-tick scaling (T=1->2->4->8) on held-out rollouts."""
    cpg = CPGController(spec)

    # 1. Held-out Calm 68-dim states: steady walking on canonical obstacle_course (steps 40..340)
    w_calm = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=spec)
    tr_calm = WorldSurpriseTracker(wm, horizon=8)
    obs = w_calm.get_obs().astype(np.float32)
    obs_prev: np.ndarray | None = None
    act_prev = np.zeros(ACTION_DIM, dtype=np.float32)
    calm_x68: list[np.ndarray] = []
    calm_chunks: list[np.ndarray] = []
    ep_acts_c: list[np.ndarray] = []
    ep_x68_c: list[np.ndarray] = []
    for s in range(360):
        x68, _, _, _ = _make_step_input(wm, tr_calm, obs_prev, act_prev, obs, w_calm.x)
        act = np.array(cpg.act(obs, s), dtype=np.float32)
        obs_next_raw, _, _, _ = w_calm.step(act)
        ep_x68_c.append(x68)
        ep_acts_c.append(act)
        obs_prev = obs
        obs = obs_next_raw.astype(np.float32)
        act_prev = act
    for t in range(40, 320):
        if abs(float(ep_x68_c[t][3])) < 0.09 and abs(float(ep_x68_c[t][-1])) < 0.35:
            calm_x68.append(ep_x68_c[t])
            calm_chunks.append(np.stack(ep_acts_c[t : t + ACTION_HORIZON], axis=0))

    # 2. Held-out Hard/Unstable 68-dim states: mid-episode ice/gravity/wall shock + fork states
    hard_x68: list[np.ndarray] = []
    hard_chunks: list[np.ndarray] = []
    for shock in ("ice_floor", "heavy_gravity", "low_gravity", "limb_weakened"):
        w_h = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=spec)
        tr_h = WorldSurpriseTracker(wm, horizon=8)
        obs = w_h.get_obs().astype(np.float32)
        obs_prev = None
        act_prev = np.zeros(ACTION_DIM, dtype=np.float32)
        ep_x: list[np.ndarray] = []
        ep_a: list[np.ndarray] = []
        for s in range(240):
            if s == 120:
                w_h.set_mutation(shock)
            x68, _, _, _ = _make_step_input(wm, tr_h, obs_prev, act_prev, obs, w_h.x)
            act = np.array(cpg.act(obs, s), dtype=np.float32)
            obs_next_raw, _, _, _ = w_h.step(act)
            ep_x.append(x68)
            ep_a.append(act)
            obs_prev = obs
            obs = obs_next_raw.astype(np.float32)
            act_prev = act
        for t in range(122, 185):
            hard_x68.append(ep_x[t])
            hard_chunks.append(np.stack(ep_a[t : t + ACTION_HORIZON], axis=0))

    x_calm_t = torch.from_numpy(np.stack(calm_x68[:200], axis=0))
    c_calm_t = torch.from_numpy(np.stack(calm_chunks[:200], axis=0))
    x_hard_t = torch.from_numpy(np.stack(hard_x68[:200], axis=0))
    c_hard_t = torch.from_numpy(np.stack(hard_chunks[:200], axis=0))

    # Adaptive halting on identical 68-dim pipeline
    aux_calm = flow_policy.ctm(x_calm_t, max_ticks=8, adaptive_halt=True, return_aux=True)
    aux_hard = flow_policy.ctm(x_hard_t, max_ticks=8, adaptive_halt=True, return_aux=True)
    t_calm = float(aux_calm["halt_ticks"].float().mean().item())
    t_hard = float(aux_hard["halt_ticks"].float().mean().item())
    cert_calm = float(aux_calm["final_certainty"].mean().item())
    cert_hard = float(aux_hard["final_certainty"].mean().item())

    # Fixed-tick scaling T=1->2->4->8 on combined held-out states with shared (x0, t_flow)
    x_eval = torch.cat([x_calm_t[:100], x_hard_t[:100]], dim=0)
    c_eval = torch.cat([c_calm_t[:100], c_hard_t[:100]], dim=0)
    g = torch.Generator().manual_seed(999)
    x0 = torch.randn((x_eval.shape[0], CHUNK_DIM), generator=g, dtype=torch.float32)
    t_flow = torch.rand((x_eval.shape[0], 1), generator=g, dtype=torch.float32)
    x1 = flow_policy.flow_head.standardize(c_eval)
    x_t = (1.0 - t_flow) * x0 + t_flow * x1
    v_tgt = x1 - x0

    fixed_tick_mse: dict[str, float] = {}
    for ticks in (1, 2, 4, 8):
        cond = flow_policy.ctm(x_eval, max_ticks=ticks, adaptive_halt=False)
        v_pred = flow_policy.flow_head.velocity(x_t, t_flow, cond)
        fixed_tick_mse[str(ticks)] = round(float(((v_pred - v_tgt) ** 2).mean().item()), 5)

    return {
        "n_calm": int(x_calm_t.shape[0]),
        "n_hard": int(x_hard_t.shape[0]),
        "t_calm_mean": round(t_calm, 3),
        "t_hard_mean": round(t_hard, 3),
        "stretch_ratio": round(t_hard / max(1e-6, t_calm), 3),
        "cert_calm_mean": round(cert_calm, 4),
        "cert_hard_mean": round(cert_hard, 4),
        "fixed_tick_flow_mse": fixed_tick_mse,
        "adaptive_stretch_passed": bool(t_hard > t_calm + 0.4),
        "fixed_tick_scaling_passed": bool(fixed_tick_mse["8"] < fixed_tick_mse["1"] and fixed_tick_mse["4"] < fixed_tick_mse["1"]),
    }


def bench_cpu_latency_and_onnx(
    flow_policy: EmbodiedPolicy,
    wm: Any,
    spec: dict[str, Any],
    onnx_path: Path,
    *,
    iters: int = 200,
) -> dict[str, Any]:
    """Benchmark single-step CPU latency (EmbodiedSyncCTM + 4-step Flow(K=6) + H=8 M6 MPC) on steady gait."""
    torch.set_num_threads(1)
    flow_policy.eval()
    wm.eval()
    cpg = CPGController(spec)
    w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=spec)
    tracker = WorldSurpriseTracker(wm, horizon=8)
    obs = w.get_obs().astype(np.float32)
    obs_prev: np.ndarray | None = None
    act_prev = np.zeros(4, dtype=np.float32)
    for s in range(45):
        _make_step_input(wm, tracker, obs_prev, act_prev, obs, w.x)
        act = np.array(cpg.act(obs, s), dtype=np.float32)
        obs_prev = obs
        obs = w.step(act)[0].astype(np.float32)
        act_prev = act
    x68, z_t, r1, surp = _make_step_input(wm, tracker, obs_prev, act_prev, obs, w.x)
    noise = torch.randn((1, 6, CHUNK_DIM), dtype=torch.float32)

    # Warmup
    for _ in range(15):
        flow_policy.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, return_stages=False)

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = flow_policy.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, return_stages=False)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    k1_times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = flow_policy.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=1, use_mpc=False, noise=noise[:, :1, :], return_stages=False)
        t1 = time.perf_counter()
        k1_times_ms.append((t1 - t0) * 1000.0)

    onnx_parity: dict[str, Any] = {"onnxruntime_installed": importlib.util.find_spec("onnxruntime") is not None}
    if onnx_parity["onnxruntime_installed"] and onnx_path.exists():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path))
        x_t = torch.from_numpy(x68).unsqueeze(0)
        with torch.no_grad():
            aux = flow_policy.ctm(x_t, max_ticks=8, adaptive_halt=False, return_aux=True)
            pt_chunks = flow_policy.flow_head.sample(aux["cond"], num_samples=6, noise=noise)
            assert isinstance(pt_chunks, torch.Tensor)
            pt_certs = aux["certainties"]
        ort_chunks, ort_certs, _ = sess.run(None, {"x68": x_t.numpy(), "noise": noise.numpy()})
        onnx_parity["chunks_max_abs_diff"] = float(np.max(np.abs(pt_chunks.numpy() - ort_chunks)))
        onnx_parity["certs_max_abs_diff"] = float(np.max(np.abs(pt_certs.numpy() - ort_certs)))

    return {
        "iters": iters,
        "mean_step_ms": round(float(np.mean(times_ms)), 3),
        "p95_step_ms": round(float(np.percentile(times_ms, 95)), 3),
        "k1_mean_step_ms": round(float(np.mean(k1_times_ms)), 3),
        "onnx_parity": onnx_parity,
    }


def eval_standard_course_progress(
    flow_policy: EmbodiedPolicy,
    wm: Any,
    spec: dict[str, Any],
    *,
    steps: int = 180,
) -> dict[str, Any]:
    """Verify Flow+MPC(K=6) walks forward cleanly on standard obstacle_course."""
    w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=spec)
    tracker = WorldSurpriseTracker(wm, horizon=8)
    obs = w.get_obs().astype(np.float32)
    obs_prev: np.ndarray | None = None
    act_prev = np.zeros(ACTION_DIM, dtype=np.float32)
    g = torch.Generator().manual_seed(42)
    cached_chunk: np.ndarray | None = None
    ptr = 0
    ticks: list[int] = []
    for _ in range(steps):
        x68, z_t, r1, surp = _make_step_input(wm, tracker, obs_prev, act_prev, obs, w.x)
        if cached_chunk is None or ptr >= 4:
            noise = torch.randn((1, 6, CHUNK_DIM), generator=g, dtype=torch.float32)
            out = flow_policy.act_with_mpc(wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise)
            cached_chunk = out["chunk"].cpu().numpy()
            ticks.append(out["halt_ticks"])
            ptr = 0
        act = cached_chunk[ptr]
        ptr += 1
        obs_next, _, _, _ = w.step(act)
        obs_prev = obs
        obs = obs_next.astype(np.float32)
        act_prev = act.astype(np.float32)

    return {
        "steps": steps,
        "final_x": round(float(w.x), 3),
        "upright": bool(abs(w.theta) < 0.8),
        "mean_ticks": round(float(np.mean(ticks)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate M7 EmbodiedSyncCTM + 4-Step Flow Policy")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "out" / "checkpoints" / "embodied_policy_seed42.pt",
    )
    parser.add_argument(
        "--world-checkpoint",
        type=Path,
        default=REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42.pt",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "out" / "M7_embodied_policy_eval.json",
    )
    parser.add_argument("--num-fork-episodes", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)

    flow_policy, mse_policy, meta = load_embodied_checkpoint(args.checkpoint)
    assert mse_policy is not None, "Checkpoint must include matched MSE baseline"
    wm, _ = load_world_checkpoint(args.world_checkpoint)
    flow_policy.eval()
    mse_policy.eval()
    wm.eval()
    spec = load_spec()

    print(f"=== M7 EmbodiedSyncCTM + 4-Step Flow Evaluation ({args.checkpoint.name}) ===")
    print(
        f"  FlowPolicy params={flow_policy.count_parameters():,}, "
        f"MSEBaseline params={mse_policy.count_parameters():,}, "
        f"tau={flow_policy.ctm.config.default_certainty_threshold:.2f}, "
        f"overlap={meta.get('dataset', {}).get('zero_leakage_overlap', 'n/a')}"
    )

    print(f"\n[1] Held-Out Alternating Wall-Blocked Multimodal Forks (N={args.num_fork_episodes}):")
    ablation: dict[str, Any] = {}
    for variant in ("MSE", "MSE+MPC", "Flow(K=1)", "Flow+MPC(K=6)"):
        eps = [
            run_fork_episode(
                variant=variant,
                ep_idx=i,
                flow_policy=flow_policy,
                mse_policy=mse_policy,
                wm=wm,
                spec=spec,
                seed=42,
            )
            for i in range(args.num_fork_episodes)
        ]
        succ = sum(1 for r in eps if r["escaped"]) / len(eps)
        front_succ = sum(1 for r in eps if r["blocked_side"] == "front" and r["escaped"]) / max(1, sum(1 for r in eps if r["blocked_side"] == "front"))
        rear_succ = sum(1 for r in eps if r["blocked_side"] == "rear" and r["escaped"]) / max(1, sum(1 for r in eps if r["blocked_side"] == "rear"))
        mean_t = float(np.mean([r["mean_ticks"] for r in eps]))
        ablation[variant] = {
            "success_rate": round(succ, 4),
            "front_blocked_success": round(front_succ, 4),
            "rear_blocked_success": round(rear_succ, 4),
            "mean_ticks": round(mean_t, 2),
            "episodes": eps,
        }
        print(
            f"  {variant:14s} | success={succ*100:5.1f}% "
            f"(front_wall={front_succ*100:5.1f}%, rear_wall={rear_succ*100:5.1f}%) "
            f"| mean_ticks={mean_t:.2f}"
        )

    print("\n[2] Fork-State min-of-K Mode Fidelity & Bimodal Entropy:")
    fork_metrics = eval_fork_mode_fidelity_and_entropy(flow_policy, mse_policy, wm, spec)
    print(
        f"  MSE  min-of-K={fork_metrics['mse_mean_min_of_k']:.4f}, entropy={fork_metrics['mse_entropy_bits']:.3f} bits"
    )
    print(
        f"  Flow min-of-K={fork_metrics['flow_mean_min_of_k']:.4f} "
        f"(R={fork_metrics['flow_min_of_k_right_rmse']:.4f}, L={fork_metrics['flow_min_of_k_left_rmse']:.4f}), "
        f"entropy={fork_metrics['flow_entropy_bits']:.3f} bits, "
        f"K=6 both-modes={fork_metrics['k6_both_modes_covered_rate']*100:.1f}%"
    )

    print("\n[3] INV-2 Adaptive Tick Stretching (Identical 68-dim Inputs) & Fixed-Tick Scaling:")
    inv2_metrics = eval_inv2_heldout(flow_policy, wm, spec)
    print(
        f"  Adaptive: T_calm={inv2_metrics['t_calm_mean']:.3f} (cert={inv2_metrics['cert_calm_mean']:.3f}) "
        f"-> T_hard={inv2_metrics['t_hard_mean']:.3f} (cert={inv2_metrics['cert_hard_mean']:.3f}), "
        f"ratio={inv2_metrics['stretch_ratio']:.2f}x"
    )
    print(f"  Fixed T=1->2->4->8 Flow MSE: {inv2_metrics['fixed_tick_flow_mse']}")

    print("\n[4] Differentiable Credit Assignment (`latent_gradient_refine`) & Standard Walk:")
    w_wall = PhysWorld(mode="food_chase", mutation="standard", seed=42, spec=spec)
    w_wall.clear_obstacles()
    w_wall.add_obstacle(0.85, 0.0, 0.70, 0.24)
    obs_w = torch.from_numpy(w_wall.get_obs().astype(np.float32))
    z0_w = wm.encode(obs_w, obs_w)
    _, grad_info = latent_gradient_refine(wm, z0_w, torch.zeros(ACTION_HORIZON, ACTION_DIM), obs_w)
    std_walk = eval_standard_course_progress(flow_policy, wm, spec)
    print(
        f"  latent_gradient_refine: grad_norm={grad_info['first_grad_norm']:.3f}, "
        f"cost_drop={grad_info['cost_drop']:.4f} ({grad_info['init_cost']:.4f} -> {grad_info['final_cost']:.4f})"
    )
    print(f"  Standard obstacle_course (180 steps): final_x={std_walk['final_x']}m, upright={std_walk['upright']}")

    print("\n[5] CPU Step Latency (< 2.0 ms) & ONNX Parity:")
    onnx_path = args.checkpoint.with_suffix(".onnx")
    perf = bench_cpu_latency_and_onnx(flow_policy, wm, spec, onnx_path)
    print(
        f"  mean={perf['mean_step_ms']:.3f} ms/step, p95={perf['p95_step_ms']:.3f} ms/step | "
        f"onnx={perf['onnx_parity']}"
    )

    gate_ablation = (
        ablation["Flow+MPC(K=6)"]["success_rate"] >= 0.80
        and ablation["Flow+MPC(K=6)"]["success_rate"] > ablation["Flow(K=1)"]["success_rate"] + 0.15
        and ablation["Flow+MPC(K=6)"]["success_rate"] > ablation["MSE+MPC"]["success_rate"] + 0.40
        and ablation["Flow+MPC(K=6)"]["success_rate"] > ablation["MSE"]["success_rate"] + 0.40
    )
    gate_multimodal = (
        fork_metrics["flow_mean_min_of_k"] < fork_metrics["mse_mean_min_of_k"] * 0.65
        and fork_metrics["flow_entropy_bits"] >= 0.65
    )
    gate_inv2 = inv2_metrics["adaptive_stretch_passed"] and inv2_metrics["fixed_tick_scaling_passed"]
    gate_credit = grad_info["first_grad_norm"] > 1e-4 and grad_info["cost_drop"] > 0.0
    gate_cpu = perf["mean_step_ms"] < 2.0

    print("\n=== M7 VERIFICATION GATES (INV-1 / INV-2 / INV-7) ===")
    print(f"  [{'PASS' if gate_ablation else 'FAIL'}] 2x2 Ablation: Flow+MPC(K=6) >> Flow(K=1) >> MSE+MPC / MSE")
    print(f"  [{'PASS' if gate_multimodal else 'FAIL'}] Fork min-of-K Mode Fidelity & Bimodal Entropy >= 0.65 bits")
    print(f"  [{'PASS' if gate_inv2 else 'FAIL'}] INV-2 Adaptive Stretch (T_hard > T_calm) & T=1->2->4->8 Scaling")
    print(f"  [{'PASS' if gate_credit else 'FAIL'}] AC-2 Differentiable Latent Gradient Credit Assignment")
    print(f"  [{'PASS' if gate_cpu else 'FAIL'}] INV-1 CPU Step Latency < 2.0 ms ({perf['mean_step_ms']:.3f} ms)")

    report = {
        "checkpoint": str(args.checkpoint.relative_to(REPO_ROOT)).replace("\\", "/"),
        "ablation_2x2": {k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in ablation.items()},
        "fork_mode_fidelity": fork_metrics,
        "inv2": inv2_metrics,
        "latent_gradient_refine": grad_info,
        "standard_course": std_walk,
        "performance": perf,
        "gates": {
            "ablation_2x2": gate_ablation,
            "multimodal_fidelity_entropy": gate_multimodal,
            "inv2_stretch_and_scaling": gate_inv2,
            "credit_assignment_grad": gate_credit,
            "cpu_under_2ms": gate_cpu,
        },
        "all_passed": bool(gate_ablation and gate_multimodal and gate_inv2 and gate_credit and gate_cpu),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
