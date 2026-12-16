"""Train M7 EmbodiedSyncCTM + 4-Step Flow Matching (2-Rectify Reflow) & Matched MSE Baseline.

Verification / run command:
    /home/owner/.venvs/haguruma/bin/python scripts/train_embodied_policy.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haguruma.models.embodied_ctm import (  # noqa: E402
    EMBODIED_INPUT_DIM,
    EmbodiedPolicy,
    EmbodiedSyncCTMConfig,
    MSEEmbodiedPolicy,
    build_embodied_input_68_np,
    compute_embodied_ctm_flow_loss,
    export_onnx,
    extract_z_ctx_np,
    save_browser_weights_json,
    save_checkpoint,
)
from haguruma.models.flow_action_head import (  # noqa: E402
    ACTION_DIM,
    ACTION_HORIZON,
    CHUNK_DIM,
    FlowActionConfig,
    export_flow_head_onnx,
)
from haguruma.models.latent_world import (  # noqa: E402
    LatentWorldModel,
    WorldSurpriseTracker,
    load_checkpoint as load_world_checkpoint,
    transition_hash,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402
from haguruma.phys_env.world import _clamp  # noqa: E402


def _make_low_step_obstacles(
    rng: random.Random,
    canonical_course: list[dict[str, float]],
    *,
    allow_flat: bool = True,
    max_height: float = 0.048,
) -> list[dict[str, float]]:
    """Procedural terrain strictly within frozen M6's calibrated envelope (h <= 0.048)."""
    canon_sig = [(round(ob["x"], 3), round(ob["w"], 3), round(ob["h"], 3)) for ob in canonical_course]
    while True:
        layout: list[dict[str, float]] = []
        if allow_flat and rng.random() < 0.30:
            pass
        else:
            cursor = rng.uniform(-2.2, 1.5)
            n_blocks = rng.randint(5, 14)
            for _ in range(n_blocks):
                w = rng.uniform(0.75, 1.90)
                h = rng.uniform(0.022, max_height)
                layout.append({"x": cursor, "y": 0.0, "w": w, "h": h})
                cursor += w + rng.uniform(0.95, 2.4)
        sig = [(round(ob["x"], 3), round(ob["w"], 3), round(ob["h"], 3)) for ob in layout]
        if sig != canon_sig:
            return layout


def _collect_m6_canonical_hashes(spec: dict[str, Any], steps: int = 1500) -> set[str]:
    """Canonical M5/M6 held-out transitions + held-out multimodal fork transitions for zero-leakage audit."""
    cpg = CPGController(spec)
    hashes: set[str] = set()
    for mode in ("obstacle_course", "food_chase"):
        w = PhysWorld(mode=mode, mutation="standard", seed=42, spec=spec)
        obs = w.get_obs()
        for s in range(steps):
            act = cpg.act(obs, s)
            obs_next, _, _, _ = w.step(act)
            hashes.add(transition_hash(obs, act, obs_next))
            obs = obs_next

    # Also hash alternating wall-blocked fork eval starting configs
    for ep in range(20):
        w = PhysWorld(mode="food_chase", mutation="standard", seed=9000 + ep, spec=spec)
        w.clear_obstacles()
        if ep % 2 == 0:
            w.add_obstacle(0.85, 0.0, 0.70, 0.24)
        else:
            w.add_obstacle(-1.20, 0.0, 0.70, 0.24)
        w.set_food(0.0, 1.45)
        obs = w.get_obs()
        obs_cpg = obs.copy()
        obs_cpg[20] = -1.0 if ep % 2 == 0 else 1.0
        off = 6 if ep % 2 == 0 else 15
        for s in range(60):
            act = cpg.act(obs_cpg, s + off)
            obs_next, _, _, _ = w.step(act)
            hashes.add(transition_hash(obs, act, obs_next))
            obs = obs_next
            obs_cpg = obs.copy()
            obs_cpg[20] = -1.0 if ep % 2 == 0 else 1.0
    return hashes


def _step_world_with_tracker(
    wm: LatentWorldModel,
    tracker: WorldSurpriseTracker,
    obs_prev: np.ndarray | None,
    act_prev: np.ndarray,
    obs_curr: np.ndarray,
    x_now: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute causal z_ctx and 68-dim input matching live WorldSurpriseTracker semantics."""
    if obs_prev is None:
        z_t = tracker.push_initial(obs_curr, x0=x_now)
        r1 = torch.zeros_like(z_t)
        surp = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
    else:
        # Match WorldSurpriseTracker residual & z_ctx computation cleanly
        with torch.no_grad():
            o_prev_t = torch.from_numpy(obs_prev.astype(np.float32))
            o_curr_t = torch.from_numpy(obs_curr.astype(np.float32))
            a_prev_t = torch.from_numpy(act_prev.astype(np.float32))
            last_entry = tracker._buf[-1]
            z_prev = torch.as_tensor(last_entry["z"], dtype=torch.float32)
            z_pred1 = wm.predict_next(z_prev, a_prev_t)
            z_tgt = wm.encode_target(o_curr_t, o_prev_t)
            r1 = z_tgt - z_pred1
        surp = tracker.observe_transition(act_prev, obs_curr, x_now=x_now)
        z_t = torch.as_tensor(tracker._buf[-1]["z"], dtype=torch.float32)

    z_ctx = extract_z_ctx_np(
        z_t.detach().cpu().numpy(),
        r1.detach().cpu().numpy(),
        surp,
    )
    x68 = build_embodied_input_68_np(obs_curr, act_prev, z_ctx)
    return x68, z_t.detach().cpu().numpy(), surp


def collect_embodied_dataset(
    wm: LatentWorldModel,
    spec: dict[str, Any],
    *,
    num_walk_episodes: int,
    num_fork_episodes: int,
    num_recovery_episodes: int,
    steps_per_episode: int,
    seed: int,
    heldout_hashes: set[str],
) -> dict[str, Any]:
    """Collect disjoint training dataset strictly within M6 calibrated gait & terrain envelope."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    x68_all: list[np.ndarray] = []
    chunks_all: list[np.ndarray] = []
    is_fork_all: list[bool] = []
    is_hard_all: list[bool] = []
    overlap_count = 0
    total_transitions = 0

    def _run_episode(kind: str, ep_idx: int) -> None:
        nonlocal overlap_count, total_transitions
        w = PhysWorld(mode="food_chase", mutation="standard", seed=seed * 100 + ep_idx + 11, spec=spec)
        w.clear_obstacles()
        if kind != "fork":
            for ob in _make_low_step_obstacles(rng, spec["course_obstacles"], allow_flat=(kind == "walk"), max_height=0.048):
                w.add_obstacle(ob["x"], ob["y"], ob["w"], ob["h"])
        else:
            # Fork terrain: flat or low step <= 0.042 away from start
            if rng.random() < 0.45:
                for ob in _make_low_step_obstacles(rng, spec["course_obstacles"], allow_flat=False, max_height=0.042):
                    if ob["x"] > 1.8 or ob["x"] + ob["w"] < -1.8:
                        w.add_obstacle(ob["x"], ob["y"], ob["w"], ob["h"])

        cpg = CPGController(spec)
        # Strictly within M6 calibrated gait envelope: knee_lift in [0.25, 0.31], freq in [2.35, 2.65]
        cpg.knee_lift = rng.uniform(0.25, 0.31)
        cpg.freq_hz = rng.uniform(2.35, 2.65)

        if kind == "recovery":
            # Mild-to-moderate pitch / velocity / joint perturbations for hard stability cases
            w.theta = rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.42)
            w.omega = rng.uniform(-1.6, 1.6)
            w.vx = rng.uniform(-0.45, 0.55)
            w.y += rng.uniform(0.01, 0.05)
            qs = list((w.q0, w.q1, w.q2, w.q3))
            for j in range(4):
                qs[j] = _clamp(qs[j] + rng.uniform(-0.18, 0.18), w.q_min[j] + 0.05, w.q_max[j] - 0.05)
            w.q0, w.q1, w.q2, w.q3 = qs
        elif kind == "walk":
            w.x = rng.uniform(-1.2, 4.0)
            surf_h = max(w._surface_height_at(w.x - 0.35), w._surface_height_at(w.x), w._surface_height_at(w.x + 0.35))
            w.y = surf_h + w.init_y + rng.uniform(-0.004, 0.012)
            w.theta = rng.uniform(-0.06, 0.06)

        # Fork mode deterministically alternates 50% right (+1) and 50% left (-1)
        walk_dir = (1.0 if ep_idx % 2 == 0 else -1.0) if kind == "fork" else rng.choice([-1.0, 1.0])
        if kind == "fork":
            w.set_food(w.x, 1.45)
        else:
            fx = _clamp(w.x + walk_dir * rng.uniform(3.2, 6.5), w.min_x + 1.0, w.max_x - 1.0)
            w.set_food(fx, rng.uniform(0.72, 1.05))

        tracker = WorldSurpriseTracker(wm, horizon=8)
        obs0 = w.get_obs().astype(np.float32)
        act_prev = np.zeros(ACTION_DIM, dtype=np.float32)
        x68_0, _, surp0 = _step_world_with_tracker(wm, tracker, None, act_prev, obs0, w.x)

        ep_x68: list[np.ndarray] = [x68_0]
        ep_acts: list[np.ndarray] = []
        ep_hard: list[bool] = [kind == "recovery"]

        obs_curr = obs0
        # Fork episodes start Mode R at phase offset 15 (+dx immediately) and Mode L at 6 (-dx immediately)
        if kind == "fork":
            step_offset = 15 if walk_dir > 0 else 6
        else:
            step_offset = rng.randint(0, 120)

        for s in range(steps_per_episode):
            if kind == "fork":
                # Keep rel_food_x = 0.0 in recorded observation while generating clean directional CPG gait
                w.set_food(w.x, 1.45)
                obs_curr = w.get_obs().astype(np.float32)
                ep_x68[-1][:28] = obs_curr
                obs_for_cpg = obs_curr.copy()
                obs_for_cpg[20] = 1.0 if walk_dir > 0 else -1.0
                act = np.array(cpg.act(obs_for_cpg, s + step_offset), dtype=np.float32)
            else:
                if s > 0 and s % 150 == 0 and rng.random() < 0.4:
                    walk_dir = -walk_dir
                    fx = _clamp(w.x + walk_dir * rng.uniform(3.0, 6.0), w.min_x + 1.0, w.max_x - 1.0)
                    w.set_food(fx, rng.uniform(0.72, 1.05))
                    obs_curr = w.get_obs().astype(np.float32)
                    ep_x68[-1][:28] = obs_curr
                act = np.array(cpg.act(obs_curr, s + step_offset), dtype=np.float32)
                if kind == "recovery" and s % 45 == 15:
                    # Brief motor disturbance so policy learns unstable states too
                    act = np.clip(act + np_rng.normal(0.0, 0.22, size=4).astype(np.float32), -1.0, 1.0)

            obs_next_raw, _, _, _ = w.step(act)
            obs_next = obs_next_raw.astype(np.float32)
            total_transitions += 1
            if transition_hash(obs_curr, act, obs_next) in heldout_hashes:
                overlap_count += 1

            ep_acts.append(act)
            x68_next, _, surp_next = _step_world_with_tracker(wm, tracker, obs_curr, act, obs_next, w.x)
            is_unstable = (
                abs(float(obs_next[3])) > 0.20
                or abs(float(obs_next[5])) > 1.15
                or abs(float(obs_next[18])) + abs(float(obs_next[19])) > 0.16
                or float(surp_next["z_score"]) >= 2.2
            )
            ep_x68.append(x68_next)
            ep_hard.append(is_unstable)
            obs_curr = obs_next

        # Slice into H=8 action chunks (duplicate t=0 fork decision slightly to sharpen t=0 bimodality)
        max_t = len(ep_acts) - ACTION_HORIZON + 1
        for t in range(max_t):
            chunk = np.stack(ep_acts[t : t + ACTION_HORIZON], axis=0)  # (8, 4)
            repeats = 4 if (kind == "fork" and t == 0) else 1
            for _ in range(repeats):
                x68_all.append(ep_x68[t])
                chunks_all.append(chunk)
                is_fork_all.append(kind == "fork")
                is_hard_all.append(bool(ep_hard[t] or (kind == "fork")))

    for i in range(num_walk_episodes):
        _run_episode("walk", i)
    for i in range(num_fork_episodes):
        _run_episode("fork", i)
    for i in range(num_recovery_episodes):
        _run_episode("recovery", i)

    return {
        "x68": np.stack(x68_all, axis=0).astype(np.float32),
        "chunks": np.stack(chunks_all, axis=0).astype(np.float32),
        "is_fork": np.array(is_fork_all, dtype=bool),
        "is_hard": np.array(is_hard_all, dtype=bool),
        "overlap_count": overlap_count,
        "total_transitions": total_transitions,
    }


@torch.no_grad()
def evaluate_tick_scaling_and_adaptive_stretch(
    policy: EmbodiedPolicy,
    val_x68: torch.Tensor,
    val_chunks: torch.Tensor,
    val_calm_mask: torch.Tensor,
    val_hard_mask: torch.Tensor,
    *,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify INV-2 fixed-tick scaling (T=1->2->4->8) AND adaptive stretching on identical 68-dim inputs."""
    policy.eval()
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn((val_x68.shape[0], CHUNK_DIM), generator=g, dtype=torch.float32)
    t_flow = torch.rand((val_x68.shape[0], 1), generator=g, dtype=torch.float32)

    x1 = policy.flow_head.standardize(val_chunks)
    x_t = (1.0 - t_flow) * x0 + t_flow * x1
    v_tgt = x1 - x0

    tick_losses: dict[int, float] = {}
    for ticks in (1, 2, 4, 8):
        cond = policy.ctm(val_x68, max_ticks=ticks, adaptive_halt=False)
        v_pred = policy.flow_head.velocity(x_t, t_flow, cond)
        tick_losses[ticks] = float(((v_pred - v_tgt) ** 2).mean().item())

    aux_calm = policy.ctm(val_x68[val_calm_mask], max_ticks=8, adaptive_halt=True, return_aux=True)
    aux_hard = policy.ctm(val_x68[val_hard_mask], max_ticks=8, adaptive_halt=True, return_aux=True)
    t_calm = float(aux_calm["halt_ticks"].float().mean().item())
    t_hard = float(aux_hard["halt_ticks"].float().mean().item())
    c_calm = float(aux_calm["final_certainty"].mean().item())
    c_hard = float(aux_hard["final_certainty"].mean().item())

    return {
        "tick_losses": tick_losses,
        "t_calm_mean": t_calm,
        "t_hard_mean": t_hard,
        "stretch_ratio": t_hard / max(1e-6, t_calm),
        "cert_calm_mean": c_calm,
        "cert_hard_mean": c_hard,
        "scaling_monotonic": tick_losses[8] < tick_losses[1] and tick_losses[4] <= tick_losses[2] + 1e-4,
        "adaptive_stretched": t_hard > t_calm + 0.4,
    }


@torch.no_grad()
def measure_straightness_discrepancy(
    policy: EmbodiedPolicy,
    x68_sample: torch.Tensor,
    *,
    seed: int = 77,
) -> float:
    """Measure L2 gap between 4-step Euler and 16-step Euler ODE integration (lower = straighter flow)."""
    policy.eval()
    g = torch.Generator().manual_seed(seed)
    cond = policy.ctm(x68_sample, max_ticks=8, adaptive_halt=False)
    noise = torch.randn((x68_sample.shape[0], 1, CHUNK_DIM), generator=g, dtype=torch.float32)
    c4 = policy.flow_head.sample(cond, num_samples=1, n_steps=4, noise=noise)
    c16 = policy.flow_head.sample(cond, num_samples=1, n_steps=16, noise=noise)
    assert isinstance(c4, torch.Tensor) and isinstance(c16, torch.Tensor)
    return float(torch.sqrt(((c4 - c16) ** 2).mean()).item())


def train_embodied_policies(
    *,
    seed: int = 42,
    stage1_steps: int = 1600,
    reflow_steps: int = 900,
    mse_steps: int = 1400,
    batch_size: int = 256,
    world_ckpt: Path = REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42.pt",
    out_dir: Path = REPO_ROOT / "out" / "checkpoints",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    spec = load_spec()
    wm, _ = load_world_checkpoint(world_ckpt)
    wm.eval()

    heldout_hashes = _collect_m6_canonical_hashes(spec, steps=1500)
    print(f"[1/6] Collecting disjoint training & validation data (heldout_hashes={len(heldout_hashes)})...")
    train_data = collect_embodied_dataset(
        wm,
        spec,
        num_walk_episodes=44,
        num_fork_episodes=36,
        num_recovery_episodes=26,
        steps_per_episode=110,
        seed=seed + 200,
        heldout_hashes=heldout_hashes,
    )
    val_data = collect_embodied_dataset(
        wm,
        spec,
        num_walk_episodes=10,
        num_fork_episodes=10,
        num_recovery_episodes=10,
        steps_per_episode=90,
        seed=seed + 6000,
        heldout_hashes=heldout_hashes,
    )
    if train_data["overlap_count"] != 0 or val_data["overlap_count"] != 0:
        raise RuntimeError(
            f"Zero-leakage audit failed: train_overlap={train_data['overlap_count']}, val_overlap={val_data['overlap_count']}"
        )

    x_train = torch.from_numpy(train_data["x68"])
    c_train = torch.from_numpy(train_data["chunks"])
    hard_train = torch.from_numpy(train_data["is_hard"])
    n_train = x_train.shape[0]

    x_val = torch.from_numpy(val_data["x68"])
    c_val = torch.from_numpy(val_data["chunks"])
    val_hard_mask = torch.from_numpy(val_data["is_hard"])
    val_calm_mask = ~val_hard_mask
    print(
        f"  train_samples={n_train} (hard={int(hard_train.sum())}, fork={int(train_data['is_fork'].sum())}), "
        f"val_samples={x_val.shape[0]}, zero_overlap=0/{train_data['total_transitions'] + val_data['total_transitions']}"
    )

    # Fit input (68-dim) and action-chunk (32-dim) standardization strictly on train split
    in_mean = x_train.mean(dim=0)
    in_std = x_train.std(dim=0).clamp(min=0.05)
    c_flat = c_train.reshape(n_train, CHUNK_DIM)
    act_mean = c_flat.mean(dim=0)
    act_std = c_flat.std(dim=0).clamp(min=0.05)

    ctm_cfg = EmbodiedSyncCTMConfig(default_certainty_threshold=0.84)
    flow_cfg = FlowActionConfig(d_cond=ctm_cfg.d_model)
    policy = EmbodiedPolicy(ctm_cfg, flow_cfg)
    policy.ctm.set_input_stats(in_mean, in_std)
    policy.flow_head.set_action_stats(act_mean, act_std)

    print(f"[2/6] Stage 1: Training EmbodiedSyncCTM + FlowActionHead ({policy.count_parameters():,} params) for {stage1_steps} steps...")
    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage1_steps, eta_min=3e-4)

    policy.train()
    stage1_hist: list[dict[str, Any]] = []
    for step in range(1, stage1_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,))
        xb = x_train[idx]
        cb = c_train[idx]
        # Slightly upweight recovery/hard cases so CTM learns multi-tick refinement cleanly
        sw = torch.where(hard_train[idx], torch.full((batch_size,), 1.35), torch.ones(batch_size))

        opt.zero_grad(set_to_none=True)
        loss, stats = compute_embodied_ctm_flow_loss(
            policy.ctm,
            policy.flow_head,
            xb,
            cb,
            sample_weights=sw,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 400 == 0 or step == stage1_steps:
            lp = [round(v, 4) for v in stats["loss_per_tick"]]
            print(f"  step {step:4d}/{stage1_steps} | loss={stats['total_loss']:.4f} | flow={stats['flow_loss']:.4f} | cert={stats['cert_loss']:.4f} | T1/8={lp[0]:.4f}->{lp[-1]:.4f}")
            stage1_hist.append({"step": step, **stats})

    gap_before = measure_straightness_discrepancy(policy, x_val[:256])
    print(f"  Stage 1 ODE 4-step vs 16-step RMSE: {gap_before:.5f}")

    # Generate 2-Rectify (Reflow) synthetic couplings
    print(f"[3/6] Generating 2-Rectify (Reflow) couplings and fine-tuning for {reflow_steps} steps...")
    policy.eval()
    reflow_x0_list: list[torch.Tensor] = []
    reflow_x1_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n_train, 512):
            end = min(n_train, start + 512)
            xb = x_train[start:end]
            cond_b = policy.ctm(xb, max_ticks=8, adaptive_halt=False)
            x0_b = torch.randn((xb.shape[0], 1, CHUNK_DIM), dtype=torch.float32)
            _, x1_std_b = policy.flow_head.sample(
                cond_b,
                num_samples=1,
                n_steps=16,
                noise=x0_b,
                return_std_final=True,
            )
            reflow_x0_list.append(x0_b.squeeze(1))
            reflow_x1_list.append(x1_std_b.squeeze(1))
    reflow_x0 = torch.cat(reflow_x0_list, dim=0)
    reflow_x1 = torch.cat(reflow_x1_list, dim=0)
    real_x1_std = policy.flow_head.standardize(c_train)

    opt2 = torch.optim.AdamW(policy.parameters(), lr=9.0e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=reflow_steps, eta_min=1.5e-4)
    policy.train()
    for step in range(1, reflow_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,))
        xb = x_train[idx]
        use_reflow = torch.rand((batch_size, 1)) < 0.70
        x0_mix = torch.where(use_reflow, reflow_x0[idx], torch.randn((batch_size, CHUNK_DIM)))
        x1_mix = torch.where(use_reflow, reflow_x1[idx], real_x1_std[idx])
        sw = torch.where(hard_train[idx], torch.full((batch_size,), 1.35), torch.ones(batch_size))

        opt2.zero_grad(set_to_none=True)
        loss, stats = compute_embodied_ctm_flow_loss(
            policy.ctm,
            policy.flow_head,
            xb,
            x1_mix,
            x0=x0_mix,
            sample_weights=sw,
            is_standardized=True,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt2.step()
        sched2.step()

        if step == 1 or step % 300 == 0 or step == reflow_steps:
            lp = [round(v, 4) for v in stats["loss_per_tick"]]
            print(f"  reflow {step:4d}/{reflow_steps} | loss={stats['total_loss']:.4f} | flow={stats['flow_loss']:.4f} | T1/8={lp[0]:.4f}->{lp[-1]:.4f}")

    gap_after = measure_straightness_discrepancy(policy, x_val[:256])
    print(f"  Stage 2 ODE 4-step vs 16-step RMSE: {gap_before:.5f} -> {gap_after:.5f}")

    # Calibrate certainty threshold tau strictly on validation split
    policy.eval()
    with torch.no_grad():
        val_aux_calm = policy.ctm(x_val[val_calm_mask], max_ticks=8, adaptive_halt=False, return_aux=True)
        val_aux_hard = policy.ctm(x_val[val_hard_mask], max_ticks=8, adaptive_halt=False, return_aux=True)
        c_calm_grid = val_aux_calm["certainties"].mean(dim=0).tolist()
        c_hard_grid = val_aux_hard["certainties"].mean(dim=0).tolist()
        print(f"  val cert curve calm={[round(v,3) for v in c_calm_grid]}", flush=True)
        print(f"  val cert curve hard={[round(v,3) for v in c_hard_grid]}", flush=True)
        best_tau = 0.80
        best_score = -1e9
        for cand_tau in [0.64, 0.68, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88]:
            policy.ctm.config = EmbodiedSyncCTMConfig(
                **{**policy.ctm.config.to_dict(), "default_certainty_threshold": cand_tau}
            )
            m_cal = evaluate_tick_scaling_and_adaptive_stretch(
                policy, x_val, c_val, val_calm_mask, val_hard_mask
            )
            gap_t = m_cal["t_hard_mean"] - m_cal["t_calm_mean"]
            pen = 0.0
            if m_cal["t_calm_mean"] > 4.2:
                pen += (m_cal["t_calm_mean"] - 4.2) * 2.0
            if m_cal["t_hard_mean"] < 4.5:
                pen += (4.5 - m_cal["t_hard_mean"]) * 2.0
            score = gap_t - pen
            if score > best_score:
                best_score = score
                best_tau = cand_tau
        policy.ctm.config = EmbodiedSyncCTMConfig(
            **{**policy.ctm.config.to_dict(), "default_certainty_threshold": best_tau}
        )
    inv2_val = evaluate_tick_scaling_and_adaptive_stretch(
        policy, x_val, c_val, val_calm_mask, val_hard_mask
    )
    print(
        f"[4/6] Validation INV-2 Check (tau={best_tau:.2f}): "
        f"T_calm={inv2_val['t_calm_mean']:.2f} vs T_hard={inv2_val['t_hard_mean']:.2f} "
        f"(ratio={inv2_val['stretch_ratio']:.2f}x) | "
        f"T1..8={[round(inv2_val['tick_losses'][k], 4) for k in (1, 2, 4, 8)]}"
    )

    # Train matched MSE Baseline (EmbodiedSyncCTM + MSEActionHead) on the exact same dataset
    print(f"[5/6] Training matched MSE Baseline ({mse_steps} steps)...")
    mse_cfg = EmbodiedSyncCTMConfig(**{**policy.ctm.config.to_dict()})
    mse_policy = MSEEmbodiedPolicy(mse_cfg, flow_cfg)
    mse_policy.ctm.set_input_stats(in_mean, in_std)
    mse_policy.mse_head.set_action_stats(act_mean, act_std)

    opt_m = torch.optim.AdamW(mse_policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=mse_steps, eta_min=3e-4)
    mse_policy.train()
    for step in range(1, mse_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,))
        xb = x_train[idx]
        cb = c_train[idx]
        target_std = mse_policy.mse_head.standardize(cb)

        opt_m.zero_grad(set_to_none=True)
        aux_m = mse_policy.ctm(xb, max_ticks=8, adaptive_halt=False, return_aux=True)
        cond_all_m = aux_m["cond_all"]  # (B, T, D)
        certs_m = aux_m["certainties"]
        bsz_m, t_m, d_m = cond_all_m.shape
        pred_std = mse_policy.mse_head.forward_std(cond_all_m.reshape(bsz_m * t_m, d_m)).view(bsz_m, t_m, CHUNK_DIM)
        loss_bt_m = ((pred_std - target_std.unsqueeze(1)) ** 2).mean(dim=-1)
        with torch.no_grad():
            tick_eps = torch.arange(t_m, dtype=loss_bt_m.dtype).unsqueeze(0) * 1e-5
            t1_m = (loss_bt_m.detach() + tick_eps).argmin(dim=1)
            t2_m = certs_m.detach().argmax(dim=1)
        b_idx = torch.arange(bsz_m)
        mse_2pt = 0.5 * (loss_bt_m[b_idx, t1_m] + loss_bt_m[b_idx, t2_m]).mean() + 0.15 * loss_bt_m[:, -1].mean()
        with torch.no_grad():
            c_tgt_m = torch.exp(-2.0 * loss_bt_m.detach()).clamp(0.05, 0.98)
        loss_m = mse_2pt + 0.25 * F.mse_loss(certs_m, c_tgt_m)
        loss_m.backward()
        torch.nn.utils.clip_grad_norm_(mse_policy.parameters(), 1.0)
        opt_m.step()
        sched_m.step()

        if step == 1 or step % 450 == 0 or step == mse_steps:
            print(f"  mse {step:4d}/{mse_steps} | loss={float(loss_m.item()):.4f} | mse_2pt={float(mse_2pt.item()):.4f}")

    mse_policy.eval()
    policy.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"embodied_policy_seed{seed}.pt"
    weights_path = out_dir / f"embodied_policy_seed{seed}_weights.json"
    onnx_path = out_dir / f"embodied_policy_seed{seed}.onnx"
    flow_onnx_path = out_dir / f"flow_action_head_seed{seed}.onnx"
    summary_path = out_dir / f"embodied_policy_seed{seed}_summary.json"

    onnx_status = export_onnx(policy, onnx_path, num_samples=6, ticks=8, strict=False)
    flow_onnx_status = export_flow_head_onnx(policy.flow_head, flow_onnx_path, num_samples=6, strict=False)
    json_bytes = save_browser_weights_json(policy, weights_path, mse_policy=mse_policy, sig_digits=7)

    elapsed = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "schema_version": "embodied_ctm_v1",
        "seed": seed,
        "train_time_sec": round(elapsed, 2),
        "param_count_flow_policy": policy.count_parameters(),
        "param_count_mse_policy": mse_policy.count_parameters(),
        "weights_json_bytes": json_bytes,
        "weights_json_kb": round(json_bytes / 1024.0, 2),
        "dataset": {
            "train_samples": int(n_train),
            "val_samples": int(x_val.shape[0]),
            "train_hard_samples": int(hard_train.sum()),
            "train_fork_samples": int(train_data["is_fork"].sum()),
            "zero_leakage_overlap": int(train_data["overlap_count"] + val_data["overlap_count"]),
            "total_transitions_checked": int(train_data["total_transitions"] + val_data["total_transitions"]),
        },
        "reflow": {
            "ode_4_vs_16_rmse_before": round(gap_before, 5),
            "ode_4_vs_16_rmse_after": round(gap_after, 5),
        },
        "val_inv2": inv2_val,
        "calibrated_tau": best_tau,
        "onnx_export": onnx_status,
        "flow_head_onnx_export": flow_onnx_status,
        "paths": {
            "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "weights_json": str(weights_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "summary_json": str(summary_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        },
    }
    save_checkpoint(policy, ckpt_path, mse_policy=mse_policy, metadata=summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[6/6] Saved checkpoint, browser JSON ({summary['weights_json_kb']} KB), and ONNX in {elapsed:.1f}s.")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M7 EmbodiedSyncCTM + 4-Step Flow Policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-steps", type=int, default=1600)
    parser.add_argument("--reflow-steps", type=int, default=900)
    parser.add_argument("--mse-steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    train_embodied_policies(
        seed=args.seed,
        stage1_steps=args.stage1_steps,
        reflow_steps=args.reflow_steps,
        mse_steps=args.mse_steps,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

