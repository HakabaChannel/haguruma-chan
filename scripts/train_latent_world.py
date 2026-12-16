"""Train V-JEPA Latent World Model (`M6`) strictly on procedural standard physics.

Verification / run command:
    /home/owner/.venvs/haguruma/bin/python scripts/train_latent_world.py --seed 42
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

from haguruma.models.latent_world import (  # noqa: E402
    LATENT_WORLD_SCHEMA_VERSION,
    LatentWorldConfig,
    LatentWorldModel,
    compute_vicreg_jepa_loss,
    effective_rank,
    export_onnx,
    extract_pose_10_torch,
    save_browser_weights_json,
    save_checkpoint,
    transition_hash,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402
from haguruma.phys_env.world import _clamp, det_sincos  # noqa: E402


def _make_procedural_obstacles(
    rng: random.Random,
    canonical_course: list[dict[str, float]],
    *,
    allow_flat: bool = True,
    max_height: float = 0.11,
) -> list[dict[str, float]]:
    """Generate procedural obstacle layouts guaranteed distinct from spec['course_obstacles']."""
    canon_sig = [(round(ob["x"], 3), round(ob["w"], 3), round(ob["h"], 3)) for ob in canonical_course]
    while True:
        layout: list[dict[str, float]] = []
        if allow_flat and rng.random() < 0.22:
            pass
        else:
            cursor = rng.uniform(-2.5, 1.4)
            n_blocks = rng.randint(6, 18)
            for _ in range(n_blocks):
                w = rng.uniform(0.55, 2.00)
                h = rng.uniform(0.025, max_height)
                layout.append({"x": cursor, "y": 0.0, "w": w, "h": h})
                cursor += w + rng.uniform(0.75, 2.3)
        sig = [(round(ob["x"], 3), round(ob["w"], 3), round(ob["h"], 3)) for ob in layout]
        if sig != canon_sig:
            return layout


def _setup_procedural_world(
    rng: random.Random,
    spec: dict[str, Any],
    *,
    seed: int,
    perturb_mode: str = "moderate",
    allow_flat: bool = True,
    max_height: float = 0.11,
) -> PhysWorld:
    """Create a strictly standard-physics PhysWorld with randomized terrain, food, and initial pose."""
    w = PhysWorld(mode="food_chase", mutation="standard", seed=seed, spec=spec)
    w.clear_obstacles()
    for ob in _make_procedural_obstacles(rng, spec["course_obstacles"], allow_flat=allow_flat, max_height=max_height):
        w.add_obstacle(ob["x"], ob["y"], ob["w"], ob["h"])

    init_x = rng.uniform(-1.5, 10.0)
    w.x = init_x
    surf_h = max(w._surface_height_at(init_x - 0.35), w._surface_height_at(init_x), w._surface_height_at(init_x + 0.35))
    if perturb_mode == "moderate":
        w.y = surf_h + w.init_y + rng.uniform(-0.008, 0.03)
        w.theta = rng.uniform(-0.12, 0.12)
        w.vx = rng.uniform(-0.20, 0.40)
        w.vy = rng.uniform(-0.10, 0.10)
        w.omega = rng.uniform(-0.5, 0.5)
        qs = list(w.init_q)
        for j in range(4):
            qs[j] = _clamp(qs[j] + rng.uniform(-0.10, 0.10), w.q_min[j] + 0.05, w.q_max[j] - 0.05)
        w.q0, w.q1, w.q2, w.q3 = qs
        w.qd0 = rng.uniform(-0.5, 0.5)
        w.qd1 = rng.uniform(-0.5, 0.5)
        w.qd2 = rng.uniform(-0.5, 0.5)
        w.qd3 = rng.uniform(-0.5, 0.5)
    else:
        w.y = surf_h + w.init_y + rng.uniform(-0.005, 0.015)
        w.theta = rng.uniform(-0.06, 0.06)
        w.vx = rng.uniform(-0.10, 0.30)
        qs = list(w.init_q)
        for j in range(4):
            qs[j] = _clamp(qs[j] + rng.uniform(-0.05, 0.05), w.q_min[j] + 0.05, w.q_max[j] - 0.05)
        w.q0, w.q1, w.q2, w.q3 = qs

    # Random food placement (ahead or behind crawler to exercise both walking directions)
    fx = w.x + rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 7.5)
    fx = _clamp(fx, w.min_x + 1.0, w.max_x - 1.0)
    fy = rng.uniform(0.65, 1.15)
    w.set_food(fx, fy)
    return w


def collect_standard_episodes(
    *,
    num_episodes: int,
    steps_per_episode: int,
    seed: int,
    spec: dict[str, Any],
    policy_mix: str = "diverse",
) -> list[dict[str, np.ndarray]]:
    """Collect disjoint standard-physics episodes for training or calibration."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    episodes: list[dict[str, np.ndarray]] = []

    for ep in range(num_episodes):
        is_diverse = policy_mix == "diverse"
        w = _setup_procedural_world(
            rng,
            spec,
            seed=seed * 1000 + ep + 17,
            perturb_mode="moderate" if is_diverse else "mild",
            allow_flat=is_diverse,
            max_height=0.075 if is_diverse else 0.065,
        )
        cpg = CPGController(spec)
        if is_diverse:
            if rng.random() < 0.55:
                cpg.freq_hz = rng.uniform(2.15, 2.85)
                cpg.hip_amp = rng.uniform(0.18, 0.28)
                cpg.knee_lift = rng.uniform(0.22, 0.32)
            policy_type = rng.choices(
                ["clean_cpg", "ou_cpg"],
                weights=[0.50, 0.50],
                k=1,
            )[0]
            noise_std = rng.uniform(0.02, 0.08) if policy_type == "ou_cpg" else 0.0
        else:
            cpg.freq_hz = rng.choice([2.46, 2.50, 2.54])
            policy_type = "clean_cpg"
            noise_std = 0.0

        obs_list = [w.get_obs().astype(np.float32)]
        act_list = []

        # Random sine parameters if sine_walk
        freqs = [rng.uniform(1.2, 4.0) for _ in range(4)]
        phases = [rng.uniform(0.0, 6.28) for _ in range(4)]
        amps = [rng.uniform(0.25, 0.85) for _ in range(4)]
        held_act = np_rng.uniform(-0.8, 0.8, size=4)
        ou_noise = np.zeros(4, dtype=np.float32)

        step_offset = rng.randint(0, 120)
        for s in range(steps_per_episode):
            obs_curr = obs_list[-1]
            # Occasional food flip so turnarounds are observed
            if s > 0 and s % 140 == 0 and rng.random() < 0.45:
                fx = w.x + (-1.0 if w.food_x >= w.x else 1.0) * rng.uniform(3.0, 7.0)
                w.set_food(_clamp(fx, w.min_x + 1.0, w.max_x - 1.0), rng.uniform(0.65, 1.15))
                obs_curr = w.get_obs().astype(np.float32)
                obs_list[-1] = obs_curr

            if policy_type == "clean_cpg":
                act = np.array(cpg.act(obs_curr, s + step_offset), dtype=np.float32)
            elif policy_type == "ou_cpg":
                base = np.array(cpg.act(obs_curr, s + step_offset), dtype=np.float32)
                ou_noise = 0.85 * ou_noise + np_rng.normal(0.0, noise_std * 0.4, size=4).astype(np.float32)
                act = np.clip(base + ou_noise, -1.0, 1.0)
            elif policy_type == "sine_walk":
                t = (s + step_offset) * w.dt
                act = np.array(
                    [amps[j] * det_sincos(freqs[j] * t + phases[j])[0] for j in range(4)],
                    dtype=np.float32,
                )
                act = np.clip(act, -1.0, 1.0)
            else:
                if s % rng.randint(6, 22) == 0:
                    held_act = np_rng.uniform(-0.85, 0.85, size=4).astype(np.float32)
                act = held_act.astype(np.float32)

            obs_next, _, _, _ = w.step(act)
            act_list.append(act)
            obs_list.append(obs_next.astype(np.float32))

        episodes.append(
            {
                "obs": np.stack(obs_list, axis=0),      # (T+1, 28)
                "actions": np.stack(act_list, axis=0),  # (T, 4)
            }
        )
    return episodes


def collect_canonical_heldout_hashes(spec: dict[str, Any], steps: int = 1500) -> set[str]:
    """Hash all transitions in canonical unmodified obstacle_course & food_chase (0..1500) for audit."""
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
    return hashes


def audit_zero_overlap(
    episodes: list[dict[str, np.ndarray]],
    heldout_hashes: set[str],
) -> tuple[int, int]:
    """Return (overlap_count, total_transitions) between episodes and heldout_hashes."""
    overlap = 0
    total = 0
    for ep in episodes:
        obs = ep["obs"]
        act = ep["actions"]
        for t in range(act.shape[0]):
            total += 1
            if transition_hash(obs[t], act[t], obs[t + 1]) in heldout_hashes:
                overlap += 1
    return overlap, total


def build_window_tensors(
    episodes: list[dict[str, np.ndarray]],
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice episodes into (N, H+1, 28) obs windows and (N, H, 4) action windows."""
    obs_wins = []
    act_wins = []
    for ep in episodes:
        obs = ep["obs"]
        act = ep["actions"]
        T = act.shape[0]
        for t in range(T - horizon + 1):
            obs_wins.append(obs[t : t + horizon + 1])
            act_wins.append(act[t : t + horizon])
    return (
        torch.from_numpy(np.stack(obs_wins, axis=0)).to(torch.float32),
        torch.from_numpy(np.stack(act_wins, axis=0)).to(torch.float32),
    )


@torch.no_grad()
def collect_calibration_residuals(
    model: LatentWorldModel,
    calib_episodes: list[dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Collect causal 1-step and 3-step rollout residuals on disjoint standard-physics calibration episodes."""
    model.eval()
    r1_all = []
    r3_all = []
    for ep in calib_episodes:
        obs = torch.from_numpy(ep["obs"]).to(torch.float32)       # (T+1, 28)
        act = torch.from_numpy(ep["actions"]).to(torch.float32)   # (T, 4)
        z_ctx = model.encode(obs[1:], obs[:-1])                   # (T, D) for states t=1..T
        z_tgt = model.encode_target(obs[1:], obs[:-1])            # (T, D)

        # 1-step residuals: predict state t+1 from (t, a_t) for t=1..T-1
        z_pred_1 = model.predict_next(z_ctx[:-1], act[1:])
        r1 = z_tgt[1:] - z_pred_1
        r1_all.append(r1.numpy())

        # 3-step rollout residuals matching WorldSurpriseTracker: (e1 + e2 + e3) / 3
        zh1 = model.predict_next(z_ctx[:-3], act[1:-2])
        zh2 = model.predict_next(zh1, act[2:-1])
        zh3 = model.predict_next(zh2, act[3:])
        e1 = z_tgt[1:-2] - zh1
        e2 = z_tgt[2:-1] - zh2
        e3 = z_tgt[3:] - zh3
        r3 = (e1 + e2 + e3) / 3.0
        r3_all.append(r3.numpy())

    return np.concatenate(r1_all, axis=0), np.concatenate(r3_all, axis=0)


def train_world_model(
    *,
    seed: int = 42,
    num_train_episodes: int = 90,
    train_ep_steps: int = 260,
    num_calib_episodes: int = 32,
    calib_ep_steps: int = 280,
    grad_steps: int = 6000,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    latent_dim: int = 16,
    hidden_dim: int = 84,
    pose_hidden_dim: int = 56,
    out_dir: Path = REPO_ROOT / "out" / "checkpoints",
) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    spec = load_spec()
    heldout_hashes = collect_canonical_heldout_hashes(spec, steps=1500)

    train_eps = collect_standard_episodes(
        num_episodes=num_train_episodes,
        steps_per_episode=train_ep_steps,
        seed=seed + 100,
        spec=spec,
        policy_mix="diverse",
    )
    calib_eps = collect_standard_episodes(
        num_episodes=num_calib_episodes,
        steps_per_episode=calib_ep_steps,
        seed=seed + 5000,
        spec=spec,
        policy_mix="calib",
    )

    train_overlap, train_total = audit_zero_overlap(train_eps, heldout_hashes)
    calib_overlap, calib_total = audit_zero_overlap(calib_eps, heldout_hashes)
    if train_overlap != 0 or calib_overlap != 0:
        raise RuntimeError(f"Zero-leakage audit failed! train_overlap={train_overlap}, calib_overlap={calib_overlap}")

    cfg = LatentWorldConfig(latent_dim=latent_dim, hidden_dim=hidden_dim, pose_hidden_dim=pose_hidden_dim)
    model = LatentWorldModel(cfg)

    # Fit 26-dim standardization stats strictly from training episodes
    from haguruma.models.latent_world import extract_world_obs_26_np

    all_train_obs = np.concatenate([ep["obs"] for ep in train_eps], axis=0)
    x26_train = extract_world_obs_26_np(all_train_obs)
    obs_mean = x26_train.mean(axis=0)
    obs_std = np.maximum(x26_train.std(axis=0), 1e-2)
    # Prevent exogenous discrete lidar boundary steps from stealing encoder capacity
    obs_std[20:26] = np.maximum(obs_std[20:26], 0.25)
    model.set_obs_stats(obs_mean, obs_std)

    obs_win, act_win = build_window_tensors(train_eps, horizon=cfg.rollout_horizon + 1)
    N = obs_win.shape[0]

    # Separate optimizers so pose decoder never leaks gradients into encoder/predictor
    world_params = list(model.encoder.parameters()) + list(model.predictor.parameters())
    opt_world = torch.optim.AdamW(world_params, lr=lr, weight_decay=1e-5)
    opt_pose = torch.optim.AdamW(model.pose_decoder.parameters(), lr=lr, weight_decay=1e-5)
    sched_world = torch.optim.lr_scheduler.CosineAnnealingLR(opt_world, T_max=grad_steps, eta_min=1e-5)
    sched_pose = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pose, T_max=grad_steps, eta_min=1e-5)

    # Channel weights for 10-dim pose decoder loss:
    # [torso_y, vx, vy, sin_th, cos_th, omega, q0..q3_norm]
    pose_weights = torch.tensor([6.0, 2.5, 2.5, 5.0, 5.0, 0.5, 2.5, 2.5, 2.5, 2.5], dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    history = []
    model.train()

    half_steps = grad_steps // 2
    three_q_steps = (3 * grad_steps) // 4
    for step in range(1, grad_steps + 1):
        idx = torch.randint(0, N, (batch_size,), generator=gen)
        ob_b = obs_win[idx]
        ac_b = act_win[idx]

        # 1. V-JEPA + VICReg update (encoder + predictor)
        opt_world.zero_grad()
        loss_w, metrics = compute_vicreg_jepa_loss(model, ob_b, ac_b, generator=gen)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(world_params, max_norm=5.0)
        opt_world.step()
        sched_world.step()

        # 2. EMA target update (annealed 0.990 -> 0.75 -> 0.25 for crisp final conservation alignment)
        ema_decay = 0.990 if step < half_steps else (0.75 if step < three_q_steps else 0.25)
        model.update_ema(decay=ema_decay)

        # 3. Detached 10-channel pose decoder update (zero gradient to encoder/predictor)
        opt_pose.zero_grad()
        with torch.no_grad():
            z_tgt_0 = model.encode_target(ob_b[:, 1], ob_b[:, 0])
            pose_true_0 = extract_pose_10_torch(ob_b[:, 1])
        pose_pred_0 = model.decode_pose_detached(z_tgt_0)
        pose_err = (pose_pred_0 - pose_true_0) ** 2
        loss_p = torch.mean(pose_err * pose_weights)
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(model.pose_decoder.parameters(), max_norm=5.0)
        opt_pose.step()
        sched_pose.step()

        if step == 1 or step % 500 == 0 or step == grad_steps:
            history.append(
                {
                    "step": step,
                    "loss": round(metrics["loss"], 5),
                    "mse_1": round(metrics["mse_1"], 5),
                    "var_loss": round(metrics["var_loss"], 5),
                    "cov_loss": round(metrics["cov_loss"], 5),
                    "pose_loss": round(float(loss_p.item()), 5),
                    "z_std_min": round(metrics["z_std_min"], 4),
                    "z_std_mean": round(metrics["z_std_mean"], 4),
                    "effective_rank": round(metrics["effective_rank"], 2),
                }
            )
            print(
                f"  step {step:4d}/{grad_steps} | loss={metrics['loss']:.4f} "
                f"(mse1={metrics['mse_1']:.5f}, var={metrics['var_loss']:.4f}, cov={metrics['cov_loss']:.4f}) "
                f"| pose={float(loss_p.item()):.4f} | z_std_min={metrics['z_std_min']:.3f} "
                f"| eff_rank={metrics['effective_rank']:.1f}/{cfg.latent_dim}"
            )

    # Fit causal Mahalanobis whitening strictly on disjoint standard-physics calibration rollouts
    model.eval()
    r1_cal, r3_cal = collect_calibration_residuals(model, calib_eps)
    calib_stats = model.fit_calibration(r1_cal, r3_cal)

    # Evaluate final collapse & pose metrics on calibration set
    with torch.no_grad():
        z_cal_list = []
        pose_true_list = []
        for ep in calib_eps:
            obs_t = torch.from_numpy(ep["obs"]).to(torch.float32)
            z_cal_list.append(model.encode(obs_t[1:], obs_t[:-1]))
            pose_true_list.append(extract_pose_10_torch(obs_t[1:]))
        z_cal = torch.cat(z_cal_list, dim=0)
        pose_cal_true = torch.cat(pose_true_list, dim=0)
        pose_cal_pred = model.decode_pose(z_cal)
        pose_mae = torch.mean(torch.abs(pose_cal_pred - pose_cal_true), dim=0)
        cal_eff_rank = effective_rank(z_cal[:2048])
        cal_z_std = torch.sqrt(z_cal.var(dim=0, unbiased=False) + 1e-6)

    # Save checkpoints and compact browser JSON weights
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"latent_world_seed{seed}.pt"
    weights_json_path = out_dir / f"latent_world_seed{seed}_weights.json"
    summary_json_path = out_dir / f"latent_world_seed{seed}_summary.json"
    latest_json_path = out_dir / "latent_world_latest.json"
    onnx_path = out_dir / f"latent_world_seed{seed}.onnx"

    weights_bytes = save_browser_weights_json(model, weights_json_path, sig_digits=7)
    onnx_status = export_onnx(model, onnx_path, strict=False)
    elapsed_s = time.perf_counter() - t_start

    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary: dict[str, Any] = {
        "schema_version": LATENT_WORLD_SCHEMA_VERSION,
        "seed": seed,
        "config": cfg.to_dict(),
        "param_count_total": int(param_count),
        "param_count_trainable": int(trainable_params),
        "weights_json_bytes": int(weights_bytes),
        "weights_json_kb": round(weights_bytes / 1024.0, 2),
        "train_time_sec": round(elapsed_s, 2),
        "zero_leakage_audit": {
            "heldout_canonical_transitions": len(heldout_hashes),
            "train_transitions": train_total,
            "train_overlap": train_overlap,
            "calib_transitions": calib_total,
            "calib_overlap": calib_overlap,
        },
        "collapse_check": {
            "calib_z_std_min": round(float(cal_z_std.min().item()), 4),
            "calib_z_std_mean": round(float(cal_z_std.mean().item()), 4),
            "calib_effective_rank": round(cal_eff_rank, 2),
            "latent_dim": cfg.latent_dim,
        },
        "pose_decoder_calib_mae": {
            "torso_y": round(float(pose_mae[0].item()), 5),
            "torso_vx": round(float(pose_mae[1].item()), 5),
            "torso_vy": round(float(pose_mae[2].item()), 5),
            "sin_theta": round(float(pose_mae[3].item()), 5),
            "cos_theta": round(float(pose_mae[4].item()), 5),
            "omega": round(float(pose_mae[5].item()), 5),
            "q_mean": round(float(pose_mae[6:10].mean().item()), 5),
        },
        "calibration_stats": {k: round(v, 5) for k, v in calib_stats.items()},
        "onnx_export": onnx_status,
        "train_history": history,
        "paths": {
            "checkpoint": str(pt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "weights_json": str(weights_json_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "summary_json": str(summary_json_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        },
    }

    save_checkpoint(model, pt_path, metadata=summary)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    latest_json_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "checkpoint": summary["paths"]["checkpoint"],
                "weights_json": summary["paths"]["weights_json"],
                "summary_json": summary["paths"]["summary_json"],
                "weights_json_kb": summary["weights_json_kb"],
                "param_count_total": summary["param_count_total"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n[DONE] seed={seed} | time={elapsed_s:.2f}s | params={param_count:,} "
        f"| weights_json={weights_bytes / 1024:.1f} KB "
        f"| calib_rank={cal_eff_rank:.1f}/{cfg.latent_dim} "
        f"| z_std_min={float(cal_z_std.min().item()):.3f} "
        f"| overlap={train_overlap}/{calib_overlap}"
    )
    print(f"  calib_stats: {summary['calibration_stats']}")
    print(f"  pose_calib_mae: {summary['pose_decoder_calib_mae']}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M6 V-JEPA Latent World Model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-steps", type=int, default=6000)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=84)
    args = parser.parse_args()

    train_world_model(
        seed=args.seed,
        grad_steps=args.grad_steps,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
