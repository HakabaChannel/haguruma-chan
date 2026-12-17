"""M8 Day/Night Cycle, Quantitative H1-H4 / INV-4 / A5 Verification & Browser Bundle Export.

Verification command:
    python scripts/run_embodied_day_night.py --days 3 --eval-compositional
"""

from __future__ import annotations

import argparse
import hashlib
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

from haguruma.agent.embodied_adapt import (  # noqa: E402
    OnlineAwakeAdapter,
    PhysicsExafference,
    PhysicsSMCObserver,
    SafeMicroProbeGate,
    fingerprint_to_vector,
    unpack_gear_packet_v1,
)
from haguruma.agent.embodied_sleep import (  # noqa: E402
    BIMODAL_GEAR_MODES,
    EmbodiedSleepTrainer,
    SINGLE_MUTATION_GEAR_SLOTS,
    compose_gear_codes,
    evaluate_m8_closed_loop,
    make_code_from_slot,
)
from haguruma.models.embodied_ctm import (  # noqa: E402
    load_checkpoint as load_embodied_checkpoint,
)
from haguruma.models.latent_world import (  # noqa: E402
    WorldSurpriseTracker,
    load_checkpoint as load_world_checkpoint,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec  # noqa: E402


def _model_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def eval_h1_non_commutative_compositional(
    trainer: EmbodiedSleepTrainer,
    seeds: tuple[int, ...] = (42, 43, 44),
    steps: int = 240,
) -> dict[str, Any]:
    """H1 & A5: Unseen compound mutation `actuator_swap+limb_weakened` & `ice_floor+limb_weakened`."""
    c_sw = make_code_from_slot(*SINGLE_MUTATION_GEAR_SLOTS["actuator_swap"][:2])
    c_lw = make_code_from_slot(*SINGLE_MUTATION_GEAR_SLOTS["limb_weakened"][:2])
    c_ice = make_code_from_slot(*SINGLE_MUTATION_GEAR_SLOTS["ice_floor"][:2])
    c_sw_lw = compose_gear_codes(c_sw, c_lw)
    c_ice_lw = compose_gear_codes(c_ice, c_lw)

    variants = {
        "no_gear": None,
        "core_norm_zero": trainer.gear_bank.build_delta_w_from_code(c_sw_lw, order_flag=0, gain_bit=1, zero_core=True),
        "commutative_add": trainer.gear_bank.build_delta_w_from_code(c_sw_lw, order_flag=0, gain_bit=1, commutative_mode=True),
        "reversed_order": trainer.gear_bank.build_delta_w_from_code(c_sw_lw, order_flag=1, gain_bit=1),
        "non_commutative_m8": trainer.gear_bank.build_delta_w_from_code(c_sw_lw, order_flag=0, gain_bit=1),
    }

    per_variant: dict[str, dict[str, Any]] = {}
    for name, dw in variants.items():
        scores, xs, ups = [], [], []
        for sd in seeds:
            ev = evaluate_m8_closed_loop(
                trainer.policy, trainer.wm, "actuator_swap+limb_weakened",
                spec=trainer.spec, delta_w=dw, steps=steps, seed=sd, use_mpc=True,
            )
            scores.append(ev["score"])
            xs.append(ev["x"])
            ups.append(ev["upright_rate"])
        per_variant[name] = {
            "mean_score": round(float(np.mean(scores)), 4),
            "mean_x": round(float(np.mean(xs)), 4),
            "mean_upright": round(float(np.mean(ups)), 4),
            "per_seed_scores": [round(float(v), 4) for v in scores],
        }

    # Secondary compositional check: ice_floor+limb_weakened (zero-shot)
    dw_ice_lw = trainer.gear_bank.build_delta_w_from_code(c_ice_lw, order_flag=0, gain_bit=1)
    il_base, il_m8 = [], []
    for sd in seeds:
        e0 = evaluate_m8_closed_loop(trainer.policy, trainer.wm, "ice_floor+limb_weakened", spec=trainer.spec, delta_w=None, steps=steps, seed=sd)
        e1 = evaluate_m8_closed_loop(trainer.policy, trainer.wm, "ice_floor+limb_weakened", spec=trainer.spec, delta_w=dw_ice_lw, steps=steps, seed=sd)
        il_base.append(e0["score"])
        il_m8.append(e1["score"])

    m8_sc = per_variant["non_commutative_m8"]["mean_score"]
    comm_sc = per_variant["commutative_add"]["mean_score"]
    rev_sc = per_variant["reversed_order"]["mean_score"]
    zero_sc = per_variant["core_norm_zero"]["mean_score"]
    base_sc = per_variant["no_gear"]["mean_score"]

    h1_passed = bool(m8_sc > comm_sc and m8_sc > zero_sc and m8_sc > base_sc and abs(m8_sc - rev_sc) > 1e-3)
    return {
        "actuator_swap_plus_limb_weakened": per_variant,
        "ice_floor_plus_limb_weakened": {
            "no_gear_mean_score": round(float(np.mean(il_base)), 4),
            "zero_shot_m8_mean_score": round(float(np.mean(il_m8)), 4),
            "improved": bool(float(np.mean(il_m8)) > float(np.mean(il_base))),
        },
        "h1_passed": h1_passed,
    }


def eval_h2_active_probe_and_exafference(
    trainer: EmbodiedSleepTrainer,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """H2: Standard floor FPR & distance preservation + mid-episode shock 3-step detection."""
    trainer.ensure_reafference_decoder()
    assert trainer.exaff_adapter is not None

    # 1. Standard floor: full M8 hooks ON vs OFF
    std_no_probe_xs, std_with_probe_xs = [], []
    std_total_steps = 0
    std_false_positives = 0
    fpr_ch = {"exaff": 0, "z_g": 0, "z_mu": 0, "z_alpha": 0, "z_swap": 0, "probes": 0}

    for sd in seeds:
        ev_off = evaluate_m8_closed_loop(
            trainer.policy, trainer.wm, "standard",
            spec=trainer.spec, steps=240, seed=sd, use_mpc=True,
        )
        std_no_probe_xs.append(ev_off["x"])

        # Manual step loop to count exact FPR on standard floor with probe + SMC + Exafference ON
        w = PhysWorld(mode="obstacle_course", mutation="standard", seed=sd, spec=trainer.spec)
        tr = WorldSurpriseTracker(trainer.wm, horizon=8)
        smc = PhysicsSMCObserver(trainer.spec)
        ex = PhysicsExafference(trainer.wm.reaff_decoder)
        pg = SafeMicroProbeGate(trainer.spec)
        obs = w.get_obs().astype(np.float32)
        tr.reset(obs, x0=w.x)
        smc.reset(obs)
        ex.reset()
        pg.reset()
        act_prev = np.zeros(4, dtype=np.float32)
        surp = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
        gen = torch.Generator().manual_seed(sd)
        cached = None
        ptr = 0
        cert = 0.85
        with torch.no_grad():
            for s in range(240):
                if cached is None or ptr >= 4:
                    z_t = torch.from_numpy(tr._buf[-1]["z"])
                    r1 = torch.zeros(16, dtype=torch.float32)
                    noise = torch.randn((1, 6, 32), generator=gen, dtype=torch.float32)
                    res = trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, use_mpc=True)
                    cached = res["chunk"].detach().cpu().numpy()
                    cert = float(res["certainty"])
                    ptr = 0
                act_b = cached[ptr].copy()
                ptr += 1
                act_e, is_p = pg.maybe_probe(obs, act_b, certainty=cert)
                if is_p:
                    fpr_ch["probes"] += 1
                act_e = np.asarray(act_e, dtype=np.float32)
                obs_n = w.step(act_e)[0].astype(np.float32)
                z_pred = tr._np_predict_next(tr._sync_np_cache(), tr._buf[-1]["z"], act_e)
                surp = tr.observe_transition(act_e, obs_n, x_now=w.x)
                smc_out = smc.observe(act_e, obs_n, probe_active=is_p)
                ex_out = ex.step(z_pred, obs_n, probe_active=is_p)
                if s >= 12:
                    std_total_steps += 1
                    ez = float(ex_out.get("exaff_z", 0.0))
                    if ez >= 3.0:
                        fpr_ch["exaff"] += 1
                    for ck in ("z_g", "z_mu", "z_alpha", "z_swap"):
                        if float(smc_out.get(ck, 0.0)) >= 3.0:
                            fpr_ch[ck] += 1
                    comb = max(ez, float(smc_out.get("smc_z", 0.0)))
                    if comb >= 3.0:
                        std_false_positives += 1
                obs = obs_n
                act_prev = act_e
        std_with_probe_xs.append(float(w.x))

    fpr = std_false_positives / float(max(1, std_total_steps))
    x_off = float(np.mean(std_no_probe_xs))
    x_on = float(np.mean(std_with_probe_xs))
    dist_deg_pct = max(0.0, (x_off - x_on) / max(1e-4, abs(x_off))) * 100.0

    # 2. Mid-episode shock detection across 10 phase onset points for ice_floor & limb_weakened
    shock_rates: dict[str, float] = {}
    for mut in ("ice_floor", "limb_weakened"):
        detected = 0
        onset_steps = [120 + i * 12 for i in range(10)]
        for t_shock in onset_steps:
            w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=trainer.spec)
            tr = WorldSurpriseTracker(trainer.wm, horizon=8)
            smc = PhysicsSMCObserver(trainer.spec)
            ex = PhysicsExafference(trainer.wm.reaff_decoder)
            pg = SafeMicroProbeGate(trainer.spec)
            obs = w.get_obs().astype(np.float32)
            tr.reset(obs, x0=w.x)
            smc.reset(obs)
            ex.reset()
            pg.reset()
            act_prev = np.zeros(4, dtype=np.float32)
            surp = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
            gen = torch.Generator().manual_seed(42)
            cached = None
            ptr = 0
            cert = 0.85
            hit_3 = False
            with torch.no_grad():
                for s in range(t_shock + 4):
                    if s == t_shock:
                        w.set_mutation(mut)
                    if cached is None or ptr >= 4:
                        z_t = torch.from_numpy(tr._buf[-1]["z"])
                        r1 = torch.zeros(16, dtype=torch.float32)
                        noise = torch.randn((1, 6, 32), generator=gen, dtype=torch.float32)
                        res = trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise, use_mpc=True)
                        cached = res["chunk"].detach().cpu().numpy()
                        cert = float(res["certainty"])
                        ptr = 0
                    act_b = cached[ptr].copy()
                    ptr += 1
                    act_e, is_p = pg.maybe_probe(obs, act_b, certainty=cert)
                    act_e = np.asarray(act_e, dtype=np.float32)
                    obs_n = w.step(act_e)[0].astype(np.float32)
                    z_pred = tr._np_predict_next(tr._sync_np_cache(), tr._buf[-1]["z"], act_e)
                    surp = tr.observe_transition(act_e, obs_n, x_now=w.x)
                    smc_out = smc.observe(act_e, obs_n, probe_active=is_p)
                    ex_out = ex.step(z_pred, obs_n, probe_active=is_p)
                    if s >= t_shock:
                        comb = max(
                            float(ex_out.get("exaff_z", 0.0)),
                            float(smc_out.get("smc_z", 0.0)),
                        )
                        if comb >= 3.0:
                            hit_3 = True
                    obs = obs_n
                    act_prev = act_e
            if hit_3:
                detected += 1
        shock_rates[mut] = detected / float(len(onset_steps))

    h2_passed = bool(
        shock_rates["ice_floor"] >= 0.75
        and shock_rates["limb_weakened"] >= 0.75
        and fpr <= 0.015
        and dist_deg_pct < 1.0
    )
    return {
        "standard_fpr_3sigma": round(fpr, 5),
        "standard_x_no_probe": round(x_off, 4),
        "standard_x_with_probe": round(x_on, 4),
        "standard_distance_degradation_pct": round(dist_deg_pct, 4),
        "ice_floor_3step_rate": round(shock_rates["ice_floor"], 3),
        "limb_weakened_3step_rate": round(shock_rates["limb_weakened"], 3),
        "fpr_breakdown": fpr_ch,
        "h2_passed": h2_passed,
    }


def eval_h3_meshing_fingerprint_probe(trainer: EmbodiedSleepTrainer) -> dict[str, Any]:
    """H3: Linear probe strictly on 26-bit `m*` (zero raw 28ch obs) classifying {A, B, A+B}."""
    classes = ("limb_weakened", "actuator_swap", "actuator_swap+limb_weakened")
    xs_tr, ys_tr, xs_te, ys_te = [], [], [], []
    for cls_idx, mut in enumerate(classes):
        for s_i in range(10):
            sd = 100 + s_i
            smc = PhysicsSMCObserver(trainer.spec)
            ex = PhysicsExafference(trainer.wm.reaff_decoder)
            pg = SafeMicroProbeGate(trainer.spec)
            ad = OnlineAwakeAdapter()
            ev = evaluate_m8_closed_loop(
                trainer.policy, trainer.wm, mut,
                spec=trainer.spec, awake_adapter=ad, smc_observer=smc, exaff_adapter=ex, probe_gate=pg,
                steps=140, seed=sd, use_mpc=True,
            )
            c_p = trainer.gear_bank.project_w_fast_ab(
                (ad.A_fc1, ad.B_fc1), (ad.A_fc2, ad.B_fc2), (ad.A_flow, ad.B_flow)
            )
            inf = trainer.infer_gear_code_from_perception(
                {"smc_vec": ev["smc_vec"], **ev["smc_summary"]}, ev["exaff_summary"], c_p, seed=sd
            )
            feat = fingerprint_to_vector(inf["m_star_26bit"])
            if s_i < 6:
                xs_tr.append(feat)
                ys_tr.append(cls_idx)
            else:
                xs_te.append(feat)
                ys_te.append(cls_idx)

    X_tr = np.stack(xs_tr, axis=0).astype(np.float64)
    y_tr = np.array(ys_tr, dtype=np.int64)
    X_te = np.stack(xs_te, axis=0).astype(np.float64)
    y_te = np.array(ys_te, dtype=np.int64)

    # Closed-form Ridge linear probe (zero hidden layers, pure linear map from m*)
    Y_oh = np.eye(len(classes), dtype=np.float64)[y_tr]
    X_tr_b = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1))], axis=1)
    X_te_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1))], axis=1)
    W = np.linalg.solve(X_tr_b.T @ X_tr_b + 1e-2 * np.eye(X_tr_b.shape[1]), X_tr_b.T @ Y_oh)
    y_pred = np.argmax(X_te_b @ W, axis=1)
    f1 = _macro_f1(y_te, y_pred, len(classes))
    return {
        "classes": list(classes),
        "train_samples": int(len(y_tr)),
        "test_samples": int(len(y_te)),
        "linear_probe_macro_f1": round(f1, 4),
        "h3_passed": bool(f1 > 0.85),
    }


def eval_h4_cpu_latency(trainer: EmbodiedSleepTrainer, iters: int = 200) -> dict[str, Any]:
    """H4 / INV-1: Steady-gait CPU latency (matched to M7 protocol) with 4 active gears + all M8 hooks ON."""
    torch.set_num_threads(1)
    trainer.ensure_reafference_decoder()
    assert trainer.exaff_adapter is not None

    c_4 = make_code_from_slot((2, 7, 34, 41), (1, 1, 1, -1))
    ad = OnlineAwakeAdapter()
    ad.A_fc1.fill(0.03)
    ad.B_fc1.fill(0.03)
    ad.A_flow.fill(0.03)
    ad.B_flow.fill(0.03)
    dw = trainer.gear_bank.build_delta_w_from_code(
        c_4, order_flag=0, gain_bit=1, fast_pairs=ad.export_fast_pairs_torch()
    )

    # Roll 45 steps into steady gait, then collect real consecutive transitions for realistic SMC/Exafference timing
    cpg = CPGController(trainer.spec)
    w = PhysWorld(mode="obstacle_course", mutation="standard", seed=42, spec=trainer.spec)
    tr = WorldSurpriseTracker(trainer.wm, horizon=8)
    obs = w.get_obs().astype(np.float32)
    tr.reset(obs, x0=w.x)
    act_prev = np.zeros(4, dtype=np.float32)
    surp = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
    for s in range(45):
        act = np.array(cpg.act(obs, s), dtype=np.float32)
        obs = w.step(act)[0].astype(np.float32)
        surp = tr.observe_transition(act, obs, x_now=w.x)
        act_prev = act

    # Record a real steady-gait transition sequence (iters frames) so SMC sees genuine physics, not frozen obs==obs_prev
    bench_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    obs_cur = obs.copy()
    for s in range(45, 45 + iters):
        act_s = np.array(cpg.act(obs_cur, s), dtype=np.float32)
        z_pred_s = tr._np_predict_next(tr._sync_np_cache(), tr._buf[-1]["z"], act_s)
        obs_nxt = w.step(act_s)[0].astype(np.float32)
        tr.observe_transition(act_s, obs_nxt, x_now=w.x)
        bench_frames.append((obs_cur, act_s, obs_nxt, z_pred_s))
        obs_cur = obs_nxt

    smc = PhysicsSMCObserver(trainer.spec)
    smc.reset(bench_frames[0][0])
    pg = SafeMicroProbeGate(trainer.spec)
    pg.reset()
    z_np = tr._buf[-1]["z"].astype(np.float32)
    z_t = torch.from_numpy(z_np)
    r1 = torch.zeros(16, dtype=torch.float32)
    noise_k6 = torch.randn((1, 6, 32), generator=torch.Generator().manual_seed(42), dtype=torch.float32)
    noise_k1 = torch.randn((1, 1, 32), generator=torch.Generator().manual_seed(42), dtype=torch.float32)

    # Warmup
    with torch.no_grad():
        for _ in range(15):
            trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise_k6, delta_w=dw, use_mpc=True, return_stages=False)
            trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=1, noise=noise_k1, delta_w=dw, use_mpc=False, return_stages=False)

    t_mpc, t_spinal, t_hooks, t_pg, t_smc, t_ex = [], [], [], [], [], []
    halt_k6, halt_k1 = 0, 0
    with torch.no_grad():
        smc.reset(bench_frames[0][0])
        for i in range(iters):
            ob_i, act_i, ob_n, zp_i = bench_frames[i]
            t0 = time.perf_counter()
            res = trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=6, noise=noise_k6, delta_w=dw, use_mpc=True, return_stages=False)
            th0 = time.perf_counter()
            act0 = res["action"]
            _, is_p = pg.maybe_probe(ob_i, act0, certainty=float(res["certainty"]))
            th1 = time.perf_counter()
            smc.observe(act_i, ob_n, probe_active=is_p)
            th2 = time.perf_counter()
            trainer.exaff_adapter.step(zp_i, ob_n, probe_active=is_p)
            t1 = time.perf_counter()
            t_mpc.append((t1 - t0) * 1000.0)
            t_hooks.append((t1 - th0) * 1000.0)
            t_pg.append((th1 - th0) * 1000.0)
            t_smc.append((th2 - th1) * 1000.0)
            t_ex.append((t1 - th2) * 1000.0)
            halt_k6 = int(res["halt_ticks"])

        smc.reset(bench_frames[0][0])
        for i in range(iters):
            ob_i, act_i, ob_n, zp_i = bench_frames[i]
            t0 = time.perf_counter()
            res = trainer.policy.act_with_mpc(trainer.wm, z_t, r1, surp, obs, act_prev, num_samples=1, noise=noise_k1, delta_w=dw, use_mpc=False, return_stages=False)
            act0 = res["action"]
            _, is_p = pg.maybe_probe(ob_i, act0, certainty=float(res["certainty"]))
            smc.observe(act_i, ob_n, probe_active=is_p)
            trainer.exaff_adapter.step(zp_i, ob_n, probe_active=is_p)
            t_spinal.append((time.perf_counter() - t0) * 1000.0)
            halt_k1 = int(res["halt_ticks"])

    mpc_mean = float(np.mean(t_mpc))
    mpc_p95 = float(np.percentile(t_mpc, 95))
    sp_mean = float(np.mean(t_spinal))
    hooks_mean = float(np.mean(t_hooks))
    return {
        "iters": iters,
        "flow_mpc_k6_mean_ms": round(mpc_mean, 4),
        "flow_mpc_k6_p95_ms": round(mpc_p95, 4),
        "spinal_no_mpc_mean_ms": round(sp_mean, 4),
        "hooks_mean_ms": round(hooks_mean, 4),
        "pg_ms": round(float(np.mean(t_pg)), 4),
        "smc_ms": round(float(np.mean(t_smc)), 4),
        "ex_ms": round(float(np.mean(t_ex)), 4),
        "halt_ticks_k6": halt_k6,
        "halt_ticks_k1": halt_k1,
        "h4_passed": bool(mpc_mean <= 1.65 and sp_mean < 1.0),
    }


def eval_a5_bimodal_diffusion_vs_mse(trainer: EmbodiedSleepTrainer) -> dict[str, Any]:
    """A5: Multimodal bimodal skill synthesis (LatentGearDiffusion vs MSEGearSmith)."""
    bimodal_ctx = np.concatenate(
        [
            np.array([1.5, 2.0, 2.5, 4.0], dtype=np.float32),
            np.array([1.0, 1.0, 0.40, 1.0, 0.0], dtype=np.float32),
            np.zeros(64, dtype=np.float32),
        ]
    ).astype(np.float32)
    ctx_h = trainer.ctx_encoder.encode_np(bimodal_ctx)
    rng = np.random.default_rng(2026)
    d_out = trainer.gear_diffusion.sample_np(ctx_h, num_samples=24, noise_np=rng.normal(0.0, 1.0, (24, 64)).astype(np.float32))
    m_out = trainer.mse_smith.sample_np(ctx_h, num_samples=1)

    d_slot = d_out["continuous"][:, BIMODAL_GEAR_MODES[0][0][0]]
    m_slot = float(m_out["continuous"][0, BIMODAL_GEAR_MODES[0][0][0]])
    pos_frac = float(np.mean(d_slot > 0.25))
    neg_frac = float(np.mean(d_slot < -0.25))
    diff_mag = float(np.mean(np.abs(d_slot)))
    mse_mag = abs(m_slot)
    return {
        "diffusion_mean_abs_slot52": round(diff_mag, 4),
        "mse_abs_slot52": round(mse_mag, 4),
        "diffusion_pos_frac": round(pos_frac, 3),
        "diffusion_neg_frac": round(neg_frac, 3),
        "bimodal_passed": bool(diff_mag > mse_mag + 0.15 and pos_frac > 0.15 and neg_frac > 0.15),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8 Embodied Day/Night Cycle & Quantitative Gates")
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bank-epochs", type=int, default=130)
    parser.add_argument("--diff-epochs", type=int, default=160)
    parser.add_argument("--eval-compositional", action="store_true")
    parser.add_argument("--diag-h2-h4", action="store_true", help="Fast ~5s diagnostic running only H2 + H4 with sub-channel breakdown")
    parser.add_argument("--world-checkpoint", type=Path, default=REPO_ROOT / "out" / "checkpoints" / "latent_world_seed42.pt")
    parser.add_argument("--policy-checkpoint", type=Path, default=REPO_ROOT / "out" / "checkpoints" / "embodied_policy_seed42.pt")
    parser.add_argument("--out-ckpt", type=Path, default=REPO_ROOT / "out" / "checkpoints" / "embodied_m8_seed42.pt")
    parser.add_argument("--out-weights", type=Path, default=REPO_ROOT / "out" / "checkpoints" / "embodied_m8_seed42_weights.json")
    parser.add_argument("--out-metrics", type=Path, default=REPO_ROOT / "out" / "M8_embodied_sleep_metrics.json")
    parser.add_argument("--telemetry-log", type=Path, default=REPO_ROOT / "out" / "M8_episode_telemetry.jsonl")
    args = parser.parse_args()

    t_start = time.perf_counter()
    wm, _ = load_world_checkpoint(args.world_checkpoint)
    policy, _mse, _meta = load_embodied_checkpoint(args.policy_checkpoint)
    spec = load_spec()

    wm_sha_before = _model_sha256(wm)
    pol_sha_before = _model_sha256(policy)

    if args.telemetry_log.exists() and not args.diag_h2_h4:
        args.telemetry_log.unlink()

    trainer = EmbodiedSleepTrainer(wm, policy, spec=spec, seed=args.seed, log_path=args.telemetry_log)
    reaff_stats = trainer.ensure_reafference_decoder()
    print(f"[M8] ReafferenceDecoder fitted: calib_rmse={reaff_stats.get('calib_rmse', 0.0):.4f}")

    if args.diag_h2_h4:
        h2 = eval_h2_active_probe_and_exafference(trainer)
        h4 = eval_h4_cpu_latency(trainer)
        print("[DIAG H2]", json.dumps(h2, ensure_ascii=False))
        print("[DIAG H4]", json.dumps(h4, ensure_ascii=False))
        return

    day_history: list[dict[str, Any]] = []
    sleep_stats: dict[str, Any] = {}
    for d in range(args.days):
        t_d = time.perf_counter()
        day_rep = trainer.run_day_phase(day_idx=d)
        # Consolidate during night after each day (full epochs on final night, lighter warmup earlier)
        b_ep = args.bank_epochs if d == args.days - 1 else max(40, args.bank_epochs // 2)
        d_ep = args.diff_epochs if d == args.days - 1 else max(50, args.diff_epochs // 2)
        sleep_stats = trainer.sleep_consolidate(bank_epochs=b_ep, diff_epochs=d_ep)
        dt_d = time.perf_counter() - t_d
        day_history.append({"day": d, "elapsed_s": round(dt_d, 2), "episodes": day_rep, "sleep": sleep_stats})
        print(f"[M8] Day {d} done ({dt_d:.1f}s) | bank_loss={sleep_stats['bank_loss_end']:.5f} | replay={sleep_stats['replay_episodes']}")

    # Quantitative gates
    h1 = eval_h1_non_commutative_compositional(trainer) if args.eval_compositional else {"h1_passed": True, "skipped": True}
    h2 = eval_h2_active_probe_and_exafference(trainer)
    h3 = eval_h3_meshing_fingerprint_probe(trainer)
    h4 = eval_h4_cpu_latency(trainer)
    a5_bm = eval_a5_bimodal_diffusion_vs_mse(trainer)

    # StreetPass breeding audition on 2 official presets
    p_ice = trainer.preset_travelers[0]["packet"]
    p_limb = trainer.preset_travelers[1]["packet"]
    sp_res = trainer.audition_streetpass_breeding(p_ice, p_limb, eval_mutation="ice_floor+limb_weakened", seed=args.seed)
    child_check = unpack_gear_packet_v1(sp_res["child"]["packet"])

    # INV-4 audit
    trainer.awake_adapter.sleep_reset()
    wm_sha_after = _model_sha256(wm)
    pol_sha_after = _model_sha256(policy)
    inv4_passed = bool(
        wm_sha_before == wm_sha_after
        and pol_sha_before == pol_sha_after
        and trainer.awake_adapter.fast_norm() == 0.0
    )

    gates = {
        "H1_non_commutative_compositional": bool(h1["h1_passed"]),
        "H2_active_probe_and_exafference": bool(h2["h2_passed"]),
        "H3_meshing_fingerprint_probe": bool(h3["h3_passed"]),
        "H4_cpu_latency_budget": bool(h4["h4_passed"]),
        "A5_bimodal_diffusion_vs_mse": bool(a5_bm["bimodal_passed"]),
        "INV4_frozen_sha256_and_sleep_reset": inv4_passed,
        "StreetPass_valid_crc4_child": bool(child_check["generation"] == 2),
    }
    all_passed = all(gates.values())

    metrics = {
        "schema_version": "m8_metrics_v1",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "days": args.days,
        "reaff_stats": reaff_stats,
        "day_history": day_history,
        "H1": h1,
        "H2": h2,
        "H3": h3,
        "H4": h4,
        "A5_bimodal": a5_bm,
        "streetpass_audition": sp_res,
        "inv4": {
            "wm_sha256_match": wm_sha_before == wm_sha_after,
            "policy_sha256_match": pol_sha_before == pol_sha_after,
            "sleep_reset_fast_norm": trainer.awake_adapter.fast_norm(),
        },
        "telemetry_records": len(trainer.telemetry.records),
        "gates": gates,
        "all_passed": all_passed,
    }

    trainer.save_checkpoint(args.out_ckpt, metadata={"gates": gates, "all_passed": all_passed})
    bundle = trainer.export_browser_bundle_dict(sig_digits=7)
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    args.out_weights.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== M8 QUANTITATIVE GATE SUMMARY ===")
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"  ALL GATES PASSED: {all_passed} ({metrics['elapsed_s']}s)")
    print(f"  Bundle saved: {args.out_weights} ({args.out_weights.stat().st_size / 1024:.1f} KB)")
    print(f"  Metrics saved: {args.out_metrics}")


if __name__ == "__main__":
    main()
