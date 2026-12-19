"""M8 Day/Night Sleep Consolidation, A6 Telemetry, IDEA-02 Priority Replay & StreetPass Breeding.

Implements:
- A6 `EpisodeTelemetryLogger`: zero-hot-loop-overhead post-episode logger recording
  `(env_context_summary, active_26bit_m_star, early_late_tick_ratio,
  interoceptive_telemetry={"sync_entropy": ..., "flow_fan_variance": ...})`.
  Strictly never fires safety gears on `flow_fan_variance` (`RISK-14`).
- `IDEA-02` `SurpriseReplayBuffer`: prioritizes peak-surprise failure->recovery episodes.
- `EmbodiedSleepTrainer`:
  1. Fits detached `ReafferenceDecoder (16->18)` on disjoint procedural standard rollouts.
  2. Trains `SparseTernaryGearBank (K=64, k<=4)` + `TwoPhaseTickGate (<150 params)`
     strictly on single mutations (`ice_floor`, `low_gravity`, `heavy_gravity`,
     `limb_weakened`, `actuator_swap`), keeping compound `A+B` strictly held out (`INV-7`)
     and frozen M6/M7 weights untouched (`INV-4`).
  3. Trains `ContextEncoder` + 4-step `LatentGearDiffusion` + matched `MSEGearSmith`
     (including physical bimodal mutated skill evaluation, `A5`).
  4. Executes 1st-layer StreetPass Sleep Breeding (crossover + diffusion mutation ->
     deterministic `PhysWorld` audition -> child packet with `generation = min(15, max+1)`).
  5. Exports `embodied_m8_seed42.pt` and unified M8 browser weights JSON (omitting
     M7's 636 KB `mse_baseline`, embedding 4 verified official traveler presets).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from haguruma.agent.embodied_adapt import (
    AWAKE_WARP_MODES,
    OnlineAwakeAdapter,
    PhysicsExafference,
    PhysicsSMCObserver,
    SafeMicroProbeGate,
    decode_m_star_26bit,
    encode_m_star_26bit,
    pack_gear_packet_v1,
    unpack_gear_packet_v1,
)
from haguruma.models.embodied_ctm import (
    ACTION_DIM,
    EmbodiedDeltaW,
    EmbodiedPolicy,
    build_embodied_input_68_np,
    export_ctm_weights_dict,
    extract_z_ctx_np,
)
from haguruma.models.flow_action_head import export_flow_weights_dict
from haguruma.models.latent_gear_diffusion import (
    ContextEncoder,
    GearDiffusionConfig,
    LatentGearDiffusion,
    MSEGearSmith,
    SparseTernaryGearBank,
    build_context_input_np,
    quantize_sparse_ternary_np,
)
from haguruma.models.latent_world import (
    LatentWorldModel,
    ReafferenceDecoder,
    WorldSurpriseTracker,
    export_browser_weights_dict as export_wm_browser_dict,
    fit_reafference_decoder,
)
from haguruma.phys_env import CPGController, PhysWorld, load_spec

# Canonical disjoint single-mutation gear slots (`k=2` per single mutation -> `k=4` on A+B).
# Group 0 (0..31): Stage 1 CTM fc1 (posture/gait/limb compensation).
# Group 1 (32..63): Stage 2 CTM fc2 + Flow block2 (output channel swap, traction, vertical trim).
SINGLE_MUTATION_GEAR_SLOTS: dict[str, tuple[tuple[int, ...], tuple[int, ...], int, int]] = {
    "limb_weakened": ((2, 7), (1, 1), 0, 1),
    "heavy_gravity": ((5, 11), (1, -1), 0, 1),
    "actuator_swap": ((34, 41), (1, 1), 0, 1),
    "ice_floor": ((36, 45), (1, -1), 0, 1),
    "low_gravity": ((38, 49), (-1, 1), 0, 1),
}

# Physical bimodal fork modes (two valid incompatible discrete gear modes whose average is 0)
BIMODAL_GEAR_MODES: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((52, 53), (1, 1)),
    ((52, 53), (-1, -1)),
)


def make_code_from_slot(indices: Sequence[int], signs: Sequence[int]) -> np.ndarray:
    code = np.zeros(64, dtype=np.int8)
    for idx, sgn in zip(indices, signs):
        code[int(idx)] = 1 if int(sgn) >= 0 else -1
    return code


def compose_gear_codes(code_a: Sequence[int] | np.ndarray, code_b: Sequence[int] | np.ndarray) -> np.ndarray:
    """Zero-shot compose two disjoint sparse ternary gear codes (`||m||_0 <= 4`)."""
    a = np.asarray(code_a, dtype=np.int8).reshape(64)
    b = np.asarray(code_b, dtype=np.int8).reshape(64)
    comb = np.clip(a.astype(np.int16) + b.astype(np.int16), -1, 1).astype(np.int8)
    nz = np.flatnonzero(comb != 0)
    if nz.size > 4:
        # Keep up to 2 from Group 0 and up to 2 from Group 1 deterministically
        g0 = [int(i) for i in nz if i < 32][:2]
        g1 = [int(i) for i in nz if i >= 32][:2]
        keep = g0 + g1
        out = np.zeros(64, dtype=np.int8)
        for i in keep:
            out[i] = comb[i]
        return out
    return comb


# ---------------------------------------------------------------------------
# A6: Zero-Hot-Loop-Overhead Episode Telemetry Logger
# ---------------------------------------------------------------------------

@dataclass
class EpisodeTelemetryRecord:
    episode_id: int
    mutation: str
    env_context_summary: dict[str, float]
    active_26bit_m_star: int
    packet: str
    early_late_tick_ratio: float
    interoceptive_telemetry: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpisodeTelemetryLogger:
    """Post-episode telemetry hook for future M9/M10 validation (A6, RISK-14 safe).

    Records summaries strictly after episode completion without altering M7 68-ch inputs
    or `obs[22:28]`, and never fires safety gears based on `flow_fan_variance`.
    """

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.records: list[EpisodeTelemetryRecord] = []

    def record_episode(
        self,
        *,
        episode_id: int,
        mutation: str,
        smc_summary: dict[str, float],
        exaff_summary: dict[str, float],
        m_star_26bit: int,
        packet: str,
        early_late_ratios: Sequence[float],
        sync_entropies: Sequence[float],
        flow_fan_variances: Sequence[float],
    ) -> EpisodeTelemetryRecord:
        el_mean = float(np.mean(early_late_ratios)) if early_late_ratios else 0.5
        se_mean = float(np.mean(sync_entropies)) if sync_entropies else 0.0
        fv_mean = float(np.mean(flow_fan_variances)) if flow_fan_variances else 0.0
        env_ctx = {
            "g_obs": float(smc_summary.get("g_obs", 9.81)),
            "mu_obs": float(smc_summary.get("mu_obs", 0.85)),
            "alpha_f": float(smc_summary.get("alpha_f", 1.0)),
            "alpha_r": float(smc_summary.get("alpha_r", 1.0)),
            "rho_swap": float(smc_summary.get("rho_swap", 0.0)),
            "exaff_z_mean": float(exaff_summary.get("exaff_z_mean", 0.0)),
            "exaff_z_peak": float(exaff_summary.get("exaff_z_peak", 0.0)),
        }
        rec = EpisodeTelemetryRecord(
            episode_id=int(episode_id),
            mutation=str(mutation),
            env_context_summary=env_ctx,
            active_26bit_m_star=int(m_star_26bit),
            packet=str(packet),
            early_late_tick_ratio=el_mean,
            interoceptive_telemetry={
                "sync_entropy": se_mean,
                "flow_fan_variance": fv_mean,
            },
        )
        self.records.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        return rec


# ---------------------------------------------------------------------------
# IDEA-02: Priority Surprise Replay Buffer
# ---------------------------------------------------------------------------

@dataclass
class ReplayEpisode:
    mutation: str
    seed: int
    peak_surprise: float
    progress_x: float
    upright_rate: float
    priority: float
    x68_samples: np.ndarray        # (N, 68)
    target_chunks: np.ndarray      # (N, 8, 4)
    ctx_in_vec: np.ndarray         # (73,)
    code_target: np.ndarray        # (64,) int8
    order_flag: int
    gain_bit: int


class SurpriseReplayBuffer:
    """IDEA-02 priority replay prioritizing peak-surprise failure->recovery trajectories."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = int(capacity)
        self.episodes: list[ReplayEpisode] = []

    def add(self, ep: ReplayEpisode) -> None:
        self.episodes.append(ep)
        if len(self.episodes) > self.capacity:
            # Drop lowest priority item
            drop_idx = min(range(len(self.episodes)), key=lambda i: self.episodes[i].priority)
            self.episodes.pop(drop_idx)

    @staticmethod
    def compute_priority(peak_surprise: float, progress_x: float, upright_rate: float) -> float:
        """Higher priority when surprise spiked AND recovery achieved upright progress."""
        recovery_bonus = max(0.2, float(upright_rate) + 0.5 * max(0.0, float(progress_x)))
        return float((1.0 + min(25.0, max(0.0, float(peak_surprise)))) * recovery_bonus)

    def sample_prioritized(self, n: int, rng: np.random.Generator) -> list[ReplayEpisode]:
        if not self.episodes:
            return []
        weights = np.array([max(1e-3, ep.priority) for ep in self.episodes], dtype=np.float64)
        probs = weights / weights.sum()
        idx = rng.choice(len(self.episodes), size=min(n, len(self.episodes)), replace=False, p=probs)
        return [self.episodes[int(i)] for i in idx]


# ---------------------------------------------------------------------------
# Closed-Loop M8 Evaluator & Day Episode Runner
# ---------------------------------------------------------------------------

def evaluate_m8_closed_loop(
    policy: EmbodiedPolicy,
    wm: LatentWorldModel,
    mutation: str,
    *,
    spec: dict[str, Any] | None = None,
    delta_w: EmbodiedDeltaW | None = None,
    awake_adapter: OnlineAwakeAdapter | None = None,
    smc_observer: PhysicsSMCObserver | None = None,
    exaff_adapter: PhysicsExafference | None = None,
    probe_gate: SafeMicroProbeGate | None = None,
    online_gear_forge_fn: Any = None,
    mode: str = "obstacle_course",
    steps: int = 300,
    seed: int = 42,
    num_samples: int = 6,
    use_mpc: bool = True,
    record_steps: bool = False,
) -> dict[str, Any]:
    """Run deterministic closed-loop `PhysWorld` rollout under M7 + optional M8 hooks."""
    sp = spec if spec is not None else load_spec()
    w = PhysWorld(mode=mode, mutation=mutation, seed=seed, spec=sp)

    tr = WorldSurpriseTracker(wm, horizon=8)
    obs = w.get_obs().astype(np.float32)
    tr.reset(obs, x0=w.x)
    if smc_observer is not None:
        smc_observer.reset(obs)
    if exaff_adapter is not None:
        exaff_adapter.reset()
    if probe_gate is not None:
        probe_gate.reset()

    act_prev = np.zeros(ACTION_DIM, dtype=np.float32)
    surp: dict[str, float] = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
    gen = torch.Generator().manual_seed(seed)

    cached_chunk: np.ndarray | None = None
    ptr = 0
    cert_now = 0.85
    el_ratios: list[float] = []
    sync_ents: list[float] = []
    fan_vars: list[float] = []
    peak_z = 0.0
    upright_steps = 0
    tipped = False
    max_abs_th = 0.0
    x68_buf: list[np.ndarray] = []
    act_hist: list[np.ndarray] = []
    last_smc: dict[str, Any] = {"smc_vec": np.array([1.0, 1.0, 0.85, 1.0, 0.0], dtype=np.float32)}
    last_ex: dict[str, Any] = {"inertial_rms": 0.0, "kinematic_rms": 0.0, "friction_rms": 0.0, "exaff_z": 0.0}
    peak_ex = {"inertial_rms": 0.0, "kinematic_rms": 0.0, "friction_rms": 0.0, "exaff_z": 0.0}
    active_dw: EmbodiedDeltaW | None = delta_w
    forged_info: dict[str, Any] | None = None
    forged_once = False

    with torch.no_grad():
        for s in range(steps):
            z_t = torch.from_numpy(tr._buf[-1]["z"])
            r1 = torch.zeros(wm.config.latent_dim, dtype=torch.float32)
            dw_step = awake_adapter.attach_to_delta_w(active_dw) if (awake_adapter is not None and awake_adapter.state.active) else active_dw

            if cached_chunk is None or ptr >= 4:
                noise = torch.randn((1, num_samples, 32), generator=gen, dtype=torch.float32)
                res = policy.act_with_mpc(
                    wm,
                    z_t,
                    r1,
                    surp,
                    obs,
                    act_prev,
                    num_samples=num_samples,
                    noise=noise,
                    delta_w=dw_step,
                    use_mpc=use_mpc,
                    use_np_fast=True,
                    return_stages=False,
                )
                cached_chunk = res["chunk"].detach().cpu().numpy()
                cert_now = float(res["certainty"])
                el_ratios.append(float(res.get("early_late_tick_ratio", 0.5)))
                sync_ents.append(float(res.get("sync_entropy", 0.0)))
                fan_vars.append(float(res.get("flow_fan_variance", 0.0)))
                ptr = 0

            act_base = cached_chunk[ptr].copy()
            ptr += 1

            act_exec = awake_adapter.modulate_action(act_base) if awake_adapter is not None else act_base
            is_p = False
            if probe_gate is not None:
                act_p, is_p = probe_gate.maybe_probe(obs, act_exec, certainty=cert_now)
                act_exec = np.asarray(act_p, dtype=np.float32)

            if record_steps:
                z_ctx_s = extract_z_ctx_np(tr._buf[-1]["z"], np.zeros(wm.config.latent_dim, dtype=np.float32), surp)
                x68_buf.append(build_embodied_input_68_np(obs, act_prev, z_ctx_s))
                act_hist.append(act_exec.copy())

            obs_next = w.step(act_exec)[0].astype(np.float32)
            z_pred = tr._np_predict_next(tr._sync_np_cache(), tr._buf[-1]["z"], act_exec)
            surp = tr.observe_transition(act_exec, obs_next, x_now=w.x)

            if smc_observer is not None:
                last_smc = smc_observer.observe(act_exec, obs_next, probe_active=is_p)
            if exaff_adapter is not None:
                last_ex = exaff_adapter.step(z_pred, obs_next, probe_active=is_p)
                for ek in peak_ex:
                    peak_ex[ek] = max(peak_ex[ek], float(last_ex.get(ek, 0.0)))

            m6_v = 0.0 if is_p else float(surp["z_score"])
            smc_z = float(last_smc.get("smc_z", 0.0))
            comb_z = max(m6_v, smc_z)
            peak_z = max(peak_z, comb_z)

            if awake_adapter is not None:
                awake_adapter.update_surprise(comb_z, smc_z)
                awake_adapter.observe_outcome(obs, obs_next, act_base, act_exec)

            if (
                online_gear_forge_fn is not None
                and (not forged_once)
                and (smc_z >= 3.5 or (awake_adapter is not None and awake_adapter.state.active and s >= 24))
            ):
                forged_info = online_gear_forge_fn(last_smc, last_ex, awake_adapter)
                if forged_info is not None and forged_info.get("delta_w") is not None:
                    active_dw = forged_info["delta_w"]
                    forged_once = True

            abs_th = abs(w.theta)
            max_abs_th = max(max_abs_th, abs_th)
            if abs_th < 0.85 and w.y > 0.35:
                upright_steps += 1
            else:
                if abs_th >= 1.05 or w.y <= 0.30:
                    tipped = True

            obs = obs_next
            act_prev = act_exec

    upright_rate = upright_steps / float(max(1, steps))
    # Composite survival + forward distance score used for audition & H1 comparison
    score = float(w.x + 1.2 * upright_rate - (0.8 if tipped else 0.0) - 0.15 * max_abs_th)

    target_chunks = None
    x68_arr = None
    if record_steps and len(act_hist) >= 8:
        n_valid = len(act_hist) - 7
        x68_arr = np.stack(x68_buf[:n_valid], axis=0)
        target_chunks = np.stack([np.stack(act_hist[i : i + 8], axis=0) for i in range(n_valid)], axis=0)

    return {
        "mutation": mutation,
        "seed": seed,
        "steps": steps,
        "x": float(w.x),
        "y": float(w.y),
        "max_abs_theta": float(max_abs_th),
        "upright_rate": float(upright_rate),
        "tipped": bool(tipped),
        "score": score,
        "peak_surprise": float(peak_z),
        "early_late_ratios": el_ratios,
        "sync_entropies": sync_ents,
        "flow_fan_variances": fan_vars,
        "smc_summary": {k: float(v) for k, v in last_smc.items() if k != "smc_vec"},
        "smc_vec": last_smc["smc_vec"],
        "exaff_summary": {
            "inertial_rms": float(min(6.0, peak_ex["inertial_rms"])),
            "kinematic_rms": float(min(6.0, peak_ex["kinematic_rms"])),
            "friction_rms": float(min(6.0, peak_ex["friction_rms"])),
            "exaff_z": float(min(8.0, peak_ex["exaff_z"])),
            "exaff_z_mean": float(last_ex.get("exaff_z", 0.0)),
            "exaff_z_peak": float(peak_z),
        },
        "x68_samples": x68_arr,
        "target_chunks": target_chunks,
        "forged_info": forged_info,
    }


def _collect_single_mutation_teacher_data(
    policy: EmbodiedPolicy,
    wm: LatentWorldModel,
    spec: dict[str, Any],
    *,
    seed: int = 42,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Generate clean target `(x68, chunk)` pairs strictly for SINGLE mutations (`INV-7`: zero A+B!).

    Uses reality-wall (`PhysWorld` + `OnlineAwakeAdapter` + `CPGController`) and exact
    physical actuator un-swapping for `actuator_swap`.
    """
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    cpg = CPGController(spec)

    # 1. actuator_swap teacher: M7 policy un-swapped actions [a2,a3,a0,a1] + top CPG mode 5
    x68_sw: list[np.ndarray] = []
    ch_sw: list[np.ndarray] = []
    for sd in (seed, seed + 1):
        w_std = PhysWorld(mode="obstacle_course", mutation="standard", seed=sd, spec=spec)
        tr_std = WorldSurpriseTracker(wm)
        obs = w_std.get_obs().astype(np.float32)
        tr_std.reset(obs, x0=w_std.x)
        act_prev_sw = np.zeros(4, dtype=np.float32)
        act_prev_std = np.zeros(4, dtype=np.float32)
        surp: dict[str, float] = {"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}
        gen = torch.Generator().manual_seed(sd)
        with torch.no_grad():
            for _s in range(220):
                z_t = torch.from_numpy(tr_std._buf[-1]["z"])
                r1 = torch.zeros(16, dtype=torch.float32)
                noise = torch.randn((1, 6, 32), generator=gen, dtype=torch.float32)
                res = policy.act_with_mpc(
                    wm, z_t, r1, surp, obs, act_prev_std, num_samples=6, noise=noise, return_stages=False
                )
                chunk_std = res["chunk"].numpy()
                chunk_sw = chunk_std[:, [2, 3, 0, 1]].copy()
                for z_inj in (0.0, 4.5):
                    surp_inj = {"s_1": z_inj, "s_3": z_inj, "z_1": z_inj * 2.0, "z_3": z_inj, "z_score": z_inj * 2.0}
                    z_ctx_s = extract_z_ctx_np(tr_std._buf[-1]["z"], np.zeros(16, dtype=np.float32), surp_inj)
                    x68_sw.append(build_embodied_input_68_np(obs, act_prev_sw, z_ctx_s))
                    ch_sw.append(chunk_sw)
                act_step = chunk_std[0]
                obs = w_std.step(act_step)[0].astype(np.float32)
                surp = tr_std.observe_transition(act_step, obs, x_now=w_std.x)
                act_prev_std = act_step
                act_prev_sw = act_step[[2, 3, 0, 1]].copy()
    out["actuator_swap"] = (torch.from_numpy(np.stack(x68_sw)), torch.from_numpy(np.stack(ch_sw)))

    # 2. Other 4 single mutations + ice_floor bimodal alt mode (`mode 6`) across 2 seeds
    # Top verified CPG warp modes on single mutations (never compound A+B!):
    # ice_floor -> 3 (+0.462m, 100% up), ice_floor_alt -> 6 (+0.294m, 100% up),
    # limb_weakened -> 3 (+2.482m, 100% up), low_gravity -> 7 (+0.434m, 100% up),
    # heavy_gravity -> 0 (+0.387m, 100% up).
    mut_mode_map = {
        "limb_weakened": ("limb_weakened", 3),
        "ice_floor": ("ice_floor", 3),
        "ice_floor_neg": ("ice_floor", 6),
        "low_gravity": ("low_gravity", 7),
        "heavy_gravity": ("heavy_gravity", 0),
    }
    for key, (world_mut, mode_idx) in mut_mode_map.items():
        xs, cs = [], []
        wm_warp = AWAKE_WARP_MODES[mode_idx]
        stride_g, knee_g, fr_mix, sw_mix, fwd_b, pitch_t = wm_warp
        for sd in (seed, seed + 1):
            w_m = PhysWorld(mode="obstacle_course", mutation=world_mut, seed=sd, spec=spec)
            tr_m = WorldSurpriseTracker(wm)
            obs = w_m.get_obs().astype(np.float32)
            tr_m.reset(obs, x0=w_m.x)
            act_list: list[np.ndarray] = []
            obs_list: list[np.ndarray] = [obs.copy()]
            z_list: list[np.ndarray] = [tr_m._buf[-1]["z"].copy()]
            surp_list: list[dict[str, float]] = [{"s_1": 0.0, "s_3": 0.0, "z_1": 0.0, "z_3": 0.0, "z_score": 0.0}]
            for s in range(250):
                base = np.array(cpg.act(obs, s), dtype=np.float32)
                swapped = base[[2, 3, 0, 1]]
                mixed = (1.0 - sw_mix) * base + sw_mix * swapped
                a_exec = mixed.copy()
                f_scale = max(0.25, float(stride_g + fr_mix))
                r_scale = max(0.25, float(stride_g - fr_mix))
                a_exec[0] = np.clip(a_exec[0] * f_scale + fwd_b + pitch_t, -1.0, 1.0)
                a_exec[1] = np.clip(a_exec[1] * knee_g - 0.5 * pitch_t, -1.0, 1.0)
                a_exec[2] = np.clip(a_exec[2] * r_scale + fwd_b - pitch_t, -1.0, 1.0)
                a_exec[3] = np.clip(a_exec[3] * knee_g + 0.5 * pitch_t, -1.0, 1.0)
                act_list.append(a_exec)
                obs = w_m.step(a_exec)[0].astype(np.float32)
                sp_now = tr_m.observe_transition(a_exec, obs, x_now=w_m.x)
                obs_list.append(obs.copy())
                z_list.append(tr_m._buf[-1]["z"].copy())
                surp_list.append(sp_now)

            n_v = len(act_list) - 8
            act_prev_m = np.zeros(4, dtype=np.float32)
            for i in range(n_v):
                z_ctx_m = extract_z_ctx_np(z_list[i], np.zeros(16, dtype=np.float32), surp_list[i])
                xs.append(build_embodied_input_68_np(obs_list[i], act_prev_m, z_ctx_m))
                cs.append(np.stack(act_list[i : i + 8], axis=0))
                act_prev_m = act_list[i]
        out[key] = (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(cs)))

    return out


# ---------------------------------------------------------------------------
# Day/Night Trainer, Bimodal Benchmark & StreetPass Breeding
# ---------------------------------------------------------------------------

class EmbodiedSleepTrainer:
    """Orchestrates M8 Day/Night cycles, single-mutation gear distillation, diffusion forging & StreetPass."""

    def __init__(
        self,
        wm: LatentWorldModel,
        policy: EmbodiedPolicy,
        *,
        spec: dict[str, Any] | None = None,
        seed: int = 42,
        log_path: str | Path | None = None,
    ) -> None:
        self.wm = wm
        self.policy = policy
        self.wm.eval()
        self.policy.eval()
        for p in self.wm.parameters():
            p.requires_grad_(False)
        for p in self.policy.parameters():
            p.requires_grad_(False)

        self.spec = spec if spec is not None else load_spec()
        self.seed = int(seed)
        self.cfg = GearDiffusionConfig()
        self.gear_bank = SparseTernaryGearBank(self.cfg)
        self.ctx_encoder = ContextEncoder(in_dim=self.cfg.ctx_in_dim, hidden_dim=48, out_dim=self.cfg.ctx_dim)
        self.gear_diffusion = LatentGearDiffusion(self.cfg)
        self.mse_smith = MSEGearSmith(self.cfg)

        self.awake_adapter = OnlineAwakeAdapter()
        self.smc_observer = PhysicsSMCObserver(self.spec)
        self.probe_gate = SafeMicroProbeGate(self.spec)
        self.replay = SurpriseReplayBuffer(capacity=128)
        self.telemetry = EpisodeTelemetryLogger(log_path=log_path)
        self.exaff_adapter: PhysicsExafference | None = None
        self.preset_travelers: list[dict[str, Any]] = []

    def ensure_reafference_decoder(self) -> dict[str, Any]:
        """Fit and attach detached 16->18 `ReafferenceDecoder` if not already attached."""
        if self.wm.reaff_decoder is not None:
            self.exaff_adapter = PhysicsExafference(self.wm.reaff_decoder)
            return {"already_attached": True}

        # Collect disjoint bidirectional procedural standard rollouts (0 overlap with canonical)
        rng = random.Random(101 + self.seed)
        cpg = CPGController(self.spec)
        obs_eps: list[np.ndarray] = []
        act_eps: list[np.ndarray] = []
        for ep in range(16):
            w = PhysWorld(mode="food_chase", mutation="standard", seed=10100 + ep, spec=self.spec)
            w.clear_obstacles()
            cursor = -2.0
            for _ in range(6):
                ww = rng.uniform(0.6, 1.5)
                w.add_obstacle(cursor, 0.0, ww, rng.uniform(0.025, 0.07))
                cursor += ww + rng.uniform(0.8, 2.0)
            w.x = rng.uniform(-1.0, 4.0)
            w.set_food(w.x + rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 6.0), rng.uniform(0.65, 1.1))
            ob_l = [w.get_obs().astype(np.float32)]
            ac_l: list[np.ndarray] = []
            for s in range(160):
                a = np.asarray(cpg.act(ob_l[-1], s), dtype=np.float32)
                if ep % 2 == 1:
                    a = np.clip(a + rng.uniform(-0.05, 0.05), -1.0, 1.0).astype(np.float32)
                ac_l.append(a)
                ob_l.append(w.step(a)[0].astype(np.float32))
            obs_eps.append(np.stack(ob_l, axis=0))
            act_eps.append(np.stack(ac_l, axis=0))

        dec, stats = fit_reafference_decoder(self.wm, obs_eps, act_eps, ridge=1e-2)
        self.wm.attach_reaff_decoder(dec)
        self.exaff_adapter = PhysicsExafference(dec)
        return stats

    def run_day_phase(self, day_idx: int, mutations: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Run awake day episodes on single mutations (`standard` + single faults), log A6 & IDEA-02."""
        self.ensure_reafference_decoder()
        muts = list(mutations) if mutations is not None else [
            "standard",
            "ice_floor",
            "low_gravity",
            "heavy_gravity",
            "limb_weakened",
            "actuator_swap",
        ]
        day_reports: list[dict[str, Any]] = []
        for idx_m, mut in enumerate(muts):
            self.awake_adapter.sleep_reset()
            ep_seed = self.seed + day_idx * 100 + idx_m

            # Day > 0: label-free online perception -> LatentGearDiffusion forging (zero `mut` lookup!)
            forge_cb = None
            if day_idx > 0:
                def _online_forge(smc_now: dict[str, Any], ex_now: dict[str, Any], adapter: OnlineAwakeAdapter | None) -> dict[str, Any]:
                    c_p = (
                        self.gear_bank.project_w_fast_ab(
                            (adapter.A_fc1, adapter.B_fc1),
                            (adapter.A_fc2, adapter.B_fc2),
                            (adapter.A_flow, adapter.B_flow),
                        )
                        if adapter is not None
                        else np.zeros(64, dtype=np.float32)
                    )
                    inf = self.infer_gear_code_from_perception(smc_now, ex_now, c_p, seed=ep_seed)
                    dw_f = self.gear_bank.build_delta_w_from_code(
                        inf["code"], order_flag=inf["order_flag"], gain_bit=inf["gain_bit"]
                    )
                    inf["delta_w"] = dw_f
                    return inf
                forge_cb = _online_forge

            res = evaluate_m8_closed_loop(
                self.policy,
                self.wm,
                mut,
                spec=self.spec,
                delta_w=None,
                awake_adapter=self.awake_adapter,
                smc_observer=self.smc_observer,
                exaff_adapter=self.exaff_adapter,
                probe_gate=self.probe_gate,
                online_gear_forge_fn=forge_cb,
                steps=240,
                seed=ep_seed,
                record_steps=True,
            )

            # Gauge-invariant projection of awake W_fast -> c_proj (64,)
            c_proj = self.gear_bank.project_w_fast_ab(
                (self.awake_adapter.A_fc1, self.awake_adapter.B_fc1),
                (self.awake_adapter.A_fc2, self.awake_adapter.B_fc2),
                (self.awake_adapter.A_flow, self.awake_adapter.B_flow),
            )
            ctx_in = build_context_input_np(res["exaff_summary"], res, c_proj)

            # Training target slot for single-mutation sleep bank (M8 supervised slot boundary)
            if mut in SINGLE_MUTATION_GEAR_SLOTS:
                sl_idx, sl_sgn, ord_f, g_b = SINGLE_MUTATION_GEAR_SLOTS[mut]
                code_t = make_code_from_slot(sl_idx, sl_sgn)
            else:
                code_t = np.zeros(64, dtype=np.int8)
                ord_f, g_b = 0, 1

            # Telemetry records the ACTUALLY active forged gear when Day > 0 forged one
            f_info = res.get("forged_info")
            if f_info is not None:
                tel_code = f_info["code"]
                tel_ord = int(f_info["order_flag"])
                tel_gain = int(f_info["gain_bit"])
            else:
                tel_code = np.zeros(64, dtype=np.int8)
                tel_ord, tel_gain = 0, 1
            m_star = encode_m_star_26bit(tel_code, order_flag=tel_ord, gain_bit=tel_gain)
            pkt = str(
                pack_gear_packet_v1(
                    tel_code,
                    order_flag=tel_ord,
                    gain_bit=tel_gain,
                    origin_mutation=mut,
                    generation=day_idx,
                )["packet"]
            )
            ep_id = len(self.telemetry.records)
            self.telemetry.record_episode(
                episode_id=ep_id,
                mutation=mut,
                smc_summary=res["smc_summary"],
                exaff_summary=res["exaff_summary"],
                m_star_26bit=m_star,
                packet=pkt,
                early_late_ratios=res["early_late_ratios"],
                sync_entropies=res["sync_entropies"],
                flow_fan_variances=res["flow_fan_variances"],
            )

            if res["x68_samples"] is not None and res["target_chunks"] is not None:
                prio = self.replay.compute_priority(res["peak_surprise"], res["x"], res["upright_rate"])
                self.replay.add(
                    ReplayEpisode(
                        mutation=mut,
                        seed=ep_seed,
                        peak_surprise=res["peak_surprise"],
                        progress_x=res["x"],
                        upright_rate=res["upright_rate"],
                        priority=prio,
                        x68_samples=res["x68_samples"],
                        target_chunks=res["target_chunks"],
                        ctx_in_vec=ctx_in,
                        code_target=code_t,
                        order_flag=ord_f,
                        gain_bit=g_b,
                    )
                )
            day_reports.append(
                {
                    "mutation": mut,
                    "x": round(res["x"], 4),
                    "upright_rate": round(res["upright_rate"], 4),
                    "peak_surprise": round(res["peak_surprise"], 3),
                    "fast_norm": round(self.awake_adapter.fast_norm(), 4),
                    "packet": pkt,
                }
            )
            self.awake_adapter.sleep_reset()
        return day_reports

    def sleep_consolidate(
        self,
        *,
        bank_epochs: int = 130,
        diff_epochs: int = 160,
        batch_size: int = 48,
    ) -> dict[str, Any]:
        """Night sleep phase: distill single-mutation gears + train Diffusion & MSEGearSmith (`INV-4` safe)."""
        self.ensure_reafference_decoder()
        torch.manual_seed(self.seed)
        np_rng = np.random.default_rng(self.seed)

        # 1. Single-mutation teacher distillation into SparseTernaryGearBank + TwoPhaseTickGate
        teacher_data = _collect_single_mutation_teacher_data(self.policy, self.wm, self.spec, seed=self.seed)
        bank_params = list(self.gear_bank.parameters())
        opt_bank = torch.optim.AdamW(bank_params, lr=1.2e-2, weight_decay=1e-4)
        sched_bank = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bank, T_max=max(1, bank_epochs), eta_min=2e-3)

        bank_gen = torch.Generator().manual_seed(self.seed + 7)
        bank_losses: list[float] = []
        self.gear_bank.train()

        # Train both the 5 canonical single-mutation slots AND the 2 physical bimodal ice_floor skills
        train_specs: list[tuple[str, tuple[int, ...], tuple[int, ...], int, int]] = [
            (mut, *slot) for mut, slot in SINGLE_MUTATION_GEAR_SLOTS.items()
        ]
        train_specs.append(("ice_floor", BIMODAL_GEAR_MODES[0][0], BIMODAL_GEAR_MODES[0][1], 0, 1))
        train_specs.append(("ice_floor_neg", BIMODAL_GEAR_MODES[1][0], BIMODAL_GEAR_MODES[1][1], 0, 1))

        for _ep in range(bank_epochs):
            tot_loss_ep = 0.0
            for data_key, sl_idx, sl_sgn, ord_f, g_b in train_specs:
                x68_all, ch_all = teacher_data[data_key]
                c_vec = torch.from_numpy(make_code_from_slot(sl_idx, sl_sgn).astype(np.float32))
                dw = self.gear_bank.build_soft_delta_w_torch(c_vec, order_flag=ord_f, gain_scale=1.0 if g_b else 0.5)

                b_idx = torch.randint(0, x68_all.shape[0], (min(batch_size, x68_all.shape[0]),), generator=bank_gen)
                xb = x68_all.index_select(0, b_idx)
                yb = ch_all.index_select(0, b_idx)

                aux = self.policy.ctm(xb, max_ticks=6, delta_w=dw, adaptive_halt=False, return_aux=True)
                cond = aux["cond"]
                fc_scale = self.gear_bank.tick_gate.to_spec().eval_flow_couple_torch(aux["s_vec"])
                dw_flow = dw.bind_flow_scale(fc_scale)

                # Differentiable 4-step Flow ODE chunk loss across stochastic fan + velocity matching
                ns = torch.randn((xb.shape[0], 1, 32), generator=bank_gen) * 0.65
                pred_chunks = self.policy.flow_head.sample(
                    cond, num_samples=1, noise=ns, temperature=1.0, delta_w=dw_flow
                ).squeeze(1)
                chunk_loss = F.mse_loss(pred_chunks, yb)
                _, fm_loss = self.policy.flow_head.compute_flow_loss(cond, yb, delta_w=dw_flow)
                coh_loss = self.gear_bank.coherence_loss()
                loss = chunk_loss + 0.35 * fm_loss + 0.04 * coh_loss

                opt_bank.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bank_params, 2.0)
                opt_bank.step()
                tot_loss_ep += float(loss.item())
            sched_bank.step()
            bank_losses.append(tot_loss_ep / float(len(train_specs)))
        self.gear_bank.eval()

        # 2. Build ContextEncoder + LatentGearDiffusion + MSEGearSmith training dataset
        # Combine IDEA-02 prioritized day episodes + clean physical single-mutation context prototypes
        # + physical bimodal skill samples (mode + and mode - under identical context!).
        ctx_inputs: list[np.ndarray] = []
        code_targets: list[np.ndarray] = []
        ord_targets: list[int] = []
        gain_targets: list[int] = []

        # Single-mutation prototypes (plus jittered awake W_fast projections via gauge-invariant map)
        proto_smc = {
            "standard": [1.0, 1.0, 0.85, 1.0, 0.0],
            "ice_floor": [1.0, 1.0, 0.06, 1.0, 0.0],
            "low_gravity": [1.0, 1.0, 0.85, 0.45, 0.0],
            "heavy_gravity": [1.0, 1.0, 0.85, 1.85, 0.0],
            "limb_weakened": [0.25, 1.0, 0.85, 1.0, 0.0],
            "actuator_swap": [1.0, 1.0, 0.85, 1.0, 1.0],
        }
        proto_ex = {
            "standard": [0.4, 0.4, 0.3, 0.0],
            "ice_floor": [1.2, 0.8, 3.8, 4.5],
            "low_gravity": [4.2, 0.9, 0.4, 6.0],
            "heavy_gravity": [4.8, 1.1, 0.5, 6.5],
            "limb_weakened": [1.1, 3.8, 0.5, 5.2],
            "actuator_swap": [1.8, 4.5, 0.8, 7.0],
        }

        # Primary dataset: real IDEA-02 prioritized day episodes (Exafference + SMC + gauge-invariant W_fast c_proj)
        for rep in self.replay.sample_prioritized(len(self.replay.episodes), np_rng):
            repeats = 6 if rep.peak_surprise >= 3.0 else 4
            for r_i in range(repeats):
                vec = rep.ctx_in_vec.astype(np.float32).copy()
                if r_i > 0:
                    vec[:4] += np_rng.normal(0.0, 0.08, 4).astype(np.float32)
                    vec[4:9] += np_rng.normal(0.0, 0.015, 5).astype(np.float32)
                    vec[9:] += np_rng.normal(0.0, 0.03, 64).astype(np.float32)
                ctx_inputs.append(vec)
                code_targets.append(rep.code_target)
                ord_targets.append(rep.order_flag)
                gain_targets.append(rep.gain_bit)

        # Balanced physical single-mutation calibration prototypes (covering clean SMC/Exafference ranges)
        for mut, (sl_idx, sl_sgn, ord_f, g_b) in SINGLE_MUTATION_GEAR_SLOTS.items():
            c_t = make_code_from_slot(sl_idx, sl_sgn)
            for _ in range(20):
                ex_j = np.array(proto_ex[mut], dtype=np.float32) + np_rng.normal(0.0, 0.15, 4).astype(np.float32)
                sm_j = np.array(proto_smc[mut], dtype=np.float32) + np_rng.normal(0.0, 0.03, 5).astype(np.float32)
                cp_j = c_t.astype(np.float32) * np_rng.uniform(0.0, 0.8) + np_rng.normal(0.0, 0.04, 64).astype(np.float32)
                ctx_inputs.append(np.concatenate([ex_j, sm_j, cp_j]).astype(np.float32))
                code_targets.append(c_t)
                ord_targets.append(ord_f)
                gain_targets.append(g_b)

        # Standard (zero gear) calibration
        c_zero = np.zeros(64, dtype=np.int8)
        for _ in range(16):
            ex_j = np.array(proto_ex["standard"], dtype=np.float32) + np_rng.normal(0.0, 0.10, 4).astype(np.float32)
            sm_j = np.array(proto_smc["standard"], dtype=np.float32) + np_rng.normal(0.0, 0.02, 5).astype(np.float32)
            cp_j = np_rng.normal(0.0, 0.04, 64).astype(np.float32)
            ctx_inputs.append(np.concatenate([ex_j, sm_j, cp_j]).astype(np.float32))
            code_targets.append(c_zero)
            ord_targets.append(0)
            gain_targets.append(1)

        # Physical bimodal fork context (identical context -> 50% mode + / 50% mode -)
        bimodal_ctx = np.concatenate(
            [
                np.array([1.5, 2.0, 2.5, 4.0], dtype=np.float32),
                np.array([1.0, 1.0, 0.40, 1.0, 0.0], dtype=np.float32),
                np.zeros(64, dtype=np.float32),
            ]
        ).astype(np.float32)
        c_bm_pos = make_code_from_slot(*BIMODAL_GEAR_MODES[0])
        c_bm_neg = make_code_from_slot(*BIMODAL_GEAR_MODES[1])
        for _ in range(48):
            jit = np_rng.normal(0.0, 0.02, 73).astype(np.float32)
            jit[9:] = 0.0
            ctx_inputs.append((bimodal_ctx + jit).astype(np.float32))
            code_targets.append(c_bm_pos)
            ord_targets.append(0)
            gain_targets.append(1)
            ctx_inputs.append((bimodal_ctx - jit).astype(np.float32))
            code_targets.append(c_bm_neg)
            ord_targets.append(0)
            gain_targets.append(1)

        x_ctx_t = torch.from_numpy(np.stack(ctx_inputs))
        y_code_t = torch.from_numpy(np.stack(code_targets).astype(np.float32))
        y_ord_t = torch.tensor(ord_targets, dtype=torch.float32)
        y_gain_t = torch.tensor(gain_targets, dtype=torch.float32)

        # Train ContextEncoder + LatentGearDiffusion jointly, then freeze ContextEncoder & train MSEGearSmith on identical inputs
        diff_params = list(self.ctx_encoder.parameters()) + list(self.gear_diffusion.parameters())
        opt_diff = torch.optim.AdamW(diff_params, lr=4e-3, weight_decay=1e-4)
        diff_gen = torch.Generator().manual_seed(self.seed + 99)
        self.ctx_encoder.train()
        self.gear_diffusion.train()
        for _ in range(diff_epochs):
            perm = torch.randperm(x_ctx_t.shape[0], generator=diff_gen)
            for start in range(0, x_ctx_t.shape[0], 64):
                idx = perm[start : start + 64]
                ctx_h = self.ctx_encoder(x_ctx_t.index_select(0, idx))
                loss, _ = self.gear_diffusion.compute_loss(
                    ctx_h,
                    y_code_t.index_select(0, idx),
                    y_ord_t.index_select(0, idx),
                    y_gain_t.index_select(0, idx),
                    generator=diff_gen,
                )
                opt_diff.zero_grad()
                loss.backward()
                opt_diff.step()
        self.ctx_encoder.eval()
        self.gear_diffusion.eval()

        with torch.no_grad():
            ctx_frozen = self.ctx_encoder(x_ctx_t)
        opt_mse = torch.optim.AdamW(self.mse_smith.parameters(), lr=4e-3, weight_decay=1e-4)
        self.mse_smith.train()
        for _ in range(diff_epochs):
            perm = torch.randperm(ctx_frozen.shape[0], generator=diff_gen)
            for start in range(0, ctx_frozen.shape[0], 64):
                idx = perm[start : start + 64]
                loss, _ = self.mse_smith.compute_loss(
                    ctx_frozen.index_select(0, idx),
                    y_code_t.index_select(0, idx),
                    y_ord_t.index_select(0, idx),
                    y_gain_t.index_select(0, idx),
                )
                opt_mse.zero_grad()
                loss.backward()
                opt_mse.step()
        self.mse_smith.eval()

        # Build 4 official verified traveler preset codes for M8 browser demo
        self.preset_travelers = []
        for pname, mut_key in (
            ("氷床すべり姫", "ice_floor"),
            ("片脚バランス師", "limb_weakened"),
            ("あべこべ配線匠", "actuator_swap"),
            ("低重力ジャンパー", "low_gravity"),
        ):
            sl_idx, sl_sgn, ord_f, g_b = SINGLE_MUTATION_GEAR_SLOTS[mut_key]
            pkt_d = pack_gear_packet_v1(
                make_code_from_slot(sl_idx, sl_sgn),
                order_flag=ord_f,
                gain_bit=g_b,
                origin_mutation=mut_key,
                generation=1,
            )
            self.preset_travelers.append(
                {
                    "name": pname,
                    "packet": pkt_d["packet"],
                    "origin_name": pkt_d["origin_name"],
                    "generation": pkt_d["generation"],
                }
            )

        return {
            "bank_loss_start": round(bank_losses[0], 5),
            "bank_loss_end": round(bank_losses[-1], 5),
            "replay_episodes": len(self.replay.episodes),
            "presets": self.preset_travelers,
        }

    def infer_gear_code_from_perception(
        self,
        smc_summary: dict[str, Any],
        exaff_summary: dict[str, Any],
        c_proj: np.ndarray | None = None,
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Label-free gear code inference purely from online perception + LatentGearDiffusion (`A3/H3`).

        If `PhysicsSMCObserver` signals multiple simultaneous anomalies (zero ground-truth labels),
        each detected anomaly channel queries `LatentGearDiffusion` independently and composes into
        a sparse `k<=4` 26-bit `m*` packet.
        """
        c_vec = np.zeros(64, dtype=np.float32) if c_proj is None else np.asarray(c_proj, dtype=np.float32).reshape(64)
        smc_vec = np.asarray(smc_summary.get("smc_vec", [1.0, 1.0, 0.85, 1.0, 0.0]), dtype=np.float32)

        # Isolate active SMCObserver channels strictly from numerical sensor estimates (no labels!)
        fault_masks: list[np.ndarray] = []
        if float(smc_vec[0]) < 0.78 or float(smc_vec[1]) < 0.78:
            sv = np.array([min(float(smc_vec[0]), 0.35), min(float(smc_vec[1]), 1.0), 0.85, 1.0, 0.0], dtype=np.float32)
            fault_masks.append(sv)
        if float(smc_vec[2]) < 0.45:
            sv = np.array([1.0, 1.0, float(smc_vec[2]), 1.0, 0.0], dtype=np.float32)
            fault_masks.append(sv)
        if float(smc_vec[3]) < 0.72:
            sv = np.array([1.0, 1.0, 0.85, float(smc_vec[3]), 0.0], dtype=np.float32)
            fault_masks.append(sv)
        elif float(smc_vec[3]) > 1.35:
            sv = np.array([1.0, 1.0, 0.85, float(smc_vec[3]), 0.0], dtype=np.float32)
            fault_masks.append(sv)
        if float(smc_vec[4]) >= 0.30:
            sv = np.array([1.0, 1.0, 0.85, 1.0, max(float(smc_vec[4]), 0.85)], dtype=np.float32)
            fault_masks.append(sv)

        rng = np.random.default_rng(self.seed + seed)
        if len(fault_masks) <= 1:
            sv_use = fault_masks[0] if len(fault_masks) == 1 else smc_vec
            ctx_in = build_context_input_np(exaff_summary, {"smc_vec": sv_use}, c_vec)
            ctx_h = self.ctx_encoder.encode_np(ctx_in)
            noise = rng.normal(0.0, 0.35, (4, 64)).astype(np.float32)
            out = self.gear_diffusion.sample_np(ctx_h, num_samples=4, noise_np=noise)
            c_mean = out["continuous"].mean(axis=0)
            code = quantize_sparse_ternary_np(c_mean, thresh=0.25, min_active=1 if len(fault_masks) == 1 else 0)
            ord_f = int(out["order_flag"])
            g_b = int(out["gain_bit"])
        else:
            code = np.zeros(64, dtype=np.int8)
            ord_f, g_b = 0, 1
            c_zero = np.zeros(64, dtype=np.float32)
            for sv in fault_masks[:2]:
                ctx_in = build_context_input_np(exaff_summary, {"smc_vec": sv}, c_zero)
                ctx_h = self.ctx_encoder.encode_np(ctx_in)
                noise = rng.normal(0.0, 0.35, (4, 64)).astype(np.float32)
                out = self.gear_diffusion.sample_np(ctx_h, num_samples=4, noise_np=noise)
                c_mean = out["continuous"].mean(axis=0)
                c_single = quantize_sparse_ternary_np(c_mean, k_max=2, thresh=0.25, min_active=1)
                code = compose_gear_codes(code, c_single)
        m_star = encode_m_star_26bit(code, order_flag=ord_f, gain_bit=g_b)
        return {"code": code, "order_flag": ord_f, "gain_bit": g_b, "m_star_26bit": m_star}

    def audition_streetpass_breeding(
        self,
        parent_packet: str,
        guest_packet: str,
        *,
        eval_mutation: str | None = None,
        seed: int = 42,
        steps: int = 180,
    ) -> dict[str, Any]:
        """1st-layer StreetPass Sleep Breeding: crossover + diffusion mutation -> PhysWorld audition."""
        pa = unpack_gear_packet_v1(parent_packet)
        pb = unpack_gear_packet_v1(guest_packet)
        target_mut = eval_mutation or (
            pb["origin_name"] if pb["origin_name"] != "standard" else pa["origin_name"]
        )
        if pa["origin_name"] not in ("standard", pb["origin_name"]) and pb["origin_name"] != "standard" and eval_mutation is None:
            target_mut = f"{pb['origin_name']}+{pa['origin_name']}"

        # Build crossover + diffusion-mutated child candidates (max 4 active gears)
        c_a = pa["code"].astype(np.int8)
        c_b = pb["code"].astype(np.int8)
        c_cross = compose_gear_codes(c_a, c_b)

        rng = np.random.default_rng(seed)
        cands: list[tuple[str, np.ndarray, int, int]] = [
            ("parent", c_a, pa["order_flag"], pa["gain_bit"]),
            ("guest", c_b, pb["order_flag"], pb["gain_bit"]),
            ("crossover", c_cross, 0, 1),
        ]
        # Sample diffusion candidates seeded around crossover context
        ctx_in = np.zeros(self.cfg.ctx_in_dim, dtype=np.float32)
        ctx_in[9:] = c_cross.astype(np.float32)
        ctx_np = self.ctx_encoder.encode_np(ctx_in)
        diff_res = self.gear_diffusion.sample_np(ctx_np, num_samples=3, noise_np=rng.normal(0.0, 1.0, (3, 64)).astype(np.float32))
        for i, dc in enumerate(diff_res["codes"]):
            cands.append((f"diff_mut_{i}", compose_gear_codes(c_cross, dc), diff_res["order_flag"], diff_res["gain_bit"]))

        scored: list[dict[str, Any]] = []
        for label, code_c, ord_f, g_b in cands:
            dw = self.gear_bank.build_delta_w_from_code(code_c, order_flag=ord_f, gain_bit=g_b)
            ev = evaluate_m8_closed_loop(
                self.policy,
                self.wm,
                target_mut,
                spec=self.spec,
                delta_w=dw,
                steps=steps,
                seed=seed,
                use_mpc=True,
            )
            scored.append(
                {
                    "label": label,
                    "code": code_c,
                    "order_flag": ord_f,
                    "gain_bit": g_b,
                    "x": ev["x"],
                    "upright_rate": ev["upright_rate"],
                    "tipped": ev["tipped"],
                    "score": ev["score"],
                    "peak_surprise": ev["peak_surprise"],
                }
            )

        parent_res = scored[0]
        guest_res = scored[1]
        children = scored[2:]
        best_child = max(children, key=lambda r: r["score"])

        if guest_res["score"] > parent_res["score"]:
            elite_parent = guest_res
            elite_source = "guest"
            elite_gen = int(pb["generation"])
            elite_origin = pb["origin_name"]
        else:
            elite_parent = parent_res
            elite_source = "parent"
            elite_gen = int(pa["generation"])
            elite_origin = pa["origin_name"]

        adopted_child = bool(best_child["score"] > elite_parent["score"])
        if adopted_child:
            selected_res = best_child
            selected_source = "child"
            selected_gen = min(15, max(int(pa["generation"]), int(pb["generation"])) + 1)
            selected_origin = target_mut
        else:
            selected_res = elite_parent
            selected_source = elite_source
            selected_gen = elite_gen
            selected_origin = elite_origin

        child_pkt = pack_gear_packet_v1(
            selected_res["code"],
            order_flag=selected_res["order_flag"],
            gain_bit=selected_res["gain_bit"],
            origin_mutation=selected_origin,
            generation=selected_gen,
        )
        return {
            "eval_mutation": target_mut,
            "parent": {
                "packet": pa["packet"],
                "x": round(parent_res["x"], 4),
                "upright_rate": round(parent_res["upright_rate"], 4),
                "score": round(parent_res["score"], 4),
            },
            "guest": {
                "packet": pb["packet"],
                "x": round(guest_res["x"], 4),
                "upright_rate": round(guest_res["upright_rate"], 4),
                "score": round(guest_res["score"], 4),
            },
            "child": {
                "packet": child_pkt["packet"],
                "label": selected_res["label"],
                "generation": selected_gen,
                "origin_name": child_pkt["origin_name"],
                "x": round(selected_res["x"], 4),
                "upright_rate": round(selected_res["upright_rate"], 4),
                "score": round(selected_res["score"], 4),
            },
            "adopted_child": adopted_child,
            "selected_source": selected_source,
            "best_child_candidate": {
                "label": best_child["label"],
                "order_flag": int(best_child["order_flag"]),
                "gain_bit": int(best_child["gain_bit"]),
                "x": round(best_child["x"], 4),
                "upright_rate": round(best_child["upright_rate"], 4),
                "score": round(best_child["score"], 4),
            },
            "improved_over_parent": bool(selected_res["score"] > parent_res["score"]),
        }

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "embodied_m8_v1",
            "config": self.cfg.to_dict(),
            "gear_bank": self.gear_bank.state_dict(),
            "ctx_encoder": self.ctx_encoder.state_dict(),
            "gear_diffusion": self.gear_diffusion.state_dict(),
            "mse_smith": self.mse_smith.state_dict(),
            "reaff_decoder": self.wm.reaff_decoder.state_dict() if self.wm.reaff_decoder is not None else None,
            "presets": self.preset_travelers,
            "metadata": metadata or {},
        }
        torch.save(payload, p)
        return p

    def load_m8_state_dict(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.gear_bank.load_state_dict(ckpt["gear_bank"])
        self.ctx_encoder.load_state_dict(ckpt["ctx_encoder"])
        self.gear_diffusion.load_state_dict(ckpt["gear_diffusion"])
        self.mse_smith.load_state_dict(ckpt["mse_smith"])
        if ckpt.get("reaff_decoder") is not None:
            dec = ReafferenceDecoder(latent_dim=self.wm.config.latent_dim)
            dec.load_state_dict(ckpt["reaff_decoder"])
            dec.eval()
            self.wm.attach_reaff_decoder(dec)
            self.exaff_adapter = PhysicsExafference(dec)
        self.preset_travelers = list(ckpt.get("presets", []))
        return ckpt.get("metadata", {})

    def export_browser_bundle_dict(self, sig_digits: int = 7) -> dict[str, Any]:
        """Export unified M8 browser JSON (M6 + M7 minus mse_baseline + M8 + presets)."""
        self.ensure_reafference_decoder()
        wm_dict = export_wm_browser_dict(self.wm, sig_digits=sig_digits, include_reaff=True)
        return {
            "schema_version": "m8_living_terrarium_v2",
            "spec": self.spec,
            "world_model": wm_dict,
            "policy": {
                "ctm": export_ctm_weights_dict(self.policy.ctm, sig_digits=sig_digits),
                "flow_head": export_flow_weights_dict(self.policy.flow_head, sig_digits=sig_digits),
            },
            "m8": {
                "gear_bank": self.gear_bank.export_weights_dict(sig_digits=sig_digits),
                "ctx_encoder": self.ctx_encoder.export_weights_dict(sig_digits=sig_digits),
                "gear_diffusion": self.gear_diffusion.export_weights_dict(sig_digits=sig_digits),
                "awake_warp_modes": AWAKE_WARP_MODES.tolist(),
                "presets": self.preset_travelers,
            },
        }
