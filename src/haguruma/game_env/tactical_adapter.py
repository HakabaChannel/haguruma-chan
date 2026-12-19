"""Layer 3: Duel Arena Tactical Adapter & 1ms Adaptive Boss Brain (`tactical_adapter.py`).

Thin game-specific translation layer over Layer 1 (`GearBrainCore`) and Layer 2 (`CausalDelayGuard`):
- ZERO hardcoded counter profile tables (blank-slate online 26-bit gear discovery).
- ZERO decorative sliced M8 core bridge (removed in P1-A).
- Preserves M8 base seams (`TacticalExafference`, `TacticalSMCObserver`), 40-bit Boss Soul
  packet codec (`H2A-XXXX-XXXX`, CRC-4), and full `AdaptiveBossBrain` public API.
"""

from __future__ import annotations

from collections import deque
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from haguruma.agent.embodied_adapt import (
    BaseExafferenceAdapter,
    BaseSMCObserver,
    pack_gear_packet_v1,
    unpack_gear_packet_v1,
)
from haguruma.game_env.contracts import (
    BOSS_ORIGIN_ID_TO_NAME,
    BOSS_ORIGIN_NAME_TO_ID,
    BossActionId,
    BossDecision,
    BossStateId,
    DelayedBossObservation,
    DelayedPlayerObservation,
    DuelEventKind,
    PlayerActionId,
    PlayerDecision,
    PlayerInput,
    PlayerStateId,
    TacticalSMCVector,
    load_duel_spec,
)
from haguruma.sdk.gear_brain_core import (
    GearBrainConfig,
    GearBrainCore,
    GearBrainOutput,
    should_switch_gear_code,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M8_CKPT = REPO_ROOT / "out" / "checkpoints" / "embodied_m8_seed42.pt"

_CKPT_SHA_CACHE: dict[str, str] = {}


def _read_only_ckpt_sha256(ckpt_path: Path) -> str:
    key = str(ckpt_path)
    if key in _CKPT_SHA_CACHE:
        return _CKPT_SHA_CACHE[key]
    if ckpt_path.exists():
        digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    else:
        digest = hashlib.sha256(b"haguruma_sdk_gear_brain_core_v1").hexdigest()
    _CKPT_SHA_CACHE[key] = digest
    return digest


def export_boss_soul_packet(
    code: Sequence[int] | np.ndarray,
    *,
    order_flag: int = 0,
    gain_bit: int = 1,
    origin_tag: str | int = "boss_adaptive_duelist",
    generation: int = 1,
) -> dict[str, Any]:
    """Pack 5-byte (40-bit) Boss Soul packet (`H2A-XXXX-XXXX`, CRC-4) compatible with M8."""
    if isinstance(origin_tag, str):
        origin_id = BOSS_ORIGIN_NAME_TO_ID.get(origin_tag, 37)
    else:
        origin_id = int(origin_tag)
    pkt = pack_gear_packet_v1(
        code=code,
        order_flag=order_flag,
        gain_bit=gain_bit,
        origin_mutation=origin_id,
        generation=generation,
    )
    pkt["boss_origin_name"] = BOSS_ORIGIN_ID_TO_NAME.get(origin_id, pkt["origin_name"])
    return pkt


def import_boss_soul_packet(packet_str: str) -> dict[str, Any]:
    """Decode & strictly CRC-4 verify 5-byte Boss Soul packet."""
    decoded = unpack_gear_packet_v1(packet_str)
    oid = int(decoded["origin_id"])
    decoded["boss_origin_name"] = BOSS_ORIGIN_ID_TO_NAME.get(oid, decoded["origin_name"])
    return decoded


def should_switch_gear_profile(
    *,
    active_profile: str,
    target_profile: str,
    cur_score: float,
    target_score: float,
    hyst_margin: float,
    ema_surprise_z: float,
    switch_cd: int,
    soul_lock_frames: int = 0,
    surprise_threshold: float = 1.2,
) -> bool:
    """Backward-compatible wrapper delegating to Layer 1 `should_switch_gear_code`."""
    _ = soul_lock_frames
    active_id = 0 if active_profile == "standard" else hash(active_profile) & 0xFFFF
    cand_id = 0 if target_profile == "standard" else hash(target_profile) & 0xFFFF
    return should_switch_gear_code(
        active_m_star=active_id,
        candidate_m_star=cand_id,
        cur_score=cur_score,
        candidate_score=target_score,
        hyst_margin=hyst_margin,
        ema_surprise_z=ema_surprise_z,
        switch_cd=switch_cd,
        candidate_nonzero=(target_profile != "standard"),
        surprise_threshold=surprise_threshold,
    )


class TacticalExafference(BaseExafferenceAdapter):
    """Strictly causal world-coordinate prediction-residual (Exafference) observer."""

    def __init__(
        self,
        *,
        delay_frames: int = 10,
        normal_rms_mean: float = 0.085,
        normal_rms_std: float = 0.095,
    ) -> None:
        self.delay_frames = max(1, int(delay_frames))
        self.normal_rms_mean = float(normal_rms_mean)
        self.normal_rms_std = max(0.03, float(normal_rms_std))
        self._pred_queue: deque[np.ndarray] = deque(maxlen=self.delay_frames + 1)
        self._ema_surprise: float = 0.0

    def reset(self) -> None:
        self._pred_queue.clear()
        self._ema_surprise = 0.0

    def step(
        self,
        z_pred: np.ndarray,
        obs_now: np.ndarray,
        *,
        probe_active: bool = False,
        obs: DelayedBossObservation | None = None,
    ) -> dict[str, Any]:
        obs_arr = np.asarray(obs_now, dtype=np.float32).reshape(-1)
        pred_arr = np.asarray(z_pred, dtype=np.float32).reshape(-1)[:4].copy()

        if obs is not None:
            p_state_i = int(obs.delayed_player_state)
            actual_4 = np.array(
                [
                    float(obs.delayed_player_x) / 12.0,
                    float(obs.delayed_player_vx) * 4.0,
                    1.0 if p_state_i in (2, 3, 4) else 0.0,
                    float(obs.delayed_last_event) / 8.0,
                ],
                dtype=np.float32,
            )
        elif obs_arr.size == 4:
            actual_4 = obs_arr.copy()
        else:
            p_state_i = int(round(float(obs_arr[8]) * 11.0))
            actual_4 = np.array(
                [
                    float(obs_arr[0]),
                    float(obs_arr[2]),
                    1.0 if p_state_i in (2, 3, 4) else 0.0,
                    float(obs_arr[15]),
                ],
                dtype=np.float32,
            )

        if len(self._pred_queue) >= self.delay_frames:
            past_pred = self._pred_queue[0]
        else:
            past_pred = actual_4

        self._pred_queue.append(pred_arr)

        err = actual_4 - past_pred
        rms = float(math.sqrt(float(np.dot(err, err)) * 0.25 + 1e-8))
        if probe_active:
            rms *= 1.35
        raw_z = (rms - self.normal_rms_mean) / self.normal_rms_std
        self._ema_surprise = 0.72 * self._ema_surprise + 0.28 * max(0.0, raw_z)
        return {
            "e_exaff": err,
            "exaff_rms": rms,
            "exaff_z": float(raw_z),
            "ema_surprise_z": float(self._ema_surprise),
        }


class TacticalSMCObserver(BaseSMCObserver):
    """5-channel forgetting-RLS tactical admittance telemetry observer (M8 5ch seam)."""

    def __init__(self, *, lam: float = 0.90) -> None:
        self.lam = float(lam)
        self._r_dodge_dir = 0.0
        self._r_parry_greed = 0.0
        self._r_kite_pressure = 0.0
        self._r_punish_speed = 0.0
        self._r_guard_freq = 0.0
        self._evidence_mass = 0.0
        self._prev_p_state: int = int(PlayerStateId.IDLE)
        self._prev_event: int = int(DuelEventKind.NONE)

    def reset(self, obs0: np.ndarray) -> None:
        _ = obs0
        self._r_dodge_dir = 0.0
        self._r_parry_greed = 0.0
        self._r_kite_pressure = 0.0
        self._r_punish_speed = 0.0
        self._r_guard_freq = 0.0
        self._evidence_mass = 0.0
        self._prev_p_state = int(PlayerStateId.IDLE)
        self._prev_event = int(DuelEventKind.NONE)

    def observe(
        self,
        action_prev: np.ndarray,
        obs_now: np.ndarray,
        *,
        probe_active: bool = False,
        obs: DelayedBossObservation | None = None,
    ) -> dict[str, Any]:
        _ = action_prev
        if obs is not None:
            dist = abs(float(obs.delayed_player_x) - float(obs.delayed_boss_x))
            pvx = float(obs.delayed_player_vx)
            boss_facing = 1.0 if int(obs.delayed_boss_facing) >= 0 else -1.0
            p_state = int(obs.delayed_player_state)
            b_state = int(obs.delayed_boss_state)
            proj_cnt = int(obs.delayed_projectile_count)
            if obs.delayed_events:
                events_to_process = tuple(int(e) for e in obs.delayed_events)
            elif obs.delayed_last_event != DuelEventKind.NONE:
                events_to_process = (int(obs.delayed_last_event),)
            else:
                events_to_process = ()
            ev = int(obs.delayed_last_event)
        else:
            o = np.asarray(obs_now, dtype=np.float32).reshape(-1)
            dx = float(o[0]) * 12.0
            dist = abs(dx)
            pvx = float(o[2]) * 0.25
            boss_facing = 1.0 if float(o[4]) >= 0.0 else -1.0
            p_state = int(round(float(o[8]) * 11.0))
            b_state = int(round(float(o[10]) * 15.0))
            proj_cnt = int(round(float(o[13]) * 2.0))
            ev = int(round(float(o[15]) * 8.0))
            events_to_process = (ev,) if ev != int(DuelEventKind.NONE) else ()

        decay = 0.995
        self._r_dodge_dir *= decay
        self._r_parry_greed *= decay
        self._r_kite_pressure *= decay
        self._r_punish_speed *= decay
        self._r_guard_freq *= decay

        alpha = 1.0 - self.lam
        boost = 1.6 if probe_active else 1.0

        if p_state == int(PlayerStateId.DODGE) and self._prev_p_state != int(PlayerStateId.DODGE):
            rel_dir = 1.0 if (pvx * boss_facing) < 0.0 else -1.0
            self._r_dodge_dir = max(
                -1.0, min(1.0, (1.0 - alpha * 2.5) * self._r_dodge_dir + (alpha * 2.5) * rel_dir)
            )
            self._r_guard_freq = min(1.0, self._r_guard_freq + alpha * 1.8)
            self._evidence_mass = min(20.0, self._evidence_mass + 1.5 * boost)

        if p_state in (int(PlayerStateId.PARRY_STARTUP), int(PlayerStateId.PARRY_ACTIVE)) and self._prev_p_state not in (
            int(PlayerStateId.PARRY_STARTUP),
            int(PlayerStateId.PARRY_ACTIVE),
        ):
            self._r_parry_greed = min(1.0, self._r_parry_greed + alpha * 3.0 * boost)
            self._r_guard_freq = min(1.0, self._r_guard_freq + alpha * 2.0)
            self._evidence_mass = min(20.0, self._evidence_mass + 1.8 * boost)

        for ev_item in events_to_process:
            if ev_item in (int(DuelEventKind.PLAYER_PARRIED_BOSS), int(DuelEventKind.BOSS_FEINT_BAITED_PARRY)):
                self._r_parry_greed = min(1.0, self._r_parry_greed + 0.34 * boost)
                self._evidence_mass = min(20.0, self._evidence_mass + 2.5 * boost)
            elif ev_item == int(DuelEventKind.PLAYER_DODGED_BOSS):
                rel_ev = 1.0 if (pvx * boss_facing) < 0.0 else -1.0
                self._r_dodge_dir = max(-1.0, min(1.0, self._r_dodge_dir + 0.32 * rel_ev))
                self._evidence_mass = min(20.0, self._evidence_mass + 2.2)
            elif ev_item == int(DuelEventKind.PLAYER_SHOT_HIT_BOSS):
                self._r_kite_pressure = min(1.0, self._r_kite_pressure + (0.24 if dist > 3.0 else 0.18))
                self._evidence_mass = min(20.0, self._evidence_mass + 1.8)
            elif ev_item == int(DuelEventKind.PLAYER_SHOT_CRIT_STAGGER):
                self._r_parry_greed = min(1.0, self._r_parry_greed + 0.12)
                self._evidence_mass = min(20.0, self._evidence_mass + 1.2)
            elif ev_item == int(DuelEventKind.PLAYER_MELEE_HIT_BOSS):
                self._r_punish_speed = min(1.0, self._r_punish_speed + 0.14)
                self._evidence_mass = min(20.0, self._evidence_mass + 1.2)

        not_advancing = (pvx * boss_facing) >= -1e-6 and (obs is None or obs.observed_player_frame > 0)
        if b_state != int(BossStateId.STAGGER) and ((dist > 3.50 and not_advancing) or proj_cnt > 0 or p_state == int(PlayerStateId.SHOT_CAST)):
            kite_inc = 0.010 if (dist > 3.50 and not_advancing) else 0.0
            if proj_cnt > 0 or p_state == int(PlayerStateId.SHOT_CAST):
                kite_inc += 0.026 if dist > 3.0 else 0.008
            self._r_kite_pressure = min(1.0, self._r_kite_pressure + kite_inc)
            self._evidence_mass = min(20.0, self._evidence_mass + 0.06)

        if b_state in (
            int(BossStateId.SLASH_RECOVER),
            int(BossStateId.DELAY_RECOVER),
            int(BossStateId.THRUST_RECOVER),
        ) and p_state in (int(PlayerStateId.MELEE_WINDUP), int(PlayerStateId.SHOT_CAST)) and self._prev_p_state != p_state:
            self._r_punish_speed = min(1.0, self._r_punish_speed + 0.08)
            self._evidence_mass = min(20.0, self._evidence_mass + 0.35)

        self._prev_p_state = p_state
        self._prev_event = ev

        vec = TacticalSMCVector(
            r_dodge_dir=float(self._r_dodge_dir),
            r_parry_greed=float(self._r_parry_greed),
            r_kite_pressure=float(self._r_kite_pressure),
            r_punish_speed=float(self._r_punish_speed),
            r_guard_freq=float(self._r_guard_freq),
        )
        peak = max(
            abs(self._r_dodge_dir),
            self._r_parry_greed,
            self._r_kite_pressure,
            self._r_punish_speed,
        )
        uncertainty = float(
            max(0.05, min(1.0, math.exp(-0.22 * self._evidence_mass) * 0.75 + (1.0 - peak) * 0.35))
        )
        return {
            "smc_vec": vec,
            "smc_array": vec.as_array(),
            "uncertainty": uncertainty,
            "evidence_mass": float(self._evidence_mass),
        }


class DuelArenaAdapter:
    """Layer 3 thin translation between DuelArena observations/events and Layer 1 GearBrainCore."""

    COMMIT_MASK: tuple[bool, ...] = (False, False, False, True, True, True, True, True)

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self._max_stamina = float(spec["boss"]["max_stamina"])
        self._max_feints = int(spec["boss"]["max_consecutive_feints"])
        cm_cfg = spec.get("boss", {}).get("continuous_modulation", {})
        self._windup_min = int(cm_cfg.get("windup_delta_min", -4))
        self._windup_max = int(cm_cfg.get("windup_delta_max", 14))
        self._lunge_min = float(cm_cfg.get("lunge_scale_min", 0.75))
        self._lunge_max = float(cm_cfg.get("lunge_scale_max", 1.35))

    def compute_condition_basis(
        self,
        obs: DelayedBossObservation,
        dist: float,
        *,
        last_commit_action: int,
        frames_since_commit: int,
    ) -> tuple[float, ...]:
        """8-dim tactical condition basis `phi` mapped 1:1 to 64 gear slots (`cond * 8 + act`)."""
        p_st = obs.delayed_player_state
        post_feint = (
            1.0
            if (last_commit_action == int(BossActionId.FEINT) and frames_since_commit <= 28)
            or obs.boss_consecutive_feints > 0
            else 0.0
        )
        return (
            1.0,  # 0: bias
            1.0 if dist <= 2.75 else 0.0,  # 1: close
            1.0 if (2.55 < dist <= 3.45) else 0.0,  # 2: mid-long
            1.0 if dist > 3.15 else 0.0,  # 3: far
            1.0
            if p_st
            in (
                PlayerStateId.PARRY_STARTUP,
                PlayerStateId.PARRY_ACTIVE,
                PlayerStateId.PARRY_RECOVER,
            )
            else 0.0,  # 4: player parry
            1.0 if p_st == PlayerStateId.DODGE else 0.0,  # 5: player dodge
            1.0
            if (
                p_st in (PlayerStateId.SHOT_CAST, PlayerStateId.SHOT_RECOVER)
                or obs.delayed_projectile_count > 0
            )
            else 0.0,  # 6: ranged threat
            post_feint,  # 7: post-feint window
        )

    def extract_obs_and_prediction(
        self, obs: DelayedBossObservation
    ) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], float]:
        pred_vx = float(obs.delayed_player_vx) * 0.85
        pred_x = max(0.0, min(12.0, float(obs.delayed_player_x) + pred_vx * float(obs.delay_frames)))
        z_pred = (pred_x / 12.0, pred_vx * 4.0, 0.0, 0.0)
        p_state_i = int(obs.delayed_player_state)
        obs_vec = (
            float(obs.delayed_player_x) / 12.0,
            float(obs.delayed_player_vx) * 4.0,
            1.0 if p_state_i in (2, 3, 4) else 0.0,
            float(obs.delayed_last_event) / 8.0,
        )
        return obs_vec, z_pred, pred_x

    def extract_reward(self, obs: DelayedBossObservation) -> float:
        """Pure scalar reward signal for Layer 1 (zero event-specific feedback dicts)."""
        events = (
            obs.delayed_events
            if obs.delayed_events
            else ((obs.delayed_last_event,) if obs.delayed_last_event != DuelEventKind.NONE else ())
        )
        reward = 0.0
        for ev in events:
            if ev == DuelEventKind.BOSS_HIT_PLAYER:
                reward += 1.35
            elif ev == DuelEventKind.BOSS_FEINT_BAITED_PARRY:
                reward += 0.68
            elif ev == DuelEventKind.PLAYER_PARRIED_BOSS:
                reward -= 1.65
            elif ev == DuelEventKind.PLAYER_SHOT_CRIT_STAGGER:
                reward -= 0.85
            elif ev == DuelEventKind.PLAYER_DODGED_BOSS:
                reward -= 0.75
            elif ev == DuelEventKind.BOSS_WHIFF:
                reward -= 0.45
            elif ev == DuelEventKind.PLAYER_SHOT_HIT_BOSS:
                reward -= 0.60
            elif ev == DuelEventKind.PLAYER_MELEE_HIT_BOSS:
                reward -= 0.65
        return reward

    def build_action_priors(
        self, obs: DelayedBossObservation, dist: float
    ) -> tuple[list[float], list[bool], list[bool]]:
        stamina = float(obs.boss_stamina_ratio) * self._max_stamina
        can_feint = int(obs.boss_consecutive_feints) < self._max_feints

        logits = [-1e6] * 8
        valid = [False] * 8
        probe = [False] * 8

        logits[int(BossActionId.IDLE)] = 0.0
        valid[int(BossActionId.IDLE)] = True
        logits[int(BossActionId.APPROACH)] = 2.05 if dist > 2.50 else 0.15
        valid[int(BossActionId.APPROACH)] = True
        logits[int(BossActionId.RETREAT)] = -0.65
        valid[int(BossActionId.RETREAT)] = True

        if stamina >= 14.0 and dist <= 2.65:
            logits[int(BossActionId.SLASH)] = 2.05 if dist <= 2.55 else 0.60
            valid[int(BossActionId.SLASH)] = True
        if stamina >= 20.0 and dist <= 2.85:
            logits[int(BossActionId.DELAY_SLASH)] = 1.65 if dist <= 2.75 else 0.40
            valid[int(BossActionId.DELAY_SLASH)] = True
        if stamina >= 20.0 and dist <= 3.50:
            logits[int(BossActionId.THRUST)] = 1.35 if dist <= 3.45 else 0.30
            valid[int(BossActionId.THRUST)] = True
        if can_feint and stamina >= 24.0 and dist <= 2.75:
            logits[int(BossActionId.FEINT)] = 1.05
            valid[int(BossActionId.FEINT)] = True
            if 1.6 <= dist <= 2.75 and stamina >= 24.0:
                probe[int(BossActionId.FEINT)] = True
        if stamina >= 22.0 and dist > 3.05:
            logits[int(BossActionId.STEP_CHASE)] = (
                2.15 if (dist > 3.40 and stamina >= 35.0) else (1.75 if dist > 3.20 else 1.25)
            )
            valid[int(BossActionId.STEP_CHASE)] = True

        return logits, valid, probe

    def map_params(self, param_vec: Sequence[float]) -> tuple[int, float]:
        """Pure piecewise-linear range mapping from Layer 1 param_vec in [-1, 1]^2 to arena action parameters."""
        p0 = max(-1.0, min(1.0, float(param_vec[0]))) if len(param_vec) > 0 else 0.0
        p1 = max(-1.0, min(1.0, float(param_vec[1]))) if len(param_vec) > 1 else 0.0
        raw_w = p0 * float(abs(self._windup_min)) if p0 < 0.0 else p0 * float(self._windup_max)
        w_delta = max(self._windup_min, min(self._windup_max, int(round(raw_w))))
        l_scale = max(self._lunge_min, min(self._lunge_max, 1.0 + p1 * 0.35))
        return w_delta, l_scale

    def to_decision(
        self,
        core_out: GearBrainOutput,
        *,
        action_override: BossActionId | None = None,
        pred_x: float,
        infer_ms: float,
    ) -> BossDecision:
        w_delta, l_scale = self.map_params(core_out.param_vec)
        act = action_override if action_override is not None else BossActionId(core_out.action_idx)
        return BossDecision(
            action=act,
            probe_active=bool(core_out.probe_active),
            m_star_26bit=int(core_out.m_star_26bit),
            gear_code=tuple(int(v) for v in core_out.gear_code),
            order_flag=int(core_out.order_flag),
            gain_bit=int(core_out.gain_bit),
            predicted_player_x=float(pred_x),
            surprise_z=float(core_out.surprise_z),
            uncertainty=float(core_out.uncertainty),
            ctm_ticks=int(core_out.think_ticks),
            infer_ms=float(infer_ms),
            windup_delta_frames=w_delta if action_override is None else 0,
            lunge_scale=l_scale if action_override is None else 1.0,
            generation=int(core_out.generation),
        )


class AdaptiveBossBrain:
    """1ms Adaptive Boss Brain delegating to Layer 1 `GearBrainCore` via Layer 3 `DuelArenaAdapter`."""

    def __init__(
        self,
        spec: dict[str, Any] | None = None,
        *,
        adaptive: bool = True,
        seed: int = 42,
        ckpt_path: Path | None = None,
    ) -> None:
        self.spec = spec if spec is not None else load_duel_spec()
        self.adaptive = bool(adaptive)
        self.seed = int(seed)
        self._ckpt_path = ckpt_path if ckpt_path is not None else DEFAULT_M8_CKPT
        self._core_sha = _read_only_ckpt_sha256(self._ckpt_path)

        obs_cfg = self.spec["observation"]
        self.core = GearBrainCore(
            GearBrainConfig(
                delay_frames=int(obs_cfg["delay_frames"]),
                surprise_z_threshold=float(obs_cfg["exafference_surprise_z_threshold"]),
                gear_switch_cooldown=int(obs_cfg["gear_switch_cooldown_frames"]),
                gear_switch_hysteresis=float(obs_cfg["gear_switch_hysteresis_margin"]),
                probe_uncertainty_threshold=float(obs_cfg["feint_probe_uncertainty_threshold"]),
                probe_cooldown=int(obs_cfg["feint_probe_cooldown_frames"]),
            )
        )
        self.adapter = DuelArenaAdapter(self.spec)

        self._decision_count: int = 0
        self._last_action: BossActionId = BossActionId.IDLE
        self._last_probe: bool = False

    def core_weights_sha256(self) -> str:
        return self._core_sha

    def load_boss_soul(self, packet_str: str) -> dict[str, Any]:
        """P1A-4: Permanently install 40-bit Boss Soul as W_prior anchor (no 90F expiry)."""
        info = import_boss_soul_packet(packet_str)
        self.core.load_soul_anchor(
            code=info["code"].tolist(),
            order_flag=int(info["order_flag"]),
            gain_bit=int(info["gain_bit"]),
            generation=int(info["generation"]),
        )
        return info

    def export_current_boss_soul(self, generation: int | None = None) -> dict[str, Any]:
        gen = self.core.current_generation() if generation is None else int(generation)
        return export_boss_soul_packet(
            code=self.core.gear_code,
            order_flag=self.core.order_flag,
            gain_bit=self.core.gain_bit,
            origin_tag="boss_adaptive_duelist",
            generation=gen,
        )

    def sleep_reset(self) -> None:
        """INV-2 & P1A-4: Strictly zero W_fast, preserving loaded soul anchor (or blank slate)."""
        self.core.sleep_reset()
        self._decision_count = 0
        self._last_action = BossActionId.IDLE
        self._last_probe = False

    def reset(self, obs0: DelayedBossObservation) -> None:
        _ = obs0
        self.core.reset()
        self._decision_count = 0
        self._last_action = BossActionId.IDLE
        self._last_probe = False

    def _baseline_action(self, obs: DelayedBossObservation, dist: float) -> BossActionId:
        """Fair non-adaptive sword boss baseline: full 5-move set on fixed deterministic mix."""
        stamina = float(obs.boss_stamina_ratio) * float(self.spec["boss"]["max_stamina"])
        can_feint = int(obs.boss_consecutive_feints) < int(self.spec["boss"]["max_consecutive_feints"])
        if obs.boss_state not in (BossStateId.IDLE, BossStateId.APPROACH):
            return BossActionId.IDLE
        if dist > 3.25:
            if stamina >= 24.0 and (self._decision_count % 3 == 0):
                action = BossActionId.STEP_CHASE
            else:
                action = BossActionId.APPROACH
        elif dist > 2.55:
            if stamina >= 20.0 and (self._decision_count % 4 == 0):
                action = BossActionId.THRUST
            else:
                action = BossActionId.APPROACH
        else:
            slot = self._decision_count % 5
            if slot in (0, 1) and stamina >= 16.0:
                action = BossActionId.SLASH
            elif slot == 2 and stamina >= 18.0:
                action = BossActionId.THRUST
            elif slot == 3 and stamina >= 20.0:
                action = BossActionId.DELAY_SLASH
            elif slot == 4 and can_feint and stamina >= 22.0:
                action = BossActionId.FEINT
            elif stamina >= 16.0:
                action = BossActionId.SLASH
            else:
                action = BossActionId.IDLE
        if action in (
            BossActionId.SLASH,
            BossActionId.DELAY_SLASH,
            BossActionId.THRUST,
            BossActionId.FEINT,
            BossActionId.STEP_CHASE,
        ):
            self._decision_count += 1
        return action

    def decide(self, obs: DelayedBossObservation) -> BossDecision:
        t0 = time.perf_counter()
        dist = abs(float(obs.delayed_player_x) - float(obs.boss_x))
        can_decide = obs.boss_state in (BossStateId.IDLE, BossStateId.APPROACH)

        obs_vec, z_pred, pred_x = self.adapter.extract_obs_and_prediction(obs)
        reward = self.adapter.extract_reward(obs)
        phi = self.adapter.compute_condition_basis(
            obs,
            dist,
            last_commit_action=self.core.state.last_commit_action,
            frames_since_commit=self.core.state.frames_since_commit,
        )
        base_logits, valid_mask, probe_mask = self.adapter.build_action_priors(obs, dist)

        core_out = self.core.step(
            obs_vec=obs_vec,
            z_pred=z_pred,
            phi=phi,
            base_logits=base_logits,
            valid_action_mask=valid_mask,
            reward_signal=reward,
            probe_mask=probe_mask,
            commit_actions_mask=self.adapter.COMMIT_MASK,
            can_decide=can_decide and self.adaptive,
            adaptive=self.adaptive,
        )

        action_override: BossActionId | None = None
        if not self.adaptive:
            action_override = self._baseline_action(obs, dist)
        elif not can_decide:
            action_override = BossActionId.IDLE

        infer_ms = (time.perf_counter() - t0) * 1000.0
        dec = self.adapter.to_decision(
            core_out,
            action_override=action_override,
            pred_x=pred_x,
            infer_ms=infer_ms,
        )
        self._last_action = dec.action
        self._last_probe = dec.probe_active
        return dec


class HagurumaPlayerAdapter:
    """Thin Layer 3 adapter mapping Haguruma-chan delayed obs/events to Layer 1 GearBrainCore."""

    COMMIT_MASK: tuple[bool, ...] = (False, False, False, True, True, True, True, True)

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        ps = spec["player"]
        self._max_stamina = float(ps["max_stamina"])
        self._dodge_cost = float(ps["dodge"]["stamina_cost"])
        self._parry_cost = float(ps["parry"]["stamina_cost"])
        self._melee_cost = float(ps["melee_spin"]["stamina_cost"])
        self._shot_cost = float(ps["ranged_shot"]["stamina_cost"])
        self._max_projs = int(ps["ranged_shot"]["max_active_projectiles"])

    def map_params(self, param_vec: Sequence[float]) -> tuple[float, float]:
        """Pure linear mapping from Layer 1 param_vec in [-1, 1]^2 to (spacing_offset, aggression_bias)."""
        p0 = max(-1.0, min(1.0, float(param_vec[0]))) if len(param_vec) > 0 else 0.0
        p1 = max(-1.0, min(1.0, float(param_vec[1]))) if len(param_vec) > 1 else 0.0
        return p0 * 0.65, p1 * 0.45

    def compute_condition_basis(
        self,
        obs: DelayedPlayerObservation,
        dist: float,
        spacing_offset: float,
    ) -> tuple[float, ...]:
        """8-dim condition basis `phi` from strictly delayed boss state and self stamina."""
        b_st = obs.delayed_boss_state
        near_th = 2.15 + spacing_offset
        far_th = 3.65 + spacing_offset
        boss_atk = 1.0 if b_st in (
            BossStateId.SLASH_WINDUP,
            BossStateId.DELAY_WINDUP,
            BossStateId.THRUST_WINDUP,
            BossStateId.SLASH_ACTIVE,
            BossStateId.DELAY_ACTIVE,
            BossStateId.THRUST_ACTIVE,
        ) else 0.0
        boss_vuln = 1.0 if b_st in (
            BossStateId.STAGGER,
            BossStateId.SLASH_RECOVER,
            BossStateId.DELAY_RECOVER,
            BossStateId.THRUST_RECOVER,
            BossStateId.HITSTUN,
        ) else 0.0
        boss_feint = 1.0 if b_st in (
            BossStateId.FEINT_WINDUP,
            BossStateId.FEINT_CANCEL,
            BossStateId.STEP_CHASE,
        ) else 0.0
        return (
            1.0,
            1.0 if dist <= near_th else 0.0,
            1.0 if (near_th < dist <= far_th) else 0.0,
            1.0 if dist > far_th else 0.0,
            boss_atk,
            boss_vuln,
            boss_feint,
            1.0 if obs.player_stamina_ratio < 0.35 else 0.0,
        )

    def extract_obs_and_prediction(
        self, obs: DelayedPlayerObservation
    ) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], float]:
        pred_vx = float(obs.delayed_boss_vx) * 0.85
        pred_x = max(0.0, min(12.0, float(obs.delayed_boss_x) + pred_vx * float(obs.delay_frames)))
        z_pred = (pred_x / 12.0, pred_vx * 4.0, 0.0, 0.0)
        b_st = int(obs.delayed_boss_state)
        boss_threat = 1.0 if b_st in (2, 3, 5, 6, 8, 9, 11) else 0.0
        obs_vec = (
            float(obs.delayed_boss_x) / 12.0,
            float(obs.delayed_boss_vx) * 4.0,
            boss_threat,
            float(obs.delayed_last_event) / 8.0,
        )
        return obs_vec, z_pred, pred_x

    def extract_reward(self, obs: DelayedPlayerObservation) -> float:
        """Pure scalar reward signal for Layer 1 (zero hand-crafted boss-move counters)."""
        events = (
            obs.delayed_events
            if obs.delayed_events
            else ((obs.delayed_last_event,) if obs.delayed_last_event != DuelEventKind.NONE else ())
        )
        reward = 0.0
        for ev in events:
            if ev == DuelEventKind.PLAYER_PARRIED_BOSS:
                reward += 1.65
            elif ev == DuelEventKind.PLAYER_SHOT_CRIT_STAGGER:
                reward += 1.35
            elif ev == DuelEventKind.PLAYER_MELEE_HIT_BOSS:
                reward += 0.85
            elif ev == DuelEventKind.PLAYER_SHOT_HIT_BOSS:
                reward += 0.75
            elif ev == DuelEventKind.PLAYER_DODGED_BOSS:
                reward += 0.65
            elif ev == DuelEventKind.BOSS_WHIFF:
                reward += 0.30
            elif ev == DuelEventKind.BOSS_HIT_PLAYER:
                reward -= 1.50
            elif ev == DuelEventKind.BOSS_FEINT_BAITED_PARRY:
                reward -= 0.95
        return reward

    def build_action_priors(
        self,
        obs: DelayedPlayerObservation,
        dist: float,
        spacing_offset: float,
        aggression_bias: float,
    ) -> tuple[list[float], list[bool], list[bool]]:
        stamina = float(obs.player_stamina_ratio) * self._max_stamina
        can_dodge = (obs.player_cooldown == 0) and (stamina >= self._dodge_cost)
        can_parry = stamina >= self._parry_cost
        can_melee = stamina >= self._melee_cost
        can_shot = (stamina >= self._shot_cost) and (obs.active_projectile_count < self._max_projs)
        eff_dist = dist - spacing_offset

        logits = [-1e6] * 8
        valid = [False] * 8
        probe = [False] * 8

        logits[int(PlayerActionId.IDLE)] = 0.0
        valid[int(PlayerActionId.IDLE)] = True
        logits[int(PlayerActionId.APPROACH)] = (1.55 if eff_dist > 2.35 else 0.10) + 0.35 * aggression_bias
        valid[int(PlayerActionId.APPROACH)] = True
        logits[int(PlayerActionId.RETREAT)] = (0.35 if eff_dist < 1.85 else -0.45) - 0.35 * aggression_bias
        valid[int(PlayerActionId.RETREAT)] = True

        if can_dodge and eff_dist <= 3.60:
            logits[int(PlayerActionId.DODGE_BACK)] = 0.85 - 0.30 * aggression_bias
            valid[int(PlayerActionId.DODGE_BACK)] = True
            logits[int(PlayerActionId.DODGE_CROSSUP)] = 0.70 + 0.30 * aggression_bias
            valid[int(PlayerActionId.DODGE_CROSSUP)] = True
            if 1.40 <= eff_dist <= 3.10:
                probe[int(PlayerActionId.DODGE_CROSSUP)] = True
        if can_parry and eff_dist <= 3.45:
            logits[int(PlayerActionId.PARRY)] = 0.90 + 0.15 * aggression_bias
            valid[int(PlayerActionId.PARRY)] = True
        if can_melee and dist <= 2.05:
            logits[int(PlayerActionId.MELEE_SPIN)] = (1.45 if dist <= 1.65 else 0.55) + 0.45 * aggression_bias
            valid[int(PlayerActionId.MELEE_SPIN)] = True
        if can_shot and dist >= 1.55:
            logits[int(PlayerActionId.RANGED_SHOT)] = (1.30 if eff_dist >= 2.20 else 0.45) + 0.35 * aggression_bias
            valid[int(PlayerActionId.RANGED_SHOT)] = True
            if eff_dist >= 2.50:
                probe[int(PlayerActionId.RANGED_SHOT)] = True

        return logits, valid, probe

    def action_to_input(self, action: PlayerActionId, obs: DelayedPlayerObservation) -> PlayerInput:
        to_boss = 1 if obs.delayed_boss_x >= obs.player_x else -1
        if action == PlayerActionId.APPROACH:
            return PlayerInput(move_dir=to_boss)
        if action == PlayerActionId.RETREAT:
            return PlayerInput(move_dir=-to_boss)
        if action == PlayerActionId.DODGE_BACK:
            return PlayerInput(move_dir=-to_boss, dodge=True)
        if action == PlayerActionId.DODGE_CROSSUP:
            return PlayerInput(move_dir=to_boss, dodge=True)
        if action == PlayerActionId.PARRY:
            return PlayerInput(move_dir=0, parry=True)
        if action == PlayerActionId.MELEE_SPIN:
            return PlayerInput(move_dir=0, melee=True)
        if action == PlayerActionId.RANGED_SHOT:
            return PlayerInput(move_dir=0, shoot=True)
        return PlayerInput(move_dir=0)


class AdaptivePlayerBrain:
    """Haguruma-chan Adaptive Player Brain running the identical Layer 1 GearBrainCore."""

    def __init__(
        self,
        spec: dict[str, Any] | None = None,
        *,
        adaptive: bool = True,
        seed: int = 42,
    ) -> None:
        self.spec = spec if spec is not None else load_duel_spec()
        self.adaptive = bool(adaptive)
        self.seed = int(seed)
        obs_cfg = self.spec["observation"]
        self.core = GearBrainCore(
            GearBrainConfig(
                delay_frames=int(obs_cfg["delay_frames"]),
                surprise_z_threshold=float(obs_cfg["exafference_surprise_z_threshold"]),
                gear_switch_cooldown=int(obs_cfg["gear_switch_cooldown_frames"]),
                gear_switch_hysteresis=float(obs_cfg["gear_switch_hysteresis_margin"]),
                probe_uncertainty_threshold=float(obs_cfg["feint_probe_uncertainty_threshold"]),
                probe_cooldown=int(obs_cfg["feint_probe_cooldown_frames"]),
            )
        )
        self.adapter = HagurumaPlayerAdapter(self.spec)
        self.switch_count: int = 0

    def load_player_soul(self, packet_str: str) -> dict[str, Any]:
        info = import_boss_soul_packet(packet_str)
        self.core.load_soul_anchor(
            code=info["code"].tolist(),
            order_flag=int(info["order_flag"]),
            gain_bit=int(info["gain_bit"]),
            generation=int(info["generation"]),
        )
        self.switch_count = 0
        return info

    def export_current_player_soul(self, generation: int | None = None) -> dict[str, Any]:
        gen = self.core.current_generation() if generation is None else int(generation)
        return export_boss_soul_packet(
            code=self.core.gear_code,
            order_flag=self.core.order_flag,
            gain_bit=self.core.gain_bit,
            origin_tag="player_adaptive_haguruma",
            generation=gen,
        )

    def sleep_reset(self) -> None:
        self.core.sleep_reset()
        self.switch_count = 0

    def reset(self, obs0: DelayedPlayerObservation | None = None) -> None:
        _ = obs0
        self.core.reset()
        self.switch_count = 0

    def decide(self, obs: DelayedPlayerObservation) -> PlayerDecision:
        t0 = time.perf_counter()
        dist = abs(float(obs.delayed_boss_x) - float(obs.player_x))
        can_decide = obs.player_state in (PlayerStateId.IDLE, PlayerStateId.MOVE)

        spacing_off, agg_bias = self.adapter.map_params(self.core.param_vec)
        obs_vec, z_pred, pred_x = self.adapter.extract_obs_and_prediction(obs)
        reward = self.adapter.extract_reward(obs)
        phi = self.adapter.compute_condition_basis(obs, dist, spacing_off)
        base_logits, valid_mask, probe_mask = self.adapter.build_action_priors(
            obs, dist, spacing_off, agg_bias
        )

        core_out = self.core.step(
            obs_vec=obs_vec,
            z_pred=z_pred,
            phi=phi,
            base_logits=base_logits,
            valid_action_mask=valid_mask,
            reward_signal=reward,
            probe_mask=probe_mask,
            commit_actions_mask=self.adapter.COMMIT_MASK,
            can_decide=can_decide and self.adaptive,
            adaptive=self.adaptive,
        )
        if core_out.gear_switched:
            self.switch_count += 1

        act = PlayerActionId(core_out.action_idx) if can_decide else PlayerActionId.IDLE
        p_in = self.adapter.action_to_input(act, obs)
        new_spacing, new_agg = self.adapter.map_params(core_out.param_vec)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return PlayerDecision(
            action=act,
            player_input=p_in,
            probe_active=bool(core_out.probe_active),
            m_star_26bit=int(core_out.m_star_26bit),
            gear_code=tuple(int(v) for v in core_out.gear_code),
            order_flag=int(core_out.order_flag),
            gain_bit=int(core_out.gain_bit),
            predicted_boss_x=float(pred_x),
            surprise_z=float(core_out.surprise_z),
            uncertainty=float(core_out.uncertainty),
            ctm_ticks=int(core_out.think_ticks),
            infer_ms=float(infer_ms),
            spacing_offset=float(new_spacing),
            aggression_bias=float(new_agg),
            generation=int(core_out.generation),
            gear_switched=bool(core_out.gear_switched),
            rolled_back=bool(core_out.rolled_back),
        )
