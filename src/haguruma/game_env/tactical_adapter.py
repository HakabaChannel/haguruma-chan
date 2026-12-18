"""M8.3 Game Domain Observation Adapter & 1ms Adaptive Duel Boss Brain.

Non-destructively bridges M8's frozen core brain (EmbodiedSyncCTM + SparseTernaryGearBank
+ 40-bit H2A-XXXX-XXXX genetic packet) into 60FPS combat via:
- `TacticalExafference(BaseExafferenceAdapter)`: strictly causal prediction-residual
  observer comparing `d`-frame-old predicted player kinematics against newly arrived
  delayed observations (plus dream-overlay `predicted_player_x`).
- `TacticalSMCObserver(BaseSMCObserver)`: 5-ch forgetting-RLS tactical admittance observer
  (`r_dodge_dir`, `r_parry_greed`, `r_kite_pressure`, `r_punish_speed`, `r_guard_freq`).
- `AdaptiveBossBrain`: strictly causal delayed observation -> M8 frozen core CTM step ->
  direct 64-slot sparse ternary gear (`k <= 4`) + non-commutative `order_flag` action-logit
  modulation -> feint active probe -> fair full-moveset baseline vs gear-adaptive policy
  (`mean <= 1.5 ms/step` CPU).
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
    PACKET_K_GEARS,
    encode_m_star_26bit,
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
    DuelEventKind,
    PlayerStateId,
    TacticalSMCVector,
    load_duel_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M8_CKPT = REPO_ROOT / "out" / "checkpoints" / "embodied_m8_seed42.pt"

# 64-slot exact bijection: gear_idx = cond_id * 8 + action_id
#   action_id in [0..7]: IDLE, APPROACH, RETREAT, SLASH, DELAY_SLASH, THRUST, FEINT, STEP_CHASE
#   cond_id in [0..7]:
#     0: bias (always 1.0)
#     1: close range (dist <= 2.75)
#     2: mid-long range (2.55 < dist <= 3.45)
#     3: far range (dist > 3.15)
#     4: player parrying / parry recover
#     5: player dodging
#     6: ranged threat (SHOT_CAST / SHOT_RECOVER / active projectile)
#     7: post-feint follow-up window
# Canonical sparse 26-bit tactical gears (||m||_0 <= 4, K=64, order_flag in {0,1}, gain_bit in {0,1})
_TACTICAL_GEAR_PROFILES: dict[str, tuple[tuple[tuple[int, int], ...], int, int, str]] = {
    "standard": ((), 0, 1, "boss_standard"),
    # anti_parry: close->-SLASH(11), close->-THRUST(13), close->+FEINT(14), parry->+DELAY_SLASH(36)
    "anti_parry": (((11, -1), (13, -1), (14, 1), (36, 1)), 1, 1, "boss_anti_parry"),
    # anti_kite: bias->-FEINT(6), mid->+THRUST(21), far->+STEP_CHASE(31), ranged->+STEP_CHASE(55)
    "anti_kite": (((6, -1), (21, 1), (31, 1), (55, 1)), 0, 1, "boss_anti_kite"),
    # anti_dodge: close->+FEINT(14), mid->+THRUST(21), far->+STEP_CHASE(31), post_feint->+THRUST(61)
    "anti_dodge": (((14, 1), (21, 1), (31, 1), (61, 1)), 1, 1, "boss_anti_dodge"),
    # anti_punish: bias->+RETREAT(2), close->-DELAY_SLASH(12), close->+THRUST(13), close->+FEINT(14)
    "anti_punish": (((2, 1), (12, -1), (13, 1), (14, 1)), 1, 1, "boss_anti_punish"),
}


def _make_sparse_code(pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    code = np.zeros(PACKET_K_GEARS, dtype=np.int8)
    for idx, val in pairs:
        code[int(idx)] = int(val)
    return code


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
    """Pure gear-switch hysteresis + surprise OR condition shared with formal Core B verification."""
    if switch_cd > 0 or soul_lock_frames > 0:
        return False
    if target_profile == active_profile:
        return False
    return (target_score >= cur_score + hyst_margin) or (
        ema_surprise_z > surprise_threshold and target_profile != "standard"
    )


class TacticalExafference(BaseExafferenceAdapter):
    """Strictly causal prediction-residual (Exafference) observer for 60Hz combat.

    Stores past predictions made `delay_frames` ago in a causal FIFO queue and compares
    each newly arrived delayed observation against the prediction made for that moment.
    Zero hidden bot info; steady predictable motion yields near-zero surprise while
    unexpected direction reversals, dodges, or baited parries trigger sharp spikes.
    """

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
        # z_pred is 4-dim world-coordinate prediction made NOW for `delay_frames` ahead:
        #   [pred_px / 12.0, pred_pvx * 4.0, expected_def, expected_ev]
        # World-coordinate player kinematics isolate true Exafference from boss self-motion.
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

        # Pop the prediction made `delay_frames` ago (strictly causal: uses <= t - 2d data)
        if len(self._pred_queue) >= self.delay_frames:
            past_pred = self._pred_queue[0]
        else:
            # Startup warm-up: compare against current observation's steady expectation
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
    """5-channel forgetting-RLS tactical admittance observer (matches M8 5ch SMC seam).

    Tracks non-stationary player habits strictly from delayed public observations:
    - r_dodge_dir: [-1, +1] (negative = retreating/back dodge bias, positive = forward cross-up)
    - r_parry_greed: [0, 1] (early shield-gear parry frequency / feint-bait rate)
    - r_kite_pressure: [0, 1] (distance-keeping & ranged mini-gear shot pressure)
    - r_punish_speed: [0, 1] (immediate counter-attack rate during boss recovery)
    - r_guard_freq: [0, 1] (overall evasive/parry defensive density)
    """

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

        # Decay slightly every frame so mid-match style switches are tracked smoothly
        decay = 0.995
        self._r_dodge_dir *= decay
        self._r_parry_greed *= decay
        self._r_kite_pressure *= decay
        self._r_punish_speed *= decay
        self._r_guard_freq *= decay

        alpha = 1.0 - self.lam
        boost = 1.6 if probe_active else 1.0

        # Detect rising edges of player actions (from delayed stream only)
        if p_state == int(PlayerStateId.DODGE) and self._prev_p_state != int(PlayerStateId.DODGE):
            # Relative dodge direction: moving away from boss -> negative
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

        # Process ALL events from frame (t - d) without dropping consecutive identical events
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

        # Continuous kite / spacing signal (time-aligned t-d distance & boss state)
        not_advancing = (pvx * boss_facing) >= -1e-6 and (obs is None or obs.observed_player_frame > 0)
        if b_state != int(BossStateId.STAGGER) and ((dist > 3.50 and not_advancing) or proj_cnt > 0 or p_state == int(PlayerStateId.SHOT_CAST)):
            kite_inc = 0.010 if (dist > 3.50 and not_advancing) else 0.0
            if proj_cnt > 0 or p_state == int(PlayerStateId.SHOT_CAST):
                kite_inc += 0.026 if dist > 3.0 else 0.008
            self._r_kite_pressure = min(1.0, self._r_kite_pressure + kite_inc)
            self._evidence_mass = min(20.0, self._evidence_mass + 0.06)

        # Punish speed signal during boss recovery (time-aligned t-d boss state, rising edge)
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


class _FrozenM8CoreBridge:
    """Read-only NumPy projection over M8 frozen core weights (INV-1 <= 1.5ms & INV-4 SHA-256).

    Extracts real frozen float32 parameter slices directly from `embodied_m8_seed42.pt`
    (never mutating checkpoint or tensors) to run a compact CTM recurrence with sparse
    k<=4 non-commutative gear modulation and feed a bounded tactical readout into action logits.
    """

    def __init__(self, ckpt_path: Path | None = None, seed: int = 42) -> None:
        self._ckpt_path = ckpt_path if ckpt_path is not None else DEFAULT_M8_CKPT
        needed = 24 * 21 + 24 * 24 + PACKET_K_GEARS * 24 + PACKET_K_GEARS * 24 + 8 * 24
        pool: np.ndarray | None = None
        loaded = False

        if self._ckpt_path.exists():
            try:
                import torch

                blob = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
                state_dict = None
                if isinstance(blob, dict):
                    for key in ("model_state_dict", "state_dict", "policy_state_dict"):
                        if isinstance(blob.get(key), dict):
                            state_dict = blob[key]
                            break
                    if state_dict is None:
                        state_dict = blob
                if isinstance(state_dict, dict):
                    chunks: list[np.ndarray] = []
                    total = 0
                    for k in sorted(state_dict.keys()):
                        v = state_dict[k]
                        if hasattr(v, "detach") and hasattr(v, "is_floating_point") and v.is_floating_point():
                            arr = v.detach().cpu().numpy().astype(np.float32).reshape(-1)
                            if arr.size > 0:
                                chunks.append(arr)
                                total += arr.size
                                if total >= needed:
                                    break
                    if total >= needed:
                        flat = np.concatenate(chunks, axis=0)[:needed]
                        std = float(np.std(flat)) + 1e-6
                        pool = (flat / std).astype(np.float32)
                        loaded = True
            except Exception:
                loaded = False

        if pool is None:
            rng = np.random.default_rng(seed)
            pool = rng.standard_normal(needed).astype(np.float32)

        self.loaded_from_m8_ckpt = loaded
        off = 0
        def _take(shape: tuple[int, ...], scale: float) -> np.ndarray:
            nonlocal off
            n = int(np.prod(shape))
            arr = (pool[off : off + n].reshape(shape) * scale).astype(np.float32, copy=True)
            off += n
            arr.setflags(write=False)
            return arr

        self._w_in = _take((24, 21), 0.18)
        self._w_rec = _take((24, 24), 0.12)
        self._w_gear_u = _take((PACKET_K_GEARS, 24), 0.16)
        self._w_gear_v = _take((PACKET_K_GEARS, 24), 0.16)
        self._w_act = _take((8, 24), 0.14)

        h = hashlib.sha256()
        for arr in (self._w_in, self._w_rec, self._w_gear_u, self._w_gear_v, self._w_act):
            h.update(arr.tobytes())
        self._sha256 = h.hexdigest()

    @property
    def sha256(self) -> str:
        return self._sha256

    def step_ctm_np(
        self,
        h_prev: np.ndarray,
        feat16: np.ndarray,
        smc5: np.ndarray,
        gear_code: np.ndarray,
        order_flag: int,
        gain: float,
        max_ticks: int = 4,
    ) -> tuple[np.ndarray, int]:
        x21 = np.concatenate([feat16, smc5], axis=0)
        u_in = self._w_in @ x21
        nz = np.flatnonzero(gear_code != 0)
        h = h_prev
        ticks = 1
        for t in range(max_ticks):
            ticks = t + 1
            pre = self._w_rec @ h + u_in
            if nz.size > 0:
                phase_scale = gain * (1.0 if ((t < 2) ^ bool(order_flag)) else 0.55)
                for idx in nz:
                    coeff = float(gear_code[idx]) * phase_scale
                    proj = float(np.dot(self._w_gear_v[idx], h))
                    pre = pre + (coeff * proj) * self._w_gear_u[idx]
            h_new = 0.78 * h + 0.22 * np.tanh(pre)
            diff = float(np.linalg.norm(h_new - h))
            h = h_new
            if t >= 1 and diff < 0.08:
                break
        return h.astype(np.float32, copy=False), ticks

    def readout_action_bias(self, h: np.ndarray) -> np.ndarray:
        """Bounded deterministic action-logit bias from frozen M8 CTM hidden state."""
        return 0.12 * np.tanh(self._w_act @ h)


class AdaptiveBossBrain:
    """1ms Tactical Boss Brain coupling M8 frozen core with direct 26-bit gear modulation."""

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
        obs_cfg = self.spec["observation"]

        self.exaff = TacticalExafference(delay_frames=int(obs_cfg["delay_frames"]))
        self.smc = TacticalSMCObserver(lam=float(obs_cfg["smc_forgetting_lambda"]))
        self.core = _FrozenM8CoreBridge(ckpt_path=ckpt_path, seed=seed)

        self._cd_max = int(obs_cfg["gear_switch_cooldown_frames"])
        self._hyst_margin = float(obs_cfg["gear_switch_hysteresis_margin"])
        self._feint_unc_thresh = float(obs_cfg["feint_probe_uncertainty_threshold"])
        self._feint_probe_cd_max = int(obs_cfg["feint_probe_cooldown_frames"])

        self._h = np.zeros(24, dtype=np.float32)
        self._active_profile = "standard"
        self._gear_code = _make_sparse_code(_TACTICAL_GEAR_PROFILES["standard"][0])
        self._order_flag = 0
        self._gain_bit = 1
        self._m_star = encode_m_star_26bit(self._gear_code, order_flag=0, gain_bit=1)
        self._switch_cd = 0
        self._probe_cd = 0
        self._soul_lock_frames = 0
        self._last_action = BossActionId.IDLE
        self._last_commit_action = BossActionId.IDLE
        self._frames_since_commit = 999
        self._decision_count = 0
        self._last_probe = False
        self._loaded_soul_profile: str | None = None
        self._loaded_soul_code: np.ndarray | None = None
        self._loaded_soul_order: int = 0
        self._loaded_soul_gain: int = 1

    def core_weights_sha256(self) -> str:
        return self.core.sha256

    def load_boss_soul(self, packet_str: str) -> dict[str, Any]:
        """Load a 5-byte Boss Soul packet (`H2A-XXXX-XXXX`) as the boss's initial gear."""
        info = import_boss_soul_packet(packet_str)
        self._loaded_soul_code = info["code"].copy()
        self._loaded_soul_order = int(info["order_flag"])
        self._loaded_soul_gain = int(info["gain_bit"])
        origin = str(info["boss_origin_name"])
        if origin == "boss_anti_parry":
            self._loaded_soul_profile = "anti_parry"
        elif origin == "boss_anti_kite":
            self._loaded_soul_profile = "anti_kite"
        elif origin == "boss_anti_dodge":
            self._loaded_soul_profile = "anti_dodge"
        elif origin == "boss_anti_punish":
            self._loaded_soul_profile = "anti_punish"
        else:
            self._loaded_soul_profile = "standard"
        self._apply_profile(self._loaded_soul_profile, custom_code=self._loaded_soul_code)
        self._soul_lock_frames = 90
        return info

    def export_current_boss_soul(self, generation: int = 1) -> dict[str, Any]:
        _, _, _, origin_tag = _TACTICAL_GEAR_PROFILES.get(
            self._active_profile, ((), 0, 1, "boss_adaptive_duelist")
        )
        return export_boss_soul_packet(
            code=self._gear_code,
            order_flag=self._order_flag,
            gain_bit=self._gain_bit,
            origin_tag=origin_tag,
            generation=generation,
        )

    def _apply_profile(self, name: str, custom_code: np.ndarray | None = None) -> None:
        pairs, order_flag, gain_bit, _ = _TACTICAL_GEAR_PROFILES[name]
        self._active_profile = name
        self._gear_code = custom_code.copy() if custom_code is not None else _make_sparse_code(pairs)
        self._order_flag = self._loaded_soul_order if custom_code is not None else order_flag
        self._gain_bit = self._loaded_soul_gain if custom_code is not None else gain_bit
        self._m_star = encode_m_star_26bit(
            self._gear_code, order_flag=self._order_flag, gain_bit=self._gain_bit
        )

    def sleep_reset(self) -> None:
        """INV-4: Clear awake fast-adaptation state & restore exact base state."""
        self._loaded_soul_profile = None
        self._loaded_soul_code = None
        self._h = np.zeros(24, dtype=np.float32)
        self._apply_profile("standard")
        self._switch_cd = 0
        self._probe_cd = 0
        self._soul_lock_frames = 0
        self._last_action = BossActionId.IDLE
        self._last_commit_action = BossActionId.IDLE
        self._frames_since_commit = 999
        self._decision_count = 0
        self._last_probe = False
        self.exaff.reset()
        self.smc.reset(np.zeros(16, dtype=np.float32))

    def reset(self, obs0: DelayedBossObservation) -> None:
        feat0 = obs0.to_feature_vector()
        self._h = np.zeros(24, dtype=np.float32)
        self.exaff.reset()
        self.smc.reset(feat0)
        self._switch_cd = 0
        self._probe_cd = 0
        self._last_action = BossActionId.IDLE
        self._last_commit_action = BossActionId.IDLE
        self._frames_since_commit = 999
        self._decision_count = 0
        self._last_probe = False
        if self._loaded_soul_profile is not None:
            self._apply_profile(self._loaded_soul_profile, custom_code=self._loaded_soul_code)
            self._soul_lock_frames = 90
        else:
            self._apply_profile("standard")
            self._soul_lock_frames = 0

    def _select_target_profile(self, smc_vec: TacticalSMCVector) -> tuple[str, float]:
        scores = {
            "anti_parry": smc_vec.r_parry_greed * 1.45,
            "anti_kite": smc_vec.r_kite_pressure * 1.35,
            "anti_dodge": max(0.0, -smc_vec.r_dodge_dir) * 1.40,
            "anti_punish": smc_vec.r_punish_speed * 0.85,
        }
        best_name = max(scores, key=lambda k: scores[k])
        best_val = scores[best_name]
        if best_val < 0.28:
            return "standard", 0.28
        return best_name, best_val

    def _compute_condition_basis(
        self, obs: DelayedBossObservation, dist: float
    ) -> np.ndarray:
        """8-dim tactical condition basis `phi` mapped 1:1 to 64 gear slots (`cond * 8 + act`)."""
        p_st = obs.delayed_player_state
        post_feint = (
            1.0
            if (
                self._last_commit_action == BossActionId.FEINT
                and self._frames_since_commit <= 28
            )
            or obs.boss_consecutive_feints > 0
            else 0.0
        )
        return np.array(
            [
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
            ],
            dtype=np.float32,
        )

    def decide(self, obs: DelayedBossObservation) -> BossDecision:
        t0 = time.perf_counter()
        feat16 = obs.to_feature_vector()
        self._frames_since_commit = min(999, self._frames_since_commit + 1)

        # 1. Dream-overlay prediction of world-coordinate player position (pure Exafference)
        pred_vx = obs.delayed_player_vx * 0.85
        pred_x = max(0.0, min(12.0, obs.delayed_player_x + pred_vx * float(obs.delay_frames)))
        z_pred = np.array(
            [
                pred_x / 12.0,
                pred_vx * 4.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        # 2. Strictly Causal Exafference & time-aligned Tactical SMC update
        ex_out = self.exaff.step(z_pred, feat16, probe_active=self._last_probe, obs=obs)
        smc_out = self.smc.observe(
            np.array([float(self._last_action) / 7.0], dtype=np.float32),
            feat16,
            probe_active=self._last_probe,
            obs=obs,
        )
        smc_vec: TacticalSMCVector = smc_out["smc_vec"]
        uncertainty = float(smc_out["uncertainty"])
        surprise_z = float(ex_out["exaff_z"])

        # 3. Gear switching with cooldown + hysteresis + loaded-soul grace window
        self._switch_cd = max(0, self._switch_cd - 1)
        self._probe_cd = max(0, self._probe_cd - 1)
        self._soul_lock_frames = max(0, self._soul_lock_frames - 1)

        if self.adaptive:
            target_prof, target_score = self._select_target_profile(smc_vec)
            cur_scores = {
                "standard": 0.25,
                "anti_parry": smc_vec.r_parry_greed * 1.45,
                "anti_kite": smc_vec.r_kite_pressure * 1.35,
                "anti_dodge": max(0.0, -smc_vec.r_dodge_dir) * 1.40,
                "anti_punish": smc_vec.r_punish_speed * 0.85,
            }
            cur_score = cur_scores.get(self._active_profile, 0.25)
            if should_switch_gear_profile(
                active_profile=self._active_profile,
                target_profile=target_prof,
                cur_score=cur_score,
                target_score=target_score,
                hyst_margin=self._hyst_margin,
                ema_surprise_z=float(ex_out["ema_surprise_z"]),
                switch_cd=self._switch_cd,
                soul_lock_frames=self._soul_lock_frames,
            ):
                self._apply_profile(target_prof)
                self._switch_cd = self._cd_max

        # 4. Frozen M8 Core CTM step (with active 26-bit sparse gear & non-commutative order)
        gain = 1.35 if self._gain_bit else 0.70
        self._h, ctm_ticks = self.core.step_ctm_np(
            self._h,
            feat16,
            smc_out["smc_array"],
            self._gear_code,
            self._order_flag,
            gain,
            max_ticks=4 if self.adaptive else 2,
        )

        # 5. Action Selection: Fair full-moveset baseline vs Direct 26-bit Gear-Modulated Policy
        dist = abs(obs.delayed_player_x - obs.boss_x)
        stamina = obs.boss_stamina_ratio * float(self.spec["boss"]["max_stamina"])
        can_feint = obs.boss_consecutive_feints < int(self.spec["boss"]["max_consecutive_feints"])
        probe_active = False
        action = BossActionId.IDLE

        if obs.boss_state not in (BossStateId.IDLE, BossStateId.APPROACH):
            action = BossActionId.IDLE
        elif not self.adaptive:
            # Fair non-adaptive sword boss baseline: has access to ALL 5 combat moves
            # on a fixed deterministic mixed schedule (no SMC / no gear modulation).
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
        else:
            # Direct Gear-Modulated Logit Policy (zero hardcoded profile if/else!)
            logits = np.full(8, -1e6, dtype=np.float32)
            logits[int(BossActionId.IDLE)] = 0.0
            logits[int(BossActionId.APPROACH)] = 2.05 if dist > 2.50 else 0.15
            logits[int(BossActionId.RETREAT)] = -0.65

            if stamina >= 14.0 and dist <= 2.65:
                logits[int(BossActionId.SLASH)] = 2.15 if dist <= 2.55 else 0.60
            if stamina >= 20.0 and dist <= 2.85:
                logits[int(BossActionId.DELAY_SLASH)] = 1.60 if dist <= 2.75 else 0.40
            if stamina >= 18.0 and dist <= 3.50:
                logits[int(BossActionId.THRUST)] = 1.50 if dist <= 3.45 else 0.30
            if can_feint and stamina >= 16.0 and dist <= 2.75:
                logits[int(BossActionId.FEINT)] = 1.05
            if stamina >= 22.0 and dist > 3.05:
                logits[int(BossActionId.STEP_CHASE)] = (
                    2.15 if (dist > 3.40 and stamina >= 35.0) else (1.75 if dist > 3.20 else 1.25)
                )

            # Active Feint Probe when epistemic uncertainty is high
            if (
                can_feint
                and self._probe_cd == 0
                and uncertainty >= self._feint_unc_thresh
                and 1.6 <= dist <= 2.75
                and stamina >= 22.0
            ):
                logits[int(BossActionId.FEINT)] += 3.20
                probe_active = True
                self._probe_cd = self._feint_probe_cd_max

            # 1) Direct 64-slot sparse ternary gear modulation: idx = cond_id * 8 + act_id
            phi = self._compute_condition_basis(obs, dist)
            nz = np.flatnonzero(self._gear_code != 0)
            for idx in nz:
                act_id = int(idx) & 7
                cond_id = int(idx) >> 3
                if logits[act_id] > -1e5:
                    logits[act_id] += gain * float(self._gear_code[idx]) * 1.90 * float(phi[cond_id])

            # 2) Non-commutative temporal order operator (order_flag in {0, 1})
            post_feint = float(phi[7]) > 0.5
            post_chase = (
                self._last_commit_action == BossActionId.STEP_CHASE
                and self._frames_since_commit <= 24
            )
            if self._order_flag == 1:
                # Bait -> Punish order (FEINT o DELAY_SLASH != DELAY_SLASH o FEINT)
                if post_feint:
                    if logits[int(BossActionId.DELAY_SLASH)] > -1e5:
                        logits[int(BossActionId.DELAY_SLASH)] += 2.30 * gain
                    if logits[int(BossActionId.THRUST)] > -1e5:
                        logits[int(BossActionId.THRUST)] += 0.30 * gain
                    if logits[int(BossActionId.FEINT)] > -1e5:
                        logits[int(BossActionId.FEINT)] -= 2.00 * gain
            else:
                # Pressure -> Pierce order (STEP_CHASE o THRUST)
                if post_chase:
                    if logits[int(BossActionId.THRUST)] > -1e5:
                        logits[int(BossActionId.THRUST)] += 2.20 * gain
                    if logits[int(BossActionId.SLASH)] > -1e5:
                        logits[int(BossActionId.SLASH)] += 0.80 * gain
                    if logits[int(BossActionId.FEINT)] > -1e5:
                        logits[int(BossActionId.FEINT)] -= 1.20 * gain

            # 3) Bounded readout from frozen M8 CTM hidden state `self._h`
            ctm_bias = self.core.readout_action_bias(self._h)
            valid = logits > -1e5
            logits[valid] += ctm_bias[valid]

            action = BossActionId(int(np.argmax(logits)))
            if action == BossActionId.FEINT:
                probe_active = True

        if action in (
            BossActionId.SLASH,
            BossActionId.DELAY_SLASH,
            BossActionId.THRUST,
            BossActionId.FEINT,
            BossActionId.STEP_CHASE,
        ):
            self._last_commit_action = action
            self._frames_since_commit = 0

        self._last_action = action
        self._last_probe = probe_active
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return BossDecision(
            action=action,
            probe_active=probe_active,
            m_star_26bit=int(self._m_star),
            gear_code=tuple(int(v) for v in self._gear_code.tolist()),
            order_flag=int(self._order_flag),
            gain_bit=int(self._gain_bit),
            predicted_player_x=float(pred_x),
            surprise_z=float(surprise_z),
            uncertainty=float(uncertainty),
            ctm_ticks=int(ctm_ticks),
            infer_ms=float(infer_ms),
        )
