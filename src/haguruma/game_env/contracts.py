"""M8.3 Duel Arena & Tactical Adapter Frozen Contracts (Types, Schemas, Validators).

LOCKED BEFORE IMPLEMENTATION:
Do NOT relax invariants or loosen validation rules during implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DUEL_SCHEMA_VERSION = "duel_arena_v1"
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / "duel_spec.json"

WINDUP_DELTA_MIN = -4
WINDUP_DELTA_MAX = 14
MIN_EFFECTIVE_WINDUP_FRAMES = 10
MAX_EFFECTIVE_WINDUP_FRAMES = 42
LUNGE_SCALE_MIN = 0.75
LUNGE_SCALE_MAX = 1.35

BOSS_ORIGIN_ID_TO_NAME: dict[int, str] = {
    32: "boss_standard",
    33: "boss_anti_dodge",
    34: "boss_anti_parry",
    35: "boss_anti_kite",
    36: "boss_anti_punish",
    37: "boss_adaptive_duelist",
    38: "player_adaptive_haguruma",
}
BOSS_ORIGIN_NAME_TO_ID: dict[str, int] = {v: k for k, v in BOSS_ORIGIN_ID_TO_NAME.items()}


def load_duel_spec(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_SPEC_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != DUEL_SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected duel_spec schema_version={data.get('schema_version')!r}, "
            f"expected {DUEL_SCHEMA_VERSION!r}"
        )
    delay_frames = int(data["observation"]["delay_frames"])
    if not (9 <= delay_frames <= 12):
        raise ValueError(
            f"INV-RISK-15 violation: delay_frames must be in [9, 12] (150-200ms @ 60Hz), got {delay_frames}"
        )
    return data


def clamp_windup_frames(
    base_windup_frames: int,
    windup_delta_frames: int,
    spec: Mapping[str, Any] | None = None,
) -> int:
    """Compute strictly bounded effective windup frames (always >= 10F, never <= 0)."""
    cm = (spec or {}).get("boss", {}).get("continuous_modulation", {})
    d_min = int(cm.get("windup_delta_min", WINDUP_DELTA_MIN))
    d_max = int(cm.get("windup_delta_max", WINDUP_DELTA_MAX))
    min_eff = int(cm.get("min_effective_windup_frames", MIN_EFFECTIVE_WINDUP_FRAMES))
    max_eff = int(cm.get("max_effective_windup_frames", MAX_EFFECTIVE_WINDUP_FRAMES))
    clamped_delta = max(d_min, min(d_max, int(windup_delta_frames)))
    return max(min_eff, min(max_eff, int(base_windup_frames) + clamped_delta))


def clamp_lunge_scale(
    lunge_scale: float,
    spec: Mapping[str, Any] | None = None,
) -> float:
    """Clamp continuous lunge multiplier strictly into safe bounds [0.75, 1.35]."""
    cm = (spec or {}).get("boss", {}).get("continuous_modulation", {})
    s_min = float(cm.get("lunge_scale_min", LUNGE_SCALE_MIN))
    s_max = float(cm.get("lunge_scale_max", LUNGE_SCALE_MAX))
    val = float(lunge_scale)
    if not math.isfinite(val):
        raise ValueError(f"lunge_scale must be finite, got {lunge_scale}")
    return max(s_min, min(s_max, val))


class PlayerStateId(IntEnum):
    IDLE = 0
    MOVE = 1
    DODGE = 2
    PARRY_STARTUP = 3
    PARRY_ACTIVE = 4
    PARRY_RECOVER = 5
    MELEE_WINDUP = 6
    MELEE_ACTIVE = 7
    MELEE_RECOVER = 8
    SHOT_CAST = 9
    SHOT_RECOVER = 10
    HITSTUN = 11


class BossStateId(IntEnum):
    IDLE = 0
    APPROACH = 1
    SLASH_WINDUP = 2
    SLASH_ACTIVE = 3
    SLASH_RECOVER = 4
    DELAY_WINDUP = 5
    DELAY_ACTIVE = 6
    DELAY_RECOVER = 7
    THRUST_WINDUP = 8
    THRUST_ACTIVE = 9
    THRUST_RECOVER = 10
    FEINT_WINDUP = 11
    FEINT_CANCEL = 12
    STEP_CHASE = 13
    STAGGER = 14
    HITSTUN = 15


class BossActionId(IntEnum):
    IDLE = 0
    APPROACH = 1
    RETREAT = 2
    SLASH = 3
    DELAY_SLASH = 4
    THRUST = 5
    FEINT = 6
    STEP_CHASE = 7


class PlayerActionId(IntEnum):
    IDLE = 0
    APPROACH = 1
    RETREAT = 2
    DODGE_BACK = 3
    DODGE_CROSSUP = 4
    PARRY = 5
    MELEE_SPIN = 6
    RANGED_SHOT = 7


class DuelEventKind(IntEnum):
    NONE = 0
    BOSS_HIT_PLAYER = 1
    PLAYER_DODGED_BOSS = 2
    PLAYER_PARRIED_BOSS = 3
    PLAYER_MELEE_HIT_BOSS = 4
    PLAYER_SHOT_HIT_BOSS = 5
    PLAYER_SHOT_CRIT_STAGGER = 6
    BOSS_WHIFF = 7
    BOSS_FEINT_BAITED_PARRY = 8


EVENT_PRIORITY: dict[DuelEventKind, int] = {
    DuelEventKind.NONE: 0,
    DuelEventKind.BOSS_WHIFF: 1,
    DuelEventKind.PLAYER_MELEE_HIT_BOSS: 2,
    DuelEventKind.PLAYER_SHOT_HIT_BOSS: 3,
    DuelEventKind.PLAYER_DODGED_BOSS: 4,
    DuelEventKind.BOSS_HIT_PLAYER: 5,
    DuelEventKind.BOSS_FEINT_BAITED_PARRY: 6,
    DuelEventKind.PLAYER_SHOT_CRIT_STAGGER: 7,
    DuelEventKind.PLAYER_PARRIED_BOSS: 8,
}


def select_primary_event(events: Sequence[DuelEventKind]) -> DuelEventKind:
    """Return the highest-priority representative event from a frame's event tuple."""
    if not events:
        return DuelEventKind.NONE
    return max(events, key=lambda e: EVENT_PRIORITY.get(e, 0))


@dataclass(frozen=True)
class PlayerInput:
    """Single-frame player command (Haguruma-chan moves right `->` toward boss)."""

    move_dir: int = 0  # -1 (left/back), 0 (neutral), +1 (right/forward `->`)
    dodge: bool = False
    parry: bool = False
    melee: bool = False
    shoot: bool = False

    def __post_init__(self) -> None:
        if self.move_dir not in (-1, 0, 1):
            raise ValueError(f"move_dir must be in {{-1, 0, 1}}, got {self.move_dir}")


@dataclass(frozen=True)
class BossDecision:
    """High-level boss decision output by the tactical brain."""

    action: BossActionId
    probe_active: bool = False
    m_star_26bit: int = 0
    gear_code: tuple[int, ...] = field(default_factory=lambda: (0,) * 64)
    order_flag: int = 0
    gain_bit: int = 1
    predicted_player_x: float = 3.0
    surprise_z: float = 0.0
    uncertainty: float = 0.0
    ctm_ticks: int = 1
    infer_ms: float = 0.0
    windup_delta_frames: int = 0
    lunge_scale: float = 1.0
    generation: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.action, BossActionId):
            raise TypeError(f"action must be BossActionId, got {type(self.action)}")
        if len(self.gear_code) != 64:
            raise ValueError(f"gear_code must have length 64, got {len(self.gear_code)}")
        active = sum(1 for v in self.gear_code if v != 0)
        if active > 4:
            raise ValueError(f"gear_code sparsity violation: ||m||_0={active} > 4")
        if any(v not in (-1, 0, 1) for v in self.gear_code):
            raise ValueError("gear_code values must be in {-1, 0, +1}")
        if not (0 <= self.m_star_26bit < (1 << 26)):
            raise ValueError(f"m_star_26bit out of 26-bit range: {self.m_star_26bit}")
        if not (WINDUP_DELTA_MIN <= int(self.windup_delta_frames) <= WINDUP_DELTA_MAX):
            raise ValueError(
                f"windup_delta_frames={self.windup_delta_frames} out of [{WINDUP_DELTA_MIN}, {WINDUP_DELTA_MAX}]"
            )
        if not math.isfinite(self.lunge_scale) or not (LUNGE_SCALE_MIN - 1e-6 <= self.lunge_scale <= LUNGE_SCALE_MAX + 1e-6):
            raise ValueError(
                f"lunge_scale={self.lunge_scale} out of [{LUNGE_SCALE_MIN}, {LUNGE_SCALE_MAX}]"
            )
        if not (0 <= int(self.generation) <= 15):
            raise ValueError(f"generation={self.generation} out of [0, 15]")
        for name, val in (
            ("predicted_player_x", self.predicted_player_x),
            ("surprise_z", self.surprise_z),
            ("uncertainty", self.uncertainty),
            ("infer_ms", self.infer_ms),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")


@dataclass(frozen=True)
class PlayerDecision:
    """High-level player decision output by AdaptivePlayerBrain (Layer 1 GearBrainCore)."""

    action: PlayerActionId
    player_input: PlayerInput
    probe_active: bool = False
    m_star_26bit: int = 0
    gear_code: tuple[int, ...] = field(default_factory=lambda: (0,) * 64)
    order_flag: int = 0
    gain_bit: int = 1
    predicted_boss_x: float = 9.0
    surprise_z: float = 0.0
    uncertainty: float = 0.0
    ctm_ticks: int = 1
    infer_ms: float = 0.0
    spacing_offset: float = 0.0
    aggression_bias: float = 0.0
    generation: int = 0
    gear_switched: bool = False
    rolled_back: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.action, PlayerActionId):
            raise TypeError(f"action must be PlayerActionId, got {type(self.action)}")
        if len(self.gear_code) != 64:
            raise ValueError(f"gear_code must have length 64, got {len(self.gear_code)}")
        active = sum(1 for v in self.gear_code if v != 0)
        if active > 4:
            raise ValueError(f"gear_code sparsity violation: ||m||_0={active} > 4")
        if any(v not in (-1, 0, 1) for v in self.gear_code):
            raise ValueError("gear_code values must be in {-1, 0, +1}")
        if not (0 <= self.m_star_26bit < (1 << 26)):
            raise ValueError(f"m_star_26bit out of 26-bit range: {self.m_star_26bit}")
        if not (0 <= int(self.generation) <= 15):
            raise ValueError(f"generation={self.generation} out of [0, 15]")
        for name, val in (
            ("predicted_boss_x", self.predicted_boss_x),
            ("surprise_z", self.surprise_z),
            ("uncertainty", self.uncertainty),
            ("infer_ms", self.infer_ms),
            ("spacing_offset", self.spacing_offset),
            ("aggression_bias", self.aggression_bias),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")


@dataclass(frozen=True)
class ProjectileState:
    x: float
    vx: float
    ttl: int
    active: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.vx)):
            raise ValueError(f"Projectile coordinates must be finite: x={self.x}, vx={self.vx}")
        if self.ttl < 0:
            raise ValueError(f"Projectile ttl must be >= 0, got {self.ttl}")


@dataclass(frozen=True)
class FighterState:
    x: float
    vx: float
    facing: int  # +1 right (`->`), -1 left (`<-`)
    hp: float
    stamina: float
    state: int
    state_frame: int
    cooldown: int
    dodge_dir: int = 0
    consecutive_feints: int = 0
    hit_registered: bool = False

    def __post_init__(self) -> None:
        for name, val in (("x", self.x), ("vx", self.vx), ("hp", self.hp), ("stamina", self.stamina)):
            if not math.isfinite(val):
                raise ValueError(f"FighterState.{name} must be finite, got {val}")
        if self.facing not in (-1, 1):
            raise ValueError(f"facing must be -1 or +1, got {self.facing}")
        if self.state_frame < 0 or self.cooldown < 0 or self.consecutive_feints < 0:
            raise ValueError("Frame counters and consecutive_feints must be >= 0")


@dataclass(frozen=True)
class DuelState:
    frame: int
    player: FighterState
    boss: FighterState
    projectiles: tuple[ProjectileState, ...]
    last_event: DuelEventKind = DuelEventKind.NONE
    events: tuple[DuelEventKind, ...] = ()
    done: bool = False
    winner: str = ""  # "", "player", "boss", "draw"

    def validate_bounds(self, spec: Mapping[str, Any]) -> None:
        x_min = float(spec["arena"]["x_min"])
        x_max = float(spec["arena"]["x_max"])
        p_max_hp = float(spec["player"]["max_hp"])
        b_max_hp = float(spec["boss"]["max_hp"])
        p_max_st = float(spec["player"]["max_stamina"])
        b_max_st = float(spec["boss"]["max_stamina"])
        max_feints = int(spec["boss"]["max_consecutive_feints"])

        if not (x_min - 1e-6 <= self.player.x <= x_max + 1e-6):
            raise AssertionError(f"Player x out of bounds: {self.player.x} not in [{x_min}, {x_max}]")
        if not (x_min - 1e-6 <= self.boss.x <= x_max + 1e-6):
            raise AssertionError(f"Boss x out of bounds: {self.boss.x} not in [{x_min}, {x_max}]")
        if not (0.0 <= self.player.hp <= p_max_hp + 1e-6):
            raise AssertionError(f"Player HP out of bounds: {self.player.hp}")
        if not (0.0 <= self.boss.hp <= b_max_hp + 1e-6):
            raise AssertionError(f"Boss HP out of bounds: {self.boss.hp}")
        if not (0.0 <= self.player.stamina <= p_max_st + 1e-6):
            raise AssertionError(f"Player stamina out of bounds: {self.player.stamina}")
        if not (0.0 <= self.boss.stamina <= b_max_st + 1e-6):
            raise AssertionError(f"Boss stamina out of bounds: {self.boss.stamina}")
        if self.boss.consecutive_feints > max_feints:
            raise AssertionError(
                f"Boss consecutive_feints={self.boss.consecutive_feints} > {max_feints}"
            )
        if self.winner not in ("", "player", "boss", "draw"):
            raise AssertionError(f"Invalid winner value: {self.winner!r}")


@dataclass(frozen=True)
class DelayedBossObservation:
    """Strictly causal observation visible to the boss at time `t`."""

    current_frame: int
    observed_player_frame: int
    delay_frames: int
    boss_x: float
    boss_vx: float
    boss_facing: int
    boss_hp_ratio: float
    boss_stamina_ratio: float
    boss_state: BossStateId
    boss_state_frame: int
    boss_consecutive_feints: int
    delayed_player_x: float
    delayed_player_vx: float
    delayed_player_state: PlayerStateId
    delayed_player_state_frame: int
    delayed_player_hp_ratio: float
    delayed_projectile_count: int
    delayed_nearest_projectile_dx: float
    delayed_last_event: DuelEventKind
    delayed_boss_x: float = 9.0
    delayed_boss_state: BossStateId = BossStateId.IDLE
    delayed_boss_facing: int = -1
    delayed_events: tuple[DuelEventKind, ...] = ()

    def __post_init__(self) -> None:
        if self.delay_frames < 9:
            raise ValueError(f"Anti-cheat invariant: delay_frames={self.delay_frames} < 9")
        if self.current_frame >= self.delay_frames:
            if self.observed_player_frame > self.current_frame - self.delay_frames:
                raise ValueError(
                    f"Causal leak detected: observed_player_frame={self.observed_player_frame} > "
                    f"current_frame - delay_frames ({self.current_frame - self.delay_frames})"
                )
        elif self.observed_player_frame != 0:
            raise ValueError(
                f"Startup causal leak: for current_frame={self.current_frame} < delay_frames="
                f"{self.delay_frames}, observed_player_frame must be 0, got {self.observed_player_frame}"
            )

    def to_feature_vector(self) -> np.ndarray:
        """Deterministic 16-dim float32 public observation vector (zero hidden bot IDs)."""
        dx = (self.delayed_player_x - self.boss_x) / 12.0
        dist = abs(dx)
        return np.array(
            [
                dx,
                dist,
                self.delayed_player_vx * 4.0,
                self.boss_vx * 4.0,
                float(self.boss_facing),
                self.boss_hp_ratio,
                self.boss_stamina_ratio,
                self.delayed_player_hp_ratio,
                float(self.delayed_player_state) / 11.0,
                min(1.0, float(self.delayed_player_state_frame) / 30.0),
                float(self.boss_state) / 15.0,
                min(1.0, float(self.boss_state_frame) / 30.0),
                float(self.boss_consecutive_feints) / 2.0,
                min(1.0, float(self.delayed_projectile_count) / 2.0),
                max(-1.0, min(1.0, self.delayed_nearest_projectile_dx / 6.0)),
                float(self.delayed_last_event) / 8.0,
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class DelayedPlayerObservation:
    """Strictly causal observation visible to Haguruma-chan AI at time `t` (delay_frames >= 9)."""

    current_frame: int
    observed_boss_frame: int
    delay_frames: int
    player_x: float
    player_vx: float
    player_facing: int
    player_hp_ratio: float
    player_stamina_ratio: float
    player_state: PlayerStateId
    player_state_frame: int
    player_cooldown: int
    active_projectile_count: int
    delayed_boss_x: float
    delayed_boss_vx: float
    delayed_boss_facing: int
    delayed_boss_state: BossStateId
    delayed_boss_state_frame: int
    delayed_boss_hp_ratio: float
    delayed_last_event: DuelEventKind
    delayed_events: tuple[DuelEventKind, ...] = ()

    def __post_init__(self) -> None:
        if self.delay_frames < 9:
            raise ValueError(f"Anti-cheat invariant: delay_frames={self.delay_frames} < 9")
        if self.current_frame >= self.delay_frames:
            if self.observed_boss_frame > self.current_frame - self.delay_frames:
                raise ValueError(
                    f"Causal leak detected: observed_boss_frame={self.observed_boss_frame} > "
                    f"current_frame - delay_frames ({self.current_frame - self.delay_frames})"
                )
        elif self.observed_boss_frame != 0:
            raise ValueError(
                f"Startup causal leak: for current_frame={self.current_frame} < delay_frames="
                f"{self.delay_frames}, observed_boss_frame must be 0, got {self.observed_boss_frame}"
            )


@dataclass(frozen=True)
class TacticalSMCVector:
    """5-channel forgetting-RLS tactical admittance summary (matches M8 5ch SMC seam)."""

    r_dodge_dir: float
    r_parry_greed: float
    r_kite_pressure: float
    r_punish_speed: float
    r_guard_freq: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.r_dodge_dir,
                self.r_parry_greed,
                self.r_kite_pressure,
                self.r_punish_speed,
                self.r_guard_freq,
            ],
            dtype=np.float32,
        )
