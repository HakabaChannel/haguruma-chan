"""M8.3 Deterministic 2D Side-View Duel Arena (`duel_arena_v1`).

Haguruma-chan (left, advancing `->` right) with outer concentric Shield-Gear notch parry
and ranged mini-gear shot (2.0x crit on boss STAGGER) vs Adaptive Sword Boss (right).

Strictly enforces:
- Layer 2 `CausalDelayGuard` (`delay_frames = 10`, ~166.7ms @ 60Hz):
  Boss observation at frame `t` ONLY sees player state & outcomes from frame `<= max(0, t - d)`.
- P1A-3 continuous boss attack modulation (`windup_delta_frames` in `[-4, +14]` clamped so
  effective windup is always in `[10, 42]`, `lunge_scale` in `[0.75, 1.35]`).
- Hard consecutive feint cap (`<= max_consecutive_feints`) and finite-step return to IDLE.
- Bounded coordinates `[x_min, x_max]` with zero wall penetration and deterministic separation.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from haguruma.game_env.contracts import (
    BossActionId,
    BossDecision,
    BossStateId,
    DelayedBossObservation,
    DelayedPlayerObservation,
    DuelEventKind,
    DuelState,
    FighterState,
    PlayerInput,
    PlayerStateId,
    ProjectileState,
    clamp_lunge_scale,
    clamp_windup_frames,
    load_duel_spec,
    select_primary_event,
)
from haguruma.sdk.causal_delay import CausalDelayGuard


def resolve_boss_attack_hit(
    *,
    p_state: int,
    p_is_iframe: bool,
    p_hp: float,
    p_stamina: float,
    p_max_stamina: float,
    parry_refund: float,
    b_state: int,
    b_cf: int,
    parryable: bool,
    in_reach: bool,
    damage: float,
) -> tuple[bool, int, float, float, int, int, DuelEventKind]:
    """Pure combat hit resolution shared by DuelArena.step() and formal Core A verification."""
    if not in_reach:
        return (False, p_state, p_hp, p_stamina, b_state, b_cf, DuelEventKind.NONE)
    if p_state == int(PlayerStateId.PARRY_ACTIVE) and parryable:
        return (
            True,
            int(PlayerStateId.IDLE),
            p_hp,
            min(p_max_stamina, p_stamina + parry_refund),
            int(BossStateId.STAGGER),
            0,
            DuelEventKind.PLAYER_PARRIED_BOSS,
        )
    if p_is_iframe:
        return (
            True,
            p_state,
            p_hp,
            p_stamina,
            b_state,
            b_cf,
            DuelEventKind.PLAYER_DODGED_BOSS,
        )
    return (
        True,
        int(PlayerStateId.HITSTUN),
        max(0.0, p_hp - damage),
        p_stamina,
        b_state,
        b_cf,
        DuelEventKind.BOSS_HIT_PLAYER,
    )


@dataclass(frozen=True)
class _PlayerSnapshot:
    frame: int
    x: float
    vx: float
    state: PlayerStateId
    state_frame: int
    hp_ratio: float
    projectile_count: int
    nearest_projectile_x: float
    last_event: DuelEventKind
    events: tuple[DuelEventKind, ...]
    boss_x: float
    boss_state: BossStateId
    boss_facing: int


@dataclass(frozen=True)
class _BossSnapshot:
    frame: int
    x: float
    vx: float
    facing: int
    state: BossStateId
    state_frame: int
    hp_ratio: float
    last_event: DuelEventKind
    events: tuple[DuelEventKind, ...]


class DuelArena:
    """Deterministic 60Hz 2D side-view duel simulator matching `duel_spec.json`."""

    def __init__(self, spec: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.spec = spec if spec is not None else load_duel_spec()
        self.delay_frames = int(self.spec["observation"]["delay_frames"])
        self._rng = random.Random(seed)
        self._delay_guard: CausalDelayGuard[_PlayerSnapshot] = CausalDelayGuard(
            delay_frames=self.delay_frames
        )
        self._player_delay_guard: CausalDelayGuard[_BossSnapshot] = CausalDelayGuard(
            delay_frames=self.delay_frames
        )
        self._active_windup_frames: int = 18
        self._active_lunge_scale: float = 1.0
        self.state: DuelState = self.reset(seed=seed)

    def _make_player_snapshot(self, st: DuelState) -> _PlayerSnapshot:
        p_max_hp = float(self.spec["player"]["max_hp"])
        active_projs = [pr for pr in st.projectiles if pr.active]
        if active_projs:
            nearest_x = min(active_projs, key=lambda pr: abs(pr.x - st.boss.x)).x
        else:
            nearest_x = st.player.x
        return _PlayerSnapshot(
            frame=st.frame,
            x=st.player.x,
            vx=st.player.vx,
            state=PlayerStateId(st.player.state),
            state_frame=st.player.state_frame,
            hp_ratio=st.player.hp / p_max_hp,
            projectile_count=len(active_projs),
            nearest_projectile_x=nearest_x,
            last_event=st.last_event,
            events=st.events,
            boss_x=st.boss.x,
            boss_state=BossStateId(st.boss.state),
            boss_facing=st.boss.facing,
        )

    def _make_boss_snapshot(self, st: DuelState) -> _BossSnapshot:
        b_max_hp = float(self.spec["boss"]["max_hp"])
        return _BossSnapshot(
            frame=st.frame,
            x=st.boss.x,
            vx=st.boss.vx,
            facing=st.boss.facing,
            state=BossStateId(st.boss.state),
            state_frame=st.boss.state_frame,
            hp_ratio=st.boss.hp / b_max_hp,
            last_event=st.last_event,
            events=st.events,
        )

    def reset(self, seed: int | None = None) -> DuelState:
        if seed is not None:
            self._rng = random.Random(seed)
        a = self.spec["arena"]
        p = self.spec["player"]
        b = self.spec["boss"]

        player = FighterState(
            x=float(a["player_spawn_x"]),
            vx=0.0,
            facing=1,
            hp=float(p["max_hp"]),
            stamina=float(p["max_stamina"]),
            state=int(PlayerStateId.IDLE),
            state_frame=0,
            cooldown=0,
            dodge_dir=0,
            consecutive_feints=0,
            hit_registered=False,
        )
        boss = FighterState(
            x=float(a["boss_spawn_x"]),
            vx=0.0,
            facing=-1,
            hp=float(b["max_hp"]),
            stamina=float(b["max_stamina"]),
            state=int(BossStateId.IDLE),
            state_frame=0,
            cooldown=0,
            dodge_dir=0,
            consecutive_feints=0,
            hit_registered=False,
        )
        self._active_windup_frames = int(b["attacks"]["slash"]["windup_frames"])
        self._active_lunge_scale = 1.0
        self.state = DuelState(
            frame=0,
            player=player,
            boss=boss,
            projectiles=(),
            last_event=DuelEventKind.NONE,
            events=(),
            done=False,
            winner="",
        )
        snap0 = self._make_player_snapshot(self.state)
        self._delay_guard.reset(snap0, initial_frame=0)
        bsnap0 = self._make_boss_snapshot(self.state)
        self._player_delay_guard.reset(bsnap0, initial_frame=0)
        return self.state

    def get_delayed_boss_observation(self) -> DelayedBossObservation:
        """Return strictly causal boss observation via Layer 2 CausalDelayGuard."""
        st = self.state
        b_max_hp = float(self.spec["boss"]["max_hp"])
        b_max_st = float(self.spec["boss"]["max_stamina"])
        obs_frame, snap = self._delay_guard.peek(current_frame=st.frame)
        nearest_dx = (snap.nearest_projectile_x - st.boss.x) if snap.projectile_count > 0 else 0.0
        return DelayedBossObservation(
            current_frame=st.frame,
            observed_player_frame=obs_frame,
            delay_frames=self.delay_frames,
            boss_x=st.boss.x,
            boss_vx=st.boss.vx,
            boss_facing=st.boss.facing,
            boss_hp_ratio=st.boss.hp / b_max_hp,
            boss_stamina_ratio=st.boss.stamina / b_max_st,
            boss_state=BossStateId(st.boss.state),
            boss_state_frame=st.boss.state_frame,
            boss_consecutive_feints=st.boss.consecutive_feints,
            delayed_player_x=snap.x,
            delayed_player_vx=snap.vx,
            delayed_player_state=snap.state,
            delayed_player_state_frame=snap.state_frame,
            delayed_player_hp_ratio=snap.hp_ratio,
            delayed_projectile_count=snap.projectile_count,
            delayed_nearest_projectile_dx=nearest_dx,
            delayed_last_event=snap.last_event,
            delayed_boss_x=snap.boss_x,
            delayed_boss_state=snap.boss_state,
            delayed_boss_facing=snap.boss_facing,
            delayed_events=snap.events,
        )

    def get_delayed_player_observation(self) -> DelayedPlayerObservation:
        """Return strictly causal player observation via Layer 2 CausalDelayGuard (delay_frames >= 9)."""
        st = self.state
        p_max_hp = float(self.spec["player"]["max_hp"])
        p_max_st = float(self.spec["player"]["max_stamina"])
        obs_frame, bsnap = self._player_delay_guard.peek(current_frame=st.frame)
        active_projs = sum(1 for pr in st.projectiles if pr.active)
        return DelayedPlayerObservation(
            current_frame=st.frame,
            observed_boss_frame=obs_frame,
            delay_frames=self.delay_frames,
            player_x=st.player.x,
            player_vx=st.player.vx,
            player_facing=st.player.facing,
            player_hp_ratio=st.player.hp / p_max_hp,
            player_stamina_ratio=st.player.stamina / p_max_st,
            player_state=PlayerStateId(st.player.state),
            player_state_frame=st.player.state_frame,
            player_cooldown=st.player.cooldown,
            active_projectile_count=active_projs,
            delayed_boss_x=bsnap.x,
            delayed_boss_vx=bsnap.vx,
            delayed_boss_facing=bsnap.facing,
            delayed_boss_state=bsnap.state,
            delayed_boss_state_frame=bsnap.state_frame,
            delayed_boss_hp_ratio=bsnap.hp_ratio,
            delayed_last_event=bsnap.last_event,
            delayed_events=bsnap.events,
        )

    def _is_player_iframe(self, p_state: int, p_sf: int) -> bool:
        d = self.spec["player"]["dodge"]
        return p_state == int(PlayerStateId.DODGE) and (
            int(d["iframe_start"]) <= p_sf <= int(d["iframe_end"])
        )

    def step(
        self,
        player_input: PlayerInput,
        boss_action: BossActionId | BossDecision,
        *,
        windup_delta_frames: int = 0,
        lunge_scale: float = 1.0,
    ) -> DuelState:
        if self.state.done:
            return self.state

        if isinstance(boss_action, BossDecision):
            act_in = boss_action.action
            w_delta = int(boss_action.windup_delta_frames)
            l_scale = float(boss_action.lunge_scale)
        else:
            act_in = boss_action
            w_delta = int(windup_delta_frames)
            l_scale = float(lunge_scale)

        a = self.spec["arena"]
        ps = self.spec["player"]
        bs = self.spec["boss"]
        atk = bs["attacks"]

        x_min = float(a["x_min"])
        x_max = float(a["x_max"])
        min_sep = float(a["min_separation"])
        max_frames = int(a["max_frames"])

        p = self.state.player
        b = self.state.boss
        events: list[DuelEventKind] = []

        px, pvx, p_fac, php, pst, p_st, p_sf, p_cd, p_ddir, p_hit = (
            p.x, p.vx, p.facing, p.hp, p.stamina, p.state, p.state_frame, p.cooldown, p.dodge_dir, p.hit_registered
        )
        bx, bvx, b_fac, bhp, bst, b_st, b_sf, b_cd, b_cf, b_hit = (
            b.x, b.vx, b.facing, b.hp, b.stamina, b.state, b.state_frame, b.cooldown, b.consecutive_feints, b.hit_registered
        )

        if p_st in (int(PlayerStateId.IDLE), int(PlayerStateId.MOVE)):
            pst = min(float(ps["max_stamina"]), pst + float(ps["stamina_regen_per_frame"]))
        if b_st in (int(BossStateId.IDLE), int(BossStateId.APPROACH)):
            bst = min(float(bs["max_stamina"]), bst + float(bs["stamina_regen_per_frame"]))

        p_cd = max(0, p_cd - 1)
        b_cd = max(0, b_cd - 1)

        if p_st in (int(PlayerStateId.IDLE), int(PlayerStateId.MOVE)):
            p_fac = 1 if bx >= px else -1
        if b_st in (int(BossStateId.IDLE), int(BossStateId.APPROACH)):
            b_fac = -1 if px <= bx else 1

        # --- 1. Player State Machine ---
        projs = list(self.state.projectiles)
        spawned_proj = False

        if p_st in (int(PlayerStateId.IDLE), int(PlayerStateId.MOVE)):
            pvx = 0.0
            p_hit = False
            if player_input.parry and pst >= float(ps["parry"]["stamina_cost"]):
                pst -= float(ps["parry"]["stamina_cost"])
                p_st = int(PlayerStateId.PARRY_STARTUP)
                p_sf = 0
            elif player_input.dodge and p_cd == 0 and pst >= float(ps["dodge"]["stamina_cost"]):
                pst -= float(ps["dodge"]["stamina_cost"])
                p_st = int(PlayerStateId.DODGE)
                p_sf = 0
                p_ddir = player_input.move_dir if player_input.move_dir != 0 else -p_fac
                p_cd = int(ps["dodge"]["cooldown_frames"]) + int(ps["dodge"]["duration_frames"])
            elif player_input.shoot and pst >= float(ps["ranged_shot"]["stamina_cost"]) and len(projs) < int(ps["ranged_shot"]["max_active_projectiles"]):
                pst -= float(ps["ranged_shot"]["stamina_cost"])
                p_st = int(PlayerStateId.SHOT_CAST)
                p_sf = 0
            elif player_input.melee and pst >= float(ps["melee_spin"]["stamina_cost"]):
                pst -= float(ps["melee_spin"]["stamina_cost"])
                p_st = int(PlayerStateId.MELEE_WINDUP)
                p_sf = 0
            elif player_input.move_dir != 0:
                p_st = int(PlayerStateId.MOVE)
                pvx = float(player_input.move_dir) * float(ps["move_speed"])
                p_sf += 1
            else:
                p_st = int(PlayerStateId.IDLE)
                p_sf = 0
        else:
            p_sf += 1
            pvx = 0.0
            if p_st == int(PlayerStateId.DODGE):
                pvx = float(p_ddir) * float(ps["dodge"]["speed"])
                if p_sf >= int(ps["dodge"]["duration_frames"]):
                    p_st, p_sf, pvx = int(PlayerStateId.IDLE), 0, 0.0
            elif p_st == int(PlayerStateId.PARRY_STARTUP):
                if p_sf >= int(ps["parry"]["startup_frames"]):
                    p_st, p_sf = int(PlayerStateId.PARRY_ACTIVE), 0
            elif p_st == int(PlayerStateId.PARRY_ACTIVE):
                if p_sf >= int(ps["parry"]["active_frames"]):
                    p_st, p_sf = int(PlayerStateId.PARRY_RECOVER), 0
            elif p_st == int(PlayerStateId.PARRY_RECOVER):
                if p_sf >= int(ps["parry"]["recover_frames"]):
                    p_st, p_sf = int(PlayerStateId.IDLE), 0
            elif p_st == int(PlayerStateId.MELEE_WINDUP):
                if p_sf >= int(ps["melee_spin"]["windup_frames"]):
                    p_st, p_sf, p_hit = int(PlayerStateId.MELEE_ACTIVE), 0, False
            elif p_st == int(PlayerStateId.MELEE_ACTIVE):
                if p_sf >= int(ps["melee_spin"]["active_frames"]):
                    p_st, p_sf = int(PlayerStateId.MELEE_RECOVER), 0
            elif p_st == int(PlayerStateId.MELEE_RECOVER):
                if p_sf >= int(ps["melee_spin"]["recover_frames"]):
                    p_st, p_sf = int(PlayerStateId.IDLE), 0
            elif p_st == int(PlayerStateId.SHOT_CAST):
                if p_sf >= int(ps["ranged_shot"]["cast_frames"]):
                    spawned_proj = True
                    p_st, p_sf = int(PlayerStateId.SHOT_RECOVER), 0
            elif p_st == int(PlayerStateId.SHOT_RECOVER):
                if p_sf >= int(ps["ranged_shot"]["recover_frames"]):
                    p_st, p_sf = int(PlayerStateId.IDLE), 0
            elif p_st == int(PlayerStateId.HITSTUN):
                if p_sf >= int(ps["hitstun_frames"]):
                    p_st, p_sf = int(PlayerStateId.IDLE), 0

        # --- 2. Boss State Machine (with hard feint cap & P1A-3 continuous modulation) ---
        max_feints = int(bs["max_consecutive_feints"])
        if b_st in (int(BossStateId.IDLE), int(BossStateId.APPROACH)):
            bvx = 0.0
            b_hit = False
            act = act_in
            if act == BossActionId.FEINT and b_cf >= max_feints:
                act = BossActionId.DELAY_SLASH

            if act == BossActionId.SLASH and bst >= float(atk["slash"]["stamina_cost"]):
                bst -= float(atk["slash"]["stamina_cost"])
                b_st, b_sf, b_cf = int(BossStateId.SLASH_WINDUP), 0, 0
                self._active_windup_frames = clamp_windup_frames(
                    int(atk["slash"]["windup_frames"]), w_delta, self.spec
                )
                self._active_lunge_scale = clamp_lunge_scale(l_scale, self.spec)
            elif act == BossActionId.DELAY_SLASH and bst >= float(atk["delay_slash"]["stamina_cost"]):
                bst -= float(atk["delay_slash"]["stamina_cost"])
                b_st, b_sf, b_cf = int(BossStateId.DELAY_WINDUP), 0, 0
                self._active_windup_frames = clamp_windup_frames(
                    int(atk["delay_slash"]["windup_frames"]), w_delta, self.spec
                )
                self._active_lunge_scale = clamp_lunge_scale(l_scale, self.spec)
            elif act == BossActionId.THRUST and bst >= float(atk["thrust"]["stamina_cost"]):
                bst -= float(atk["thrust"]["stamina_cost"])
                b_st, b_sf, b_cf = int(BossStateId.THRUST_WINDUP), 0, 0
                self._active_windup_frames = clamp_windup_frames(
                    int(atk["thrust"]["windup_frames"]), w_delta, self.spec
                )
                self._active_lunge_scale = clamp_lunge_scale(l_scale, self.spec)
            elif act == BossActionId.FEINT and bst >= float(atk["feint"]["stamina_cost"]):
                bst -= float(atk["feint"]["stamina_cost"])
                b_st, b_sf, b_cf = int(BossStateId.FEINT_WINDUP), 0, b_cf + 1
            elif act == BossActionId.STEP_CHASE and bst >= float(atk["step_chase"]["stamina_cost"]):
                bst -= float(atk["step_chase"]["stamina_cost"])
                b_st, b_sf = int(BossStateId.STEP_CHASE), 0
            elif act == BossActionId.APPROACH:
                b_st = int(BossStateId.APPROACH)
                bvx = float(b_fac) * float(bs["move_speed"])
                b_sf += 1
            elif act == BossActionId.RETREAT:
                b_st = int(BossStateId.APPROACH)
                bvx = -float(b_fac) * float(bs["move_speed"]) * 0.8
                b_sf += 1
            else:
                b_st, b_sf, bvx = int(BossStateId.IDLE), 0, 0.0
        else:
            b_sf += 1
            bvx = 0.0
            if b_st == int(BossStateId.SLASH_WINDUP):
                if b_sf >= self._active_windup_frames:
                    b_st, b_sf, b_hit = int(BossStateId.SLASH_ACTIVE), 0, False
            elif b_st == int(BossStateId.SLASH_ACTIVE):
                bvx = float(b_fac) * float(atk["slash"]["lunge_speed"]) * self._active_lunge_scale
                if b_sf >= int(atk["slash"]["active_frames"]):
                    if not b_hit:
                        events.append(DuelEventKind.BOSS_WHIFF)
                    b_st, b_sf, bvx = int(BossStateId.SLASH_RECOVER), 0, 0.0
            elif b_st == int(BossStateId.SLASH_RECOVER):
                if b_sf >= int(atk["slash"]["recover_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0
            elif b_st == int(BossStateId.DELAY_WINDUP):
                if b_sf >= self._active_windup_frames:
                    b_st, b_sf, b_hit = int(BossStateId.DELAY_ACTIVE), 0, False
            elif b_st == int(BossStateId.DELAY_ACTIVE):
                bvx = float(b_fac) * float(atk["delay_slash"]["lunge_speed"]) * self._active_lunge_scale
                if b_sf >= int(atk["delay_slash"]["active_frames"]):
                    if not b_hit:
                        events.append(DuelEventKind.BOSS_WHIFF)
                    b_st, b_sf, bvx = int(BossStateId.DELAY_RECOVER), 0, 0.0
            elif b_st == int(BossStateId.DELAY_RECOVER):
                if b_sf >= int(atk["delay_slash"]["recover_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0
            elif b_st == int(BossStateId.THRUST_WINDUP):
                if b_sf >= self._active_windup_frames:
                    b_st, b_sf, b_hit = int(BossStateId.THRUST_ACTIVE), 0, False
            elif b_st == int(BossStateId.THRUST_ACTIVE):
                bvx = float(b_fac) * float(atk["thrust"]["lunge_speed"]) * self._active_lunge_scale
                if b_sf >= int(atk["thrust"]["active_frames"]):
                    if not b_hit:
                        events.append(DuelEventKind.BOSS_WHIFF)
                    b_st, b_sf, bvx = int(BossStateId.THRUST_RECOVER), 0, 0.0
            elif b_st == int(BossStateId.THRUST_RECOVER):
                if b_sf >= int(atk["thrust"]["recover_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0
            elif b_st == int(BossStateId.FEINT_WINDUP):
                bvx = float(b_fac) * float(atk["feint"]["lunge_speed"])
                feint_mid = int(atk["feint"]["windup_frames"]) // 2
                if b_sf >= feint_mid and not b_hit and p_st in (
                    int(PlayerStateId.PARRY_STARTUP),
                    int(PlayerStateId.PARRY_ACTIVE),
                    int(PlayerStateId.PARRY_RECOVER),
                ):
                    events.append(DuelEventKind.BOSS_FEINT_BAITED_PARRY)
                    b_hit = True
                if b_sf >= int(atk["feint"]["windup_frames"]):
                    b_st, b_sf, bvx = int(BossStateId.FEINT_CANCEL), 0, 0.0
            elif b_st == int(BossStateId.FEINT_CANCEL):
                if not b_hit and p_st in (
                    int(PlayerStateId.PARRY_STARTUP),
                    int(PlayerStateId.PARRY_ACTIVE),
                    int(PlayerStateId.PARRY_RECOVER),
                ):
                    events.append(DuelEventKind.BOSS_FEINT_BAITED_PARRY)
                    b_hit = True
                if b_sf >= int(atk["feint"]["cancel_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0
            elif b_st == int(BossStateId.STEP_CHASE):
                bvx = float(b_fac) * float(atk["step_chase"]["speed"])
                if b_sf >= int(atk["step_chase"]["duration_frames"]):
                    b_st, b_sf, bvx = int(BossStateId.IDLE), 0, 0.0
            elif b_st == int(BossStateId.STAGGER):
                if b_sf >= int(bs["stagger_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0
            elif b_st == int(BossStateId.HITSTUN):
                if b_sf >= int(bs["hitstun_frames"]):
                    b_st, b_sf = int(BossStateId.IDLE), 0

        # --- 3. Integrate Positions & Enforce Arena Bounds / Non-Overlap ---
        px = max(x_min, min(x_max, px + pvx))
        bx = max(x_min, min(x_max, bx + bvx))

        if not self._is_player_iframe(p_st, p_sf):
            sep = bx - px
            if abs(sep) < min_sep:
                mid = 0.5 * (px + bx)
                sign = 1.0 if sep >= 0.0 else -1.0
                px = max(x_min, min(x_max, mid - 0.5 * min_sep * sign))
                bx = max(x_min, min(x_max, mid + 0.5 * min_sep * sign))

        # --- 4. Spawn & Advance Ranged Mini-Gear Projectiles ---
        if spawned_proj:
            rs = ps["ranged_shot"]
            projs.append(
                ProjectileState(
                    x=max(x_min, min(x_max, px + float(p_fac) * 0.55)),
                    vx=float(p_fac) * float(rs["projectile_speed"]),
                    ttl=int(rs["projectile_ttl_frames"]),
                    active=True,
                )
            )

        next_projs: list[ProjectileState] = []
        proj_r = float(ps["ranged_shot"]["projectile_radius"]) + float(bs["radius"])
        for pr in projs:
            if not pr.active or pr.ttl <= 0:
                continue
            nx = pr.x + pr.vx
            nttl = pr.ttl - 1
            if nx < x_min or nx > x_max:
                continue
            if abs(nx - bx) <= proj_r:
                base_dmg = float(ps["ranged_shot"]["base_damage"])
                if b_st == int(BossStateId.STAGGER):
                    dmg = base_dmg * float(ps["ranged_shot"]["stagger_crit_multiplier"])
                    bhp = max(0.0, bhp - dmg)
                    events.append(DuelEventKind.PLAYER_SHOT_CRIT_STAGGER)
                else:
                    bhp = max(0.0, bhp - base_dmg)
                    if b_st in (int(BossStateId.IDLE), int(BossStateId.APPROACH)):
                        b_st, b_sf, bvx = int(BossStateId.HITSTUN), 0, 0.0
                    events.append(DuelEventKind.PLAYER_SHOT_HIT_BOSS)
                continue
            if nttl > 0:
                next_projs.append(ProjectileState(x=nx, vx=pr.vx, ttl=nttl, active=True))

        # --- 5. Combat Hit Resolution ---
        active_boss_attack_key = {
            int(BossStateId.SLASH_ACTIVE): "slash",
            int(BossStateId.DELAY_ACTIVE): "delay_slash",
            int(BossStateId.THRUST_ACTIVE): "thrust",
        }.get(b_st)

        if active_boss_attack_key is not None and not b_hit:
            atk_cfg = atk[active_boss_attack_key]
            dx_boss_to_player = (px - bx) * float(b_fac)
            in_reach = -0.35 <= dx_boss_to_player <= float(atk_cfg["range"])
            hit_reg, new_p_st, new_php, new_pst, new_b_st, new_b_cf, hit_ev = resolve_boss_attack_hit(
                p_state=p_st,
                p_is_iframe=self._is_player_iframe(p_st, p_sf),
                p_hp=php,
                p_stamina=pst,
                p_max_stamina=float(ps["max_stamina"]),
                parry_refund=float(ps["parry"]["stamina_refund_on_success"]),
                b_state=b_st,
                b_cf=b_cf,
                parryable=bool(atk_cfg["parryable"]),
                in_reach=in_reach,
                damage=float(atk_cfg["damage"]),
            )
            if hit_reg:
                b_hit = True
                if hit_ev == DuelEventKind.PLAYER_PARRIED_BOSS:
                    b_st, b_sf, bvx, b_cf = new_b_st, 0, 0.0, new_b_cf
                    p_st, p_sf, pvx = new_p_st, 0, 0.0
                    pst = new_pst
                elif hit_ev == DuelEventKind.BOSS_HIT_PLAYER:
                    php = new_php
                    p_st, p_sf, pvx = new_p_st, 0, 0.0
                events.append(hit_ev)

        if p_st == int(PlayerStateId.MELEE_ACTIVE) and not p_hit:
            dx_p_to_b = (bx - px) * float(p_fac)
            if -0.3 <= dx_p_to_b <= float(ps["melee_spin"]["range"]):
                p_hit = True
                bhp = max(0.0, bhp - float(ps["melee_spin"]["damage"]))
                if b_st in (int(BossStateId.IDLE), int(BossStateId.APPROACH)):
                    b_st, b_sf, bvx = int(BossStateId.HITSTUN), 0, 0.0
                events.append(DuelEventKind.PLAYER_MELEE_HIT_BOSS)

        # --- 6. Win / Timeout Resolution ---
        next_frame = self.state.frame + 1
        done = False
        winner = ""
        if php <= 0.0 and bhp <= 0.0:
            done, winner = True, "draw"
        elif bhp <= 0.0:
            done, winner = True, "player"
        elif php <= 0.0:
            done, winner = True, "boss"
        elif next_frame >= max_frames:
            done = True
            if bhp / float(bs["max_hp"]) > php / float(ps["max_hp"]):
                winner = "boss"
            elif php / float(ps["max_hp"]) > bhp / float(bs["max_hp"]):
                winner = "player"
            else:
                winner = "draw"

        next_player = FighterState(
            x=px,
            vx=pvx,
            facing=p_fac,
            hp=php,
            stamina=pst,
            state=p_st,
            state_frame=p_sf,
            cooldown=p_cd,
            dodge_dir=p_ddir,
            consecutive_feints=0,
            hit_registered=p_hit,
        )
        next_boss = FighterState(
            x=bx,
            vx=bvx,
            facing=b_fac,
            hp=bhp,
            stamina=bst,
            state=b_st,
            state_frame=b_sf,
            cooldown=b_cd,
            dodge_dir=0,
            consecutive_feints=b_cf,
            hit_registered=b_hit,
        )
        events_tuple = tuple(events)
        self.state = DuelState(
            frame=next_frame,
            player=next_player,
            boss=next_boss,
            projectiles=tuple(next_projs),
            last_event=select_primary_event(events_tuple),
            events=events_tuple,
            done=done,
            winner=winner,
        )
        self._delay_guard.push(self.state.frame, self._make_player_snapshot(self.state))
        self._player_delay_guard.push(self.state.frame, self._make_boss_snapshot(self.state))
        return self.state


class ScriptedPlayerBot:
    """Fair scripted player bots: 4 existing styles + 4 unseen P1A-6 hold-out styles.

    Hidden `style` is NEVER exposed to the boss brain (INV-7).
    When `stochastic=True` (default), introduces deterministic seed-based symmetric jitter
    on reaction timing, spacing, and non-stationary phase transitions so multi-seed runs
    produce genuine variance while keeping ON vs OFF comparisons strictly fair under the
    same seed. Set `stochastic=False` for exact cross-language Python<->JS parity checks.
    """

    _CHAOS_BASE_PHASES: tuple[str, ...] = (
        "parry_greed",
        "rushdown_spin",
        "delay_sniper_parry",
        "kite_shooter",
        "crossup_dodge",
        "dodge_back_bias",
    )

    def __init__(
        self,
        style: str = "parry_greed",
        seed: int = 42,
        *,
        stochastic: bool = True,
    ) -> None:
        self.style = str(style)
        self.seed = int(seed)
        self.stochastic = bool(stochastic)
        self._rng = random.Random(self.seed)

        # Per-exchange symmetric jitter state (updated when boss changes state)
        self._last_boss_state: int = -1
        self._react_jitter: int = 0
        self._dist_jitter: float = 0.0
        self._stamina_jitter: float = 0.0
        self._next_shot_frame: int = 0

        if self.stochastic:
            self._ns_switch_1: int = 360 + self._rng.randint(-30, 30)
            self._ns_switch_2: int = 720 + self._rng.randint(-30, 30)
            phases = list(self._CHAOS_BASE_PHASES)
            self._rng.shuffle(phases)
            self._chaos_phases: tuple[str, ...] = tuple(phases)
            self._chaos_phase_len: int = self._rng.randint(180, 220)
            self._next_shot_frame = self._rng.randint(0, 4)
        else:
            self._ns_switch_1 = 360
            self._ns_switch_2 = 720
            self._chaos_phases = self._CHAOS_BASE_PHASES
            self._chaos_phase_len = 200
            self._next_shot_frame = 0

    def _refresh_exchange_jitter(self, boss_state: int, boss_state_frame: int) -> None:
        if not self.stochastic:
            return
        if boss_state != self._last_boss_state or boss_state_frame == 0:
            self._last_boss_state = boss_state
            self._react_jitter = self._rng.randint(-2, 2)
            self._dist_jitter = self._rng.uniform(-0.18, 0.18)
            self._stamina_jitter = self._rng.uniform(-2.0, 2.0)

    def _active_style(self, frame: int) -> str:
        if self.style == "non_stationary_switch":
            if frame < self._ns_switch_1:
                return "parry_greed"
            if frame < self._ns_switch_2:
                return "kite_shooter"
            return "dodge_back_bias"
        if self.style == "chaos_phase_switch":
            phase = (frame // self._chaos_phase_len) % len(self._chaos_phases)
            return self._chaos_phases[phase]
        return self.style

    def act(self, st: DuelState) -> PlayerInput:
        mode = self._active_style(st.frame)
        p = st.player
        b = st.boss
        self._refresh_exchange_jitter(b.state, b.state_frame)
        rj = self._react_jitter
        dj = self._dist_jitter
        sj = self._stamina_jitter

        dist = abs(b.x - p.x)
        to_boss = 1 if b.x >= p.x else -1

        # All bots punish boss STAGGER with ranged mini-gear shot (core mechanic!)
        if b.state == int(BossStateId.STAGGER) and p.stamina >= 14.0:
            return PlayerInput(move_dir=0, shoot=True)

        boss_winding_up = b.state in (
            int(BossStateId.SLASH_WINDUP),
            int(BossStateId.DELAY_WINDUP),
            int(BossStateId.THRUST_WINDUP),
            int(BossStateId.FEINT_WINDUP),
        )
        boss_recovering = b.state in (
            int(BossStateId.SLASH_RECOVER),
            int(BossStateId.DELAY_RECOVER),
            int(BossStateId.THRUST_RECOVER),
        )

        # --- Existing 4 styles ---
        if mode == "parry_greed":
            if boss_winding_up and dist <= 3.5 + dj and b.state_frame >= max(3, 7 + rj):
                return PlayerInput(move_dir=0, parry=True)
            if boss_recovering and dist <= 1.8 + dj:
                return PlayerInput(move_dir=0, melee=True)
            if dist > 2.2 + dj:
                return PlayerInput(move_dir=to_boss)
            if dist < 1.5 + dj and p.stamina >= 18.0 + sj:
                return PlayerInput(move_dir=0, melee=True)
            return PlayerInput(move_dir=0)

        if mode == "kite_shooter":
            if dist < 3.4 + dj:
                if boss_winding_up and p.cooldown == 0 and p.stamina >= 18.0 + sj:
                    return PlayerInput(move_dir=-to_boss, dodge=True)
                return PlayerInput(move_dir=-to_boss)
            if self.stochastic:
                if p.stamina >= 22.0 + sj and st.frame >= self._next_shot_frame:
                    self._next_shot_frame = st.frame + self._rng.randint(14, 18)
                    return PlayerInput(move_dir=0, shoot=True)
            else:
                if p.stamina >= 22.0 and (st.frame % 16 == 0):
                    return PlayerInput(move_dir=0, shoot=True)
            if dist > 6.5 + dj:
                return PlayerInput(move_dir=to_boss)
            return PlayerInput(move_dir=0)

        if mode == "dodge_back_bias":
            if boss_winding_up and dist <= 3.1 + dj and b.state_frame >= max(4, 10 + rj) and p.cooldown == 0:
                return PlayerInput(move_dir=-to_boss, dodge=True)
            if boss_recovering and dist <= 1.75 + dj:
                return PlayerInput(move_dir=0, melee=True)
            if boss_recovering and dist <= 4.5 + dj and p.stamina >= 20.0 + sj:
                return PlayerInput(move_dir=0, shoot=True)
            if dist > 2.35 + dj:
                return PlayerInput(move_dir=to_boss)
            return PlayerInput(move_dir=0)

        # --- P1A-6 Unseen Hold-out Bots (4 new styles) ---
        if mode == "crossup_dodge":
            # Forward dodge through boss windup to cross up behind the boss
            if boss_winding_up and dist <= 3.0 + dj and b.state_frame >= max(4, 8 + rj) and p.cooldown == 0 and p.stamina >= 18.0 + sj:
                return PlayerInput(move_dir=to_boss, dodge=True)
            if boss_recovering and dist <= 1.85 + dj:
                return PlayerInput(move_dir=0, melee=True)
            if dist > 2.0 + dj:
                return PlayerInput(move_dir=to_boss)
            if dist <= 1.55 + dj and p.stamina >= 22.0 + sj:
                return PlayerInput(move_dir=0, melee=True)
            return PlayerInput(move_dir=0)

        if mode == "delay_sniper_parry":
            # Dodges fast attacks, snipes long windup / DELAY_SLASH with a late parry
            if b.state == int(BossStateId.DELAY_WINDUP) and dist <= 3.2 + dj and b.state_frame >= max(16, 22 + rj):
                return PlayerInput(move_dir=0, parry=True)
            if boss_winding_up and b.state != int(BossStateId.DELAY_WINDUP):
                if b.state_frame >= max(14, 18 + rj) and dist <= 3.2 + dj:
                    return PlayerInput(move_dir=0, parry=True)
                if dist <= 3.1 + dj and b.state_frame >= max(5, 9 + rj) and p.cooldown == 0 and p.stamina >= 18.0 + sj:
                    return PlayerInput(move_dir=-to_boss, dodge=True)
            if boss_recovering and dist <= 1.8 + dj:
                return PlayerInput(move_dir=0, melee=True)
            if boss_recovering and dist <= 4.2 + dj and p.stamina >= 20.0 + sj:
                return PlayerInput(move_dir=0, shoot=True)
            if dist > 2.3 + dj:
                return PlayerInput(move_dir=to_boss)
            return PlayerInput(move_dir=0)

        if mode == "rushdown_spin":
            # Relentless close-range melee_spin infighter
            if b.state == int(BossStateId.DELAY_WINDUP) and dist <= 2.2 + dj and b.state_frame >= max(3, 6 + rj) and p.cooldown == 0 and p.stamina >= 28.0 + sj:
                return PlayerInput(move_dir=to_boss, dodge=True)
            if dist <= 1.65 + dj and p.stamina >= 12.0 + sj:
                return PlayerInput(move_dir=0, melee=True)
            if dist > 1.50 + dj:
                return PlayerInput(move_dir=to_boss)
            return PlayerInput(move_dir=0)

        # Fallback: dodge_back_bias
        if boss_winding_up and dist <= 3.1 + dj and b.state_frame >= max(4, 10 + rj) and p.cooldown == 0:
            return PlayerInput(move_dir=-to_boss, dodge=True)
        if dist > 2.35 + dj:
            return PlayerInput(move_dir=to_boss)
        return PlayerInput(move_dir=0)
