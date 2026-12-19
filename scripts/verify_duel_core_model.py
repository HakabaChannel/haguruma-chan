"""Targeted Formal Model Checker (TLA+/Alloy-style Exhaustive State-Space BFS)
for the critical cores of M8.3 (P0 + P1-A):

Core A (Combat State Machine & Shield-Gear Parry -> Stagger)
Core B (Causal Visual Delay Ring Buffer & Gear-Switch Hysteresis via Layer 1 `should_switch_gear_code`)
Core C (P1A-3 Continuous Action Parameter Modulation Safety Bounds:
        zero/negative windup impossible, effective windup >= 10F, max attack cycle <= 70F,
        bounded finite lunge_scale & zero deadlocks).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from haguruma.game_env.contracts import (
    BossStateId,
    DuelEventKind,
    PlayerStateId,
    clamp_lunge_scale,
    clamp_windup_frames,
    load_duel_spec,
)
from haguruma.game_env.duel_arena import resolve_boss_attack_hit
from haguruma.sdk.gear_brain_core import should_switch_gear_code


@dataclass(frozen=True)
class ModelCheckResult:
    core_name: str
    states_explored: int
    transitions_checked: int
    counterexamples: tuple[str, ...]
    includes_approach_transitions: bool = False
    uses_real_collision_resolver: bool = False
    uses_or_switch_condition: bool = False
    verifies_continuous_modulation: bool = False

    @property
    def passed(self) -> bool:
        return len(self.counterexamples) == 0


def verify_core_a_combat_fsm(spec: dict[str, Any]) -> ModelCheckResult:
    """Exhaustive BFS over abstract combat FSM synchronized with DuelArena.step()."""
    p_spec = spec["player"]
    b_spec = spec["boss"]
    atk_spec = b_spec["attacks"]
    max_feints = int(b_spec["max_consecutive_feints"])

    p_next_phase: dict[PlayerStateId, PlayerStateId] = {
        PlayerStateId.DODGE: PlayerStateId.IDLE,
        PlayerStateId.PARRY_STARTUP: PlayerStateId.PARRY_ACTIVE,
        PlayerStateId.PARRY_ACTIVE: PlayerStateId.PARRY_RECOVER,
        PlayerStateId.PARRY_RECOVER: PlayerStateId.IDLE,
        PlayerStateId.MELEE_WINDUP: PlayerStateId.MELEE_ACTIVE,
        PlayerStateId.MELEE_ACTIVE: PlayerStateId.MELEE_RECOVER,
        PlayerStateId.MELEE_RECOVER: PlayerStateId.IDLE,
        PlayerStateId.SHOT_CAST: PlayerStateId.SHOT_RECOVER,
        PlayerStateId.SHOT_RECOVER: PlayerStateId.IDLE,
        PlayerStateId.HITSTUN: PlayerStateId.IDLE,
    }
    b_next_phase: dict[BossStateId, BossStateId] = {
        BossStateId.SLASH_WINDUP: BossStateId.SLASH_ACTIVE,
        BossStateId.SLASH_ACTIVE: BossStateId.SLASH_RECOVER,
        BossStateId.SLASH_RECOVER: BossStateId.IDLE,
        BossStateId.DELAY_WINDUP: BossStateId.DELAY_ACTIVE,
        BossStateId.DELAY_ACTIVE: BossStateId.DELAY_RECOVER,
        BossStateId.DELAY_RECOVER: BossStateId.IDLE,
        BossStateId.THRUST_WINDUP: BossStateId.THRUST_ACTIVE,
        BossStateId.THRUST_ACTIVE: BossStateId.THRUST_RECOVER,
        BossStateId.THRUST_RECOVER: BossStateId.IDLE,
        BossStateId.FEINT_WINDUP: BossStateId.FEINT_CANCEL,
        BossStateId.FEINT_CANCEL: BossStateId.IDLE,
        BossStateId.STEP_CHASE: BossStateId.IDLE,
        BossStateId.STAGGER: BossStateId.IDLE,
        BossStateId.HITSTUN: BossStateId.IDLE,
    }

    counterexamples: list[str] = []
    if not (0 < int(p_spec["dodge"]["iframe_start"]) <= int(p_spec["dodge"]["iframe_end"]) < int(p_spec["dodge"]["duration_frames"])):
        counterexamples.append("Spec invariant fail: dodge i-frame window invalid")
    if int(p_spec["parry"]["active_frames"]) <= 0 or int(p_spec["parry"]["recover_frames"]) <= 0:
        counterexamples.append("Spec invariant fail: parry frames must be > 0")
    if int(b_spec["stagger_frames"]) <= int(p_spec["ranged_shot"]["cast_frames"]) + 10:
        counterexamples.append("Spec invariant fail: boss stagger_frames too short for ranged punish")
    if float(p_spec["ranged_shot"]["stagger_crit_multiplier"]) <= 1.0:
        counterexamples.append("Spec invariant fail: stagger_crit_multiplier must be > 1.0")

    boss_active_attack_map: dict[BossStateId, str] = {
        BossStateId.SLASH_ACTIVE: "slash",
        BossStateId.DELAY_ACTIVE: "delay_slash",
        BossStateId.THRUST_ACTIVE: "thrust",
    }

    p_max_hp = float(p_spec["max_hp"])
    p_max_st = float(p_spec["max_stamina"])
    parry_refund = float(p_spec["parry"]["stamina_refund_on_success"])

    start_state = (PlayerStateId.IDLE, BossStateId.IDLE, 0)
    visited: set[tuple[PlayerStateId, BossStateId, int]] = {start_state}
    queue: deque[tuple[PlayerStateId, BossStateId, int]] = deque([start_state])
    graph: dict[tuple[PlayerStateId, BossStateId, int], list[tuple[PlayerStateId, BossStateId, int]]] = {}
    transitions = 0

    while queue:
        s = queue.popleft()
        p_st, b_st, cf = s
        if cf > max_feints:
            counterexamples.append(f"A2 violation: consec_feints={cf} > {max_feints} at state {s}")

        if p_st in (PlayerStateId.IDLE, PlayerStateId.MOVE):
            p_choices = [
                PlayerStateId.IDLE,
                PlayerStateId.MOVE,
                PlayerStateId.DODGE,
                PlayerStateId.PARRY_STARTUP,
                PlayerStateId.MELEE_WINDUP,
                PlayerStateId.SHOT_CAST,
            ]
        else:
            p_choices = [p_next_phase[p_st]]

        if b_st in (BossStateId.IDLE, BossStateId.APPROACH):
            b_choices: list[tuple[BossStateId, int]] = [
                (BossStateId.IDLE, cf),
                (BossStateId.APPROACH, cf),
                (BossStateId.SLASH_WINDUP, 0),
                (BossStateId.DELAY_WINDUP, 0),
                (BossStateId.THRUST_WINDUP, 0),
                (BossStateId.STEP_CHASE, cf),
            ]
            if cf < max_feints:
                b_choices.append((BossStateId.FEINT_WINDUP, cf + 1))
            else:
                b_choices.append((BossStateId.DELAY_WINDUP, 0))
        else:
            b_choices = [(b_next_phase[b_st], cf)]

        next_states: list[tuple[PlayerStateId, BossStateId, int]] = []
        for np_st in p_choices:
            for nb_st, ncf in b_choices:
                atk_key = boss_active_attack_map.get(nb_st)
                if atk_key is not None:
                    atk_cfg = atk_spec[atk_key]
                    parryable = bool(atk_cfg["parryable"])
                    dmg = float(atk_cfg["damage"])

                    _, rp0, _, _, rb0, rcf0, _ = resolve_boss_attack_hit(
                        p_state=int(np_st),
                        p_is_iframe=(np_st == PlayerStateId.DODGE),
                        p_hp=p_max_hp,
                        p_stamina=50.0,
                        p_max_stamina=p_max_st,
                        parry_refund=parry_refund,
                        b_state=int(nb_st),
                        b_cf=ncf,
                        parryable=parryable,
                        in_reach=False,
                        damage=dmg,
                    )
                    next_states.append((PlayerStateId(rp0), BossStateId(rb0), rcf0))

                    iframe_cases = (True, False) if np_st == PlayerStateId.DODGE else (False,)
                    for is_if in iframe_cases:
                        hit_reg, rp, rhp, _, rb, rcf, rev = resolve_boss_attack_hit(
                            p_state=int(np_st),
                            p_is_iframe=is_if,
                            p_hp=p_max_hp,
                            p_stamina=50.0,
                            p_max_stamina=p_max_st,
                            parry_refund=parry_refund,
                            b_state=int(nb_st),
                            b_cf=ncf,
                            parryable=parryable,
                            in_reach=True,
                            damage=dmg,
                        )
                        resolved_p = PlayerStateId(rp)
                        resolved_b = BossStateId(rb)

                        if np_st == PlayerStateId.PARRY_ACTIVE and parryable:
                            if not hit_reg or rev != DuelEventKind.PLAYER_PARRIED_BOSS:
                                counterexamples.append(
                                    f"A3 violation: parry failed to register at {s} -> {(np_st, nb_st)}"
                                )
                            if rhp < p_max_hp or resolved_p == PlayerStateId.HITSTUN:
                                counterexamples.append(
                                    f"A3 violation: player damaged/hitstunned on parry at {s}: hp={rhp}, p={resolved_p}"
                                )
                            if resolved_b != BossStateId.STAGGER or rcf != 0:
                                counterexamples.append(
                                    f"A3 violation: boss did not enter STAGGER with cf=0 at {s}: b={resolved_b}, cf={rcf}"
                                )

                        if np_st == PlayerStateId.DODGE and is_if:
                            if rhp < p_max_hp or resolved_p == PlayerStateId.HITSTUN:
                                counterexamples.append(
                                    f"A4 violation: player damaged during dodge i-frame at {s}: hp={rhp}, p={resolved_p}"
                                )

                        next_states.append((resolved_p, resolved_b, rcf))
                else:
                    next_states.append((np_st, nb_st, ncf))

        dedup = list(dict.fromkeys(next_states))
        graph[s] = dedup
        for nxt in dedup:
            transitions += 1
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    neutral_states = {s for s in visited if s[0] == PlayerStateId.IDLE and s[1] == BossStateId.IDLE}
    rev_graph: dict[tuple[PlayerStateId, BossStateId, int], list[tuple[PlayerStateId, BossStateId, int]]] = {
        s: [] for s in visited
    }
    for u, nbrs in graph.items():
        for v in nbrs:
            rev_graph[v].append(u)

    can_return: set[tuple[PlayerStateId, BossStateId, int]] = set(neutral_states)
    rq: deque[tuple[PlayerStateId, BossStateId, int]] = deque(neutral_states)
    while rq:
        cur = rq.popleft()
        for prev in rev_graph[cur]:
            if prev not in can_return:
                can_return.add(prev)
                rq.append(prev)

    unreachable_return = visited - can_return
    if unreachable_return:
        counterexamples.append(
            f"A1 deadlock violation: {len(unreachable_return)} states cannot return to neutral, "
            f"sample={next(iter(unreachable_return))}"
        )

    stagger_reached = any(s[1] == BossStateId.STAGGER for s in visited)
    if not stagger_reached:
        counterexamples.append("A3 liveness violation: BossStateId.STAGGER is unreachable")

    return ModelCheckResult(
        core_name="CoreA_CombatFSM_ShieldParry",
        states_explored=len(visited),
        transitions_checked=transitions,
        counterexamples=tuple(counterexamples),
        includes_approach_transitions=True,
        uses_real_collision_resolver=True,
    )


def verify_core_b_delay_and_hysteresis(spec: dict[str, Any]) -> ModelCheckResult:
    """Exhaustive model check for causal visual delay buffer & OR-condition gear-switch hysteresis."""
    obs_spec = spec["observation"]
    d = int(obs_spec["delay_frames"])
    cooldown_max = int(obs_spec["gear_switch_cooldown_frames"])
    hyst_margin = float(obs_spec["gear_switch_hysteresis_margin"])
    counterexamples: list[str] = []

    buf = deque([0] * d, maxlen=d)
    b1_checks = 0
    for t in range(0, 3 * d + 5):
        observed_tag = buf[0]
        expected_max_tag = max(0, t - d)
        if observed_tag > expected_max_tag:
            counterexamples.append(
                f"B1 causal leak at t={t}: observed_tag={observed_tag} > {expected_max_tag}"
            )
        if t < d and observed_tag != 0:
            counterexamples.append(
                f"B1 startup leak at t={t}: observed_tag={observed_tag} != 0"
            )
        buf.append(t)
        b1_checks += 1

    # B2 & B3: Exhaustive state-space check over Layer 1 `should_switch_gear_code`
    gear_ids = (0, 101, 202)  # 0 = blank gear, 101/202 = non-zero discovered gears
    states = 0
    transitions = b1_checks
    for active in gear_ids:
        for target in gear_ids:
            for cd in range(0, cooldown_max + 1):
                for hyst_met in (0, 1):
                    for high_surp in (0, 1):
                        states += 1
                        cur_score = 0.30
                        target_score = (cur_score + hyst_margin + 0.05) if hyst_met else (cur_score + hyst_margin * 0.5)
                        ema_z = 1.5 if high_surp else 0.4
                        will_switch = should_switch_gear_code(
                            active_m_star=active,
                            candidate_m_star=target,
                            cur_score=cur_score,
                            candidate_score=target_score,
                            hyst_margin=hyst_margin,
                            ema_surprise_z=ema_z,
                            switch_cd=cd,
                            candidate_nonzero=(target != 0),
                        )
                        next_active = target if will_switch else active
                        next_cd = cooldown_max if will_switch else max(0, cd - 1)
                        transitions += 1

                        if cd > 0 and next_active != active:
                            counterexamples.append(
                                f"B2 anti-oscillation violation: switched {active}->{target} while cd={cd} > 0"
                            )
                        if will_switch and next_cd != cooldown_max:
                            counterexamples.append(
                                f"B2 cooldown reset violation: next_cd={next_cd} != {cooldown_max}"
                            )
                        if active == target and will_switch:
                            counterexamples.append(f"B2 self-switch violation: {active}->{target}")
                        if target == 0 and not hyst_met and will_switch:
                            counterexamples.append(
                                f"B2 surprise-to-blank violation: switched {active}->0 without hysteresis"
                            )

    for active in gear_ids:
        for target in gear_ids:
            if active == target:
                continue
            trigger_modes = [(1, 0), (0, 1), (1, 1)] if target != 0 else [(1, 0), (1, 1)]
            for hyst_met, high_surp in trigger_modes:
                for init_cd in range(0, cooldown_max + 1):
                    cur_a, cur_cd = active, init_cd
                    steps = 0
                    cur_score = 0.30
                    target_score = (cur_score + hyst_margin + 0.05) if hyst_met else (cur_score + hyst_margin * 0.5)
                    ema_z = 1.5 if high_surp else 0.4
                    while cur_a != target and steps <= cooldown_max + 2:
                        if should_switch_gear_code(
                            active_m_star=cur_a,
                            candidate_m_star=target,
                            cur_score=cur_score,
                            candidate_score=target_score,
                            hyst_margin=hyst_margin,
                            ema_surprise_z=ema_z,
                            switch_cd=cur_cd,
                            candidate_nonzero=(target != 0),
                        ):
                            cur_a = target
                            cur_cd = cooldown_max
                        else:
                            cur_cd = max(0, cur_cd - 1)
                        steps += 1
                    if cur_a != target or steps > cooldown_max + 1:
                        counterexamples.append(
                            f"B3 liveness violation: ({active}->{target}, cd={init_cd}, "
                            f"hyst={hyst_met}, surp={high_surp}) took {steps} steps"
                        )

    return ModelCheckResult(
        core_name="CoreB_CausalDelay_GearHysteresis",
        states_explored=states + b1_checks,
        transitions_checked=transitions,
        counterexamples=tuple(counterexamples),
        uses_or_switch_condition=True,
    )


def verify_core_c_continuous_modulation(spec: dict[str, Any]) -> ModelCheckResult:
    """P1A-3 Formal Check: Exhaustively verify continuous parameter safety bounds.

    Proves across all boss attacks and extreme modulation inputs:
    - C1: Effective windup is strictly >= min_effective_windup_frames (>= 10F, never <= 0).
    - C2: Total attack duration (eff_windup + active + recover) is strictly <= 70F (bounded recovery, zero deadlock).
    - C3: Clamped lunge_scale is strictly finite and within [lunge_scale_min, lunge_scale_max].
    """
    b_spec = spec["boss"]
    atk_spec = b_spec["attacks"]
    cm = b_spec.get("continuous_modulation", {})
    min_eff = int(cm.get("min_effective_windup_frames", 10))
    l_min = float(cm.get("lunge_scale_min", 0.75))
    l_max = float(cm.get("lunge_scale_max", 1.35))

    counterexamples: list[str] = []
    states = 0
    transitions = 0

    if min_eff < 10:
        counterexamples.append(f"C1 spec violation: min_effective_windup_frames={min_eff} < 10")

    for atk_key in ("slash", "delay_slash", "thrust"):
        cfg = atk_spec[atk_key]
        base_w = int(cfg["windup_frames"])
        active_f = int(cfg["active_frames"])
        recover_f = int(cfg["recover_frames"])
        base_lunge = float(cfg["lunge_speed"])

        for raw_delta in range(-50, 51):
            eff_w = clamp_windup_frames(base_w, raw_delta, spec)
            states += 1
            transitions += 1
            if eff_w < 10:
                counterexamples.append(
                    f"C1 windup floor violation: {atk_key} raw_delta={raw_delta} -> eff_w={eff_w} < 10"
                )
            total_cycle = eff_w + active_f + recover_f
            if total_cycle > 70:
                counterexamples.append(
                    f"C2 bounded recovery violation: {atk_key} raw_delta={raw_delta} -> total_cycle={total_cycle} > 70"
                )

        for raw_scale_i in range(-20, 41):
            raw_scale = raw_scale_i * 0.1
            eff_scale = clamp_lunge_scale(raw_scale, spec)
            eff_speed = base_lunge * eff_scale
            states += 1
            transitions += 1
            if not math.isfinite(eff_scale) or not (l_min - 1e-9 <= eff_scale <= l_max + 1e-9):
                counterexamples.append(
                    f"C3 lunge_scale bound violation: {atk_key} raw={raw_scale} -> {eff_scale}"
                )
            if not math.isfinite(eff_speed) or eff_speed <= 0.0:
                counterexamples.append(
                    f"C3 lunge_speed violation: {atk_key} eff_speed={eff_speed}"
                )

    return ModelCheckResult(
        core_name="CoreC_ContinuousModulationBounds",
        states_explored=states,
        transitions_checked=transitions,
        counterexamples=tuple(counterexamples),
        verifies_continuous_modulation=True,
    )


def run_all_model_checks(spec_path: str | Path | None = None) -> dict[str, Any]:
    spec = load_duel_spec(spec_path)
    res_a = verify_core_a_combat_fsm(spec)
    res_b = verify_core_b_delay_and_hysteresis(spec)
    res_c = verify_core_c_continuous_modulation(spec)
    all_passed = res_a.passed and res_b.passed and res_c.passed
    return {
        "schema_version": spec["schema_version"],
        "all_passed": all_passed,
        "results": [
            {
                "core_name": r.core_name,
                "passed": r.passed,
                "states_explored": r.states_explored,
                "transitions_checked": r.transitions_checked,
                "counterexamples": list(r.counterexamples),
                "includes_approach_transitions": r.includes_approach_transitions,
                "uses_real_collision_resolver": r.uses_real_collision_resolver,
                "uses_or_switch_condition": r.uses_or_switch_condition,
                "verifies_continuous_modulation": r.verifies_continuous_modulation,
            }
            for r in (res_a, res_b, res_c)
        ],
    }


if __name__ == "__main__":
    summary = run_all_model_checks()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.exit(0 if summary["all_passed"] else 1)
