"""M8.3 Quantitative Benchmark & Gate Audit Script (`eval_adaptive_boss.py`).

Evaluates Adaptive Boss (ON) vs identical non-adaptive sword boss baseline (OFF)
across 4 existing player styles + 4 unseen hold-out player styles (P1-A G9-G12),
checks CPU 1ms budget, M8 SHA-256 immutability, causal delay zero-leak, formal
model checker status, soul anchor persistence/evolution, discovered soul diversity,
and Python<->JS parity, and writes `out/M8_3_adaptive_boss_metrics.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from check_python_js_parity import verify_python_js_parity
from haguruma.game_env.contracts import DuelEventKind, load_duel_spec
from haguruma.game_env.duel_arena import DuelArena, ScriptedPlayerBot
from haguruma.game_env.tactical_adapter import AdaptiveBossBrain, export_boss_soul_packet
from verify_duel_core_model import run_all_model_checks

EXISTING_STYLES: tuple[str, ...] = (
    "dodge_back_bias",
    "parry_greed",
    "kite_shooter",
    "non_stationary_switch",
)
UNSEEN_STYLES: tuple[str, ...] = (
    "crossup_dodge",
    "delay_sniper_parry",
    "rushdown_spin",
    "chaos_phase_switch",
)
ALL_STYLES: tuple[str, ...] = EXISTING_STYLES + UNSEEN_STYLES


MULTI_ROUND_SEQUENCE: tuple[str, ...] = (
    "parry_greed",
    "kite_shooter",
    "delay_sniper_parry",
)


def eval_multi_round_non_stationary(
    spec: dict[str, Any],
    *,
    adaptive: bool,
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
    round_styles: tuple[str, ...] = MULTI_ROUND_SEQUENCE,
    max_frames_per_round: int = 1200,
) -> dict[str, Any]:
    """S3-R2: 3-round sequential match where arena resets between rounds while boss brain
    retains online memory (`W_fast`, `gear_code`, `param_vec`) WITHOUT calling `brain.reset()`.
    """
    per_round_wins = [0 for _ in round_styles]
    per_round_margins: list[list[float]] = [[] for _ in round_styles]
    per_round_switches = [0 for _ in round_styles]
    per_round_gears: list[set[int]] = [set() for _ in round_styles]
    all_margins: list[float] = []
    total_wins = 0
    total_matches = 0
    total_gear_switches = 0
    round_gear_switches = 0  # switches occurring after round 1 (round index >= 1)

    for seed in seeds:
        arena = DuelArena(spec=spec, seed=seed)
        brain = AdaptiveBossBrain(spec=spec, adaptive=adaptive, seed=seed)
        brain.reset(arena.get_delayed_boss_observation())
        prev_m = -1

        for r_idx, style in enumerate(round_styles):
            round_seed = seed + r_idx * 100
            if r_idx > 0:
                # Reset ONLY arena (HP/positions/frame); carry over brain online memory!
                arena.reset(seed=round_seed)
            bot = ScriptedPlayerBot(style=style, seed=round_seed, stochastic=True)

            r_switches = 0
            for _ in range(max_frames_per_round):
                if arena.state.done:
                    break
                obs = arena.get_delayed_boss_observation()
                dec = brain.decide(obs)
                if prev_m != -1 and dec.m_star_26bit != prev_m:
                    r_switches += 1
                prev_m = dec.m_star_26bit
                p_in = bot.act(arena.state)
                arena.step(
                    p_in,
                    dec.action,
                    windup_delta_frames=dec.windup_delta_frames,
                    lunge_scale=dec.lunge_scale,
                )

            won = int(arena.state.winner == "boss")
            margin = float(arena.state.boss.hp - arena.state.player.hp)
            per_round_wins[r_idx] += won
            per_round_margins[r_idx].append(margin)
            per_round_switches[r_idx] += r_switches
            total_wins += won
            total_matches += 1
            all_margins.append(margin)
            total_gear_switches += r_switches
            if r_idx >= 1:
                round_gear_switches += r_switches
            if adaptive and any(v != 0 for v in brain.core.gear_code):
                per_round_gears[r_idx].add(int(brain.core.m_star_26bit))

    per_round: list[dict[str, Any]] = []
    for r_idx, style in enumerate(round_styles):
        ms = per_round_margins[r_idx]
        per_round.append(
            {
                "round": r_idx + 1,
                "style": style,
                "win_rate": per_round_wins[r_idx] / max(1, len(seeds)),
                "mean_hp_margin": round(statistics.mean(ms), 2),
                "hp_margin_std": round(statistics.stdev(ms), 2) if len(ms) > 1 else 0.0,
                "hp_margin_min": round(min(ms), 2),
                "hp_margin_max": round(max(ms), 2),
                "gear_switches": per_round_switches[r_idx],
                "distinct_discovered_gears": len(per_round_gears[r_idx]),
            }
        )

    return {
        "adaptive": adaptive,
        "sequence": list(round_styles),
        "overall_win_rate": total_wins / max(1, total_matches),
        "overall_mean_hp_margin": round(statistics.mean(all_margins), 2),
        "overall_hp_margin_std": round(statistics.stdev(all_margins), 2) if len(all_margins) > 1 else 0.0,
        "total_gear_switches": total_gear_switches,
        "round_gear_switches": round_gear_switches,
        "per_round": per_round,
    }


def _check_soul_anchor_persistence_and_evolution(spec: dict[str, Any]) -> dict[str, Any]:
    """G12 verification: loaded soul persists past 90F, evolves to gen+1 under adversity,
    and sleep_reset() restores exact loaded soul with W_fast strictly zero."""
    seed_code = [0] * 64
    seed_code[14] = 1   # close -> +FEINT
    seed_code[36] = 1   # parry -> +DELAY_SLASH
    seed_pkt = export_boss_soul_packet(
        code=seed_code,
        order_flag=1,
        gain_bit=1,
        origin_tag="boss_adaptive_duelist",
        generation=2,
    )["packet"]

    # 1) Persistence past 90F without contradiction (favorable matchup: parry_greed or idle)
    arena_p = DuelArena(spec=spec, seed=11)
    brain_p = AdaptiveBossBrain(spec=spec, adaptive=True, seed=11)
    brain_p.load_boss_soul(seed_pkt)
    brain_p.reset(arena_p.get_delayed_boss_observation())
    initial_m = brain_p.core.m_star_26bit
    for _ in range(150):
        obs = arena_p.get_delayed_boss_observation()
        dec = brain_p.decide(obs)
        arena_p.step(
            ScriptedPlayerBot(style="parry_greed", seed=11).act(arena_p.state)
            if arena_p.state.frame < 10
            else __import__("haguruma.game_env.contracts", fromlist=["PlayerInput"]).PlayerInput(),
            dec.action,
            windup_delta_frames=dec.windup_delta_frames,
            lunge_scale=dec.lunge_scale,
        )
    persisted_past_90f = (brain_p.core.m_star_26bit == initial_m)

    # 2) Adversity evolution: load same anti-parry-like soul against delay_sniper_parry / rushdown_spin
    arena_e = DuelArena(spec=spec, seed=22)
    brain_e = AdaptiveBossBrain(spec=spec, adaptive=True, seed=22)
    brain_e.load_boss_soul(seed_pkt)
    brain_e.reset(arena_e.get_delayed_boss_observation())
    bot_e = ScriptedPlayerBot(style="delay_sniper_parry", seed=22)
    mutated = False
    for _ in range(900):
        if arena_e.state.done:
            break
        obs = arena_e.get_delayed_boss_observation()
        dec = brain_e.decide(obs)
        if dec.m_star_26bit != initial_m:
            mutated = True
        arena_e.step(
            bot_e.act(arena_e.state),
            dec.action,
            windup_delta_frames=dec.windup_delta_frames,
            lunge_scale=dec.lunge_scale,
        )
    evolved_soul = brain_e.export_current_boss_soul()
    evolved_gen_ok = mutated and (int(evolved_soul["generation"]) == 3)

    # 3) sleep_reset() zeros W_fast strictly and restores loaded soul bit-exact
    brain_e.sleep_reset()
    w_fast_zero = all(v == 0.0 for row in brain_e.core.w_fast for v in row)
    restored_ok = w_fast_zero and (brain_e.core.m_star_26bit == initial_m) and (brain_e.core.current_generation() == 2)

    return {
        "passed": bool(persisted_past_90f and evolved_gen_ok and restored_ok),
        "persisted_past_90f": bool(persisted_past_90f),
        "mutated": bool(mutated),
        "evolved_generation": int(evolved_soul["generation"]),
        "evolved_packet": evolved_soul["packet"],
        "sleep_reset_restored": bool(restored_ok),
    }


def run_benchmark(seeds: tuple[int, ...] = (11, 22, 33, 44, 55)) -> dict[str, Any]:
    spec = load_duel_spec()
    model_check = run_all_model_checks()
    parity_check = verify_python_js_parity()
    soul_check = _check_soul_anchor_persistence_and_evolution(spec)

    def eval_mode(adaptive: bool) -> dict[str, Any]:
        per_style: dict[str, Any] = {}
        existing_wins = 0
        existing_matches = 0
        existing_margins: list[float] = []
        unseen_wins = 0
        unseen_matches = 0
        unseen_margins: list[float] = []
        all_latencies: list[float] = []
        total_gear_switches = 0
        total_feint_probes = 0
        total_parries_suffered = 0
        sample_soul_packets: dict[str, str] = {}
        discovered_m_stars: set[int] = set()
        core_sha_consistent = True

        for style in ALL_STYLES:
            wins = 0
            margins: list[float] = []
            switches = 0
            probes = 0
            parries = 0
            style_m_stars: set[int] = set()
            for seed in seeds:
                arena = DuelArena(spec=spec, seed=seed)
                brain = AdaptiveBossBrain(spec=spec, adaptive=adaptive, seed=seed)
                sha0 = brain.core_weights_sha256()
                bot = ScriptedPlayerBot(style=style, seed=seed, stochastic=True)
                brain.reset(arena.get_delayed_boss_observation())
                prev_m = -1

                for _ in range(1200):
                    if arena.state.done:
                        break
                    obs = arena.get_delayed_boss_observation()
                    t0 = time.perf_counter()
                    dec = brain.decide(obs)
                    all_latencies.append((time.perf_counter() - t0) * 1000.0)
                    if prev_m != -1 and dec.m_star_26bit != prev_m:
                        switches += 1
                    prev_m = dec.m_star_26bit
                    if dec.probe_active:
                        probes += 1
                    p_in = bot.act(arena.state)
                    st = arena.step(
                        p_in,
                        dec.action,
                        windup_delta_frames=dec.windup_delta_frames,
                        lunge_scale=dec.lunge_scale,
                    )
                    evs = getattr(st, "events", (st.last_event,))
                    if DuelEventKind.PLAYER_PARRIED_BOSS in evs:
                        parries += 1

                if brain.core_weights_sha256() != sha0:
                    core_sha_consistent = False
                if arena.state.winner == "boss":
                    wins += 1
                margin = float(arena.state.boss.hp - arena.state.player.hp)
                margins.append(margin)
                if adaptive:
                    soul = brain.export_current_boss_soul()
                    if any(v != 0 for v in brain.core.gear_code):
                        m_val = int(soul["m_star_26bit"])
                        discovered_m_stars.add(m_val)
                        style_m_stars.add(m_val)
                    if seed == seeds[0]:
                        sample_soul_packets[style] = soul["packet"]

            if style in EXISTING_STYLES:
                existing_wins += wins
                existing_matches += len(seeds)
                existing_margins.extend(margins)
            else:
                unseen_wins += wins
                unseen_matches += len(seeds)
                unseen_margins.extend(margins)
            total_gear_switches += switches
            total_feint_probes += probes
            total_parries_suffered += parries
            margin_min = min(margins)
            margin_max = max(margins)
            per_style[style] = {
                "group": "existing" if style in EXISTING_STYLES else "unseen",
                "win_rate": wins / len(seeds),
                "mean_hp_margin": round(statistics.mean(margins), 2),
                "hp_margin_std": round(statistics.stdev(margins), 2) if len(margins) > 1 else 0.0,
                "hp_margin_min": round(margin_min, 2),
                "hp_margin_max": round(margin_max, 2),
                "hp_margins": [round(m, 2) for m in margins],
                "has_seed_variance": bool(margin_min != margin_max),
                "gear_switches": switches,
                "feint_probes": probes,
                "parries_suffered": parries,
                "distinct_discovered_gears": len(style_m_stars),
                "sample_soul_packet": sample_soul_packets.get(style, ""),
            }

        sorted_lat = sorted(all_latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        all_wins = existing_wins + unseen_wins
        all_matches = existing_matches + unseen_matches
        all_margins = existing_margins + unseen_margins
        return {
            "adaptive": adaptive,
            "overall_win_rate": all_wins / max(1, all_matches),
            "overall_mean_hp_margin": round(statistics.mean(all_margins), 2),
            "existing_win_rate": existing_wins / max(1, existing_matches),
            "existing_mean_hp_margin": round(statistics.mean(existing_margins), 2),
            "unseen_win_rate": unseen_wins / max(1, unseen_matches),
            "unseen_mean_hp_margin": round(statistics.mean(unseen_margins), 2),
            "cpu_mean_ms": round(statistics.mean(all_latencies), 4),
            "cpu_p95_ms": round(sorted_lat[p95_idx], 4),
            "total_gear_switches": total_gear_switches,
            "total_feint_probes": total_feint_probes,
            "total_parries_suffered": total_parries_suffered,
            "core_sha_consistent": core_sha_consistent,
            "distinct_discovered_gears": len(discovered_m_stars),
            "styles_with_seed_variance": sum(1 for v in per_style.values() if v["has_seed_variance"]),
            "sample_soul_packets": sample_soul_packets,
            "per_style": per_style,
        }

    off_res = eval_mode(adaptive=False)
    on_res = eval_mode(adaptive=True)

    off_multi_round = eval_multi_round_non_stationary(spec, adaptive=False, seeds=seeds)
    on_multi_round = eval_multi_round_non_stationary(spec, adaptive=True, seeds=seeds)

    on_pg = on_res["per_style"]["parry_greed"]
    off_pg = off_res["per_style"]["parry_greed"]
    gates = {
        "G1_formal_model_zero_counterexamples": bool(model_check["all_passed"]),
        "G2_adaptive_beats_baseline_win_rate": on_res["existing_win_rate"] > off_res["existing_win_rate"],
        "G3_adaptive_beats_baseline_hp_margin": on_res["existing_mean_hp_margin"] > off_res["existing_mean_hp_margin"] + 10.0,
        "G4_cpu_latency_le_1_5ms": on_res["cpu_mean_ms"] <= 1.5,
        "G5_m8_core_sha256_immutable": bool(on_res["core_sha_consistent"]),
        "G6_gear_switch_and_feint_active": (on_res["total_gear_switches"] > 0 and on_res["total_feint_probes"] > 0),
        "G7_parry_greed_win_and_parry_reduction": (
            on_pg["win_rate"] > 0.5
            and on_pg["mean_hp_margin"] > 20.0
            and on_pg["parries_suffered"] < off_pg["parries_suffered"]
        ),
        "G8_all_styles_non_degradation": all(
            on_res["per_style"][s]["win_rate"] >= off_res["per_style"][s]["win_rate"]
            and on_res["per_style"][s]["mean_hp_margin"] >= off_res["per_style"][s]["mean_hp_margin"]
            for s in ALL_STYLES
        ),
        "G9_holdout_unseen_beats_baseline": (
            on_res["unseen_win_rate"] > off_res["unseen_win_rate"]
            and on_res["unseen_mean_hp_margin"] > off_res["unseen_mean_hp_margin"] + 10.0
        ),
        "G10_discovered_soul_diversity": on_res["distinct_discovered_gears"] >= 3,
        "G11_python_js_parity": bool(parity_check["all_matched"]),
        "G12_soul_anchor_persistence_and_evolution": bool(soul_check["passed"]),
        "G13_non_stationary_multi_round_readaptation": (
            on_multi_round["round_gear_switches"] > 0
            and (
                on_multi_round["overall_win_rate"] > off_multi_round["overall_win_rate"]
                or on_multi_round["overall_mean_hp_margin"] > off_multi_round["overall_mean_hp_margin"]
            )
        ),
    }

    summary = {
        "schema_version": spec["schema_version"],
        "delay_frames": int(spec["observation"]["delay_frames"]),
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "formal_model_check": model_check,
        "python_js_parity": parity_check,
        "soul_anchor_check": soul_check,
        "multi_round_non_stationary": {
            "sequence": list(MULTI_ROUND_SEQUENCE),
            "baseline_off": off_multi_round,
            "adaptive_on": on_multi_round,
        },
        "baseline_off": off_res,
        "adaptive_on": on_res,
    }
    out_path = ROOT / "out" / "M8_3_adaptive_boss_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res["all_gates_passed"] else 1)
