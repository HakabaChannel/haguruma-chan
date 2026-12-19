"""P1-A Acceptance & Regression Test Suite for M8.3 Adaptive Duel Boss.

Verifies:
- P0-1..P0-5 regression invariants (causal delay zero future leak, world-coord Exafference,
  t-d time alignment, parry_greed win & parry reduction).
- P1A-3 continuous action parameter modulation in DuelArena & Core C formal model check.
- P1A-4 permanent W_prior soul anchor persistence past 90F, gen+1 evolution under adversity,
  and bit-exact sleep_reset().
- P1A-5 Python <-> JavaScript cross-language exact parity (Node.js).
- P1A-6 unseen hold-out bots (G9) and discovered 26-bit soul diversity (G10).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from haguruma.game_env.contracts import (
    BossActionId,
    BossDecision,
    BossStateId,
    DuelEventKind,
    PlayerInput,
    clamp_lunge_scale,
    clamp_windup_frames,
    load_duel_spec,
)
from haguruma.game_env.duel_arena import DuelArena, ScriptedPlayerBot
from haguruma.game_env.tactical_adapter import (
    AdaptiveBossBrain,
    DuelArenaAdapter,
    TacticalExafference,
    export_boss_soul_packet,
    import_boss_soul_packet,
)
from check_python_js_parity import verify_python_js_parity
from verify_duel_core_model import run_all_model_checks


class TestP1AAdaptiveBossIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_duel_spec()

    def test_p0_causal_delay_zero_future_leak_and_world_exafference(self) -> None:
        """INV-1: Delayed observation never leaks future frames; boss self-motion never triggers Exafference."""
        arena = DuelArena(spec=self.spec, seed=11)
        delay = int(self.spec["observation"]["delay_frames"])
        self.assertGreaterEqual(delay, 9)

        # Two worlds identical until frame 20, diverge at frame 20
        arena_a = DuelArena(spec=self.spec, seed=11)
        arena_b = DuelArena(spec=self.spec, seed=11)
        for f in range(20):
            arena_a.step(PlayerInput(move_dir=1), BossActionId.APPROACH)
            arena_b.step(PlayerInput(move_dir=1), BossActionId.APPROACH)
        for k in range(delay):
            arena_a.step(PlayerInput(move_dir=1), BossActionId.IDLE)
            arena_b.step(PlayerInput(move_dir=-1, dodge=True), BossActionId.IDLE)
            obs_a = arena_a.get_delayed_boss_observation()
            obs_b = arena_b.get_delayed_boss_observation()
            self.assertEqual(obs_a.delayed_player_x, obs_b.delayed_player_x)
            self.assertEqual(obs_a.delayed_player_state, obs_b.delayed_player_state)

        # World-coord Exafference: stationary player, moving boss -> zero surprise spike
        exaff = TacticalExafference(delay_frames=delay)
        arena_c = DuelArena(spec=self.spec, seed=42)
        for _ in range(30):
            arena_c.step(PlayerInput(move_dir=0), BossActionId.STEP_CHASE)
            obs = arena_c.get_delayed_boss_observation()
            pred = [obs.delayed_player_x / 12.0, 0.0, 0.0, 0.0]
            res = exaff.step(pred, obs.to_feature_vector(), obs=obs)
        self.assertLess(res["ema_surprise_z"], 0.25)

    def test_p1a_3_continuous_param_modulation_in_arena_and_formal_check(self) -> None:
        """P1A-3: Continuous windup_delta_frames & lunge_scale clamp safely and affect DuelArena physics."""
        self.assertEqual(clamp_windup_frames(18, -20, self.spec), 14)
        self.assertEqual(clamp_windup_frames(14, -4, self.spec), 10)
        self.assertEqual(clamp_windup_frames(32, 14, self.spec), 42)
        self.assertAlmostEqual(clamp_lunge_scale(0.1, self.spec), 0.75)
        self.assertAlmostEqual(clamp_lunge_scale(9.9, self.spec), 1.35)

        # Verify DuelArena actually applies windup_delta_frames
        arena_fast = DuelArena(spec=self.spec, seed=11)
        arena_slow = DuelArena(spec=self.spec, seed=11)
        arena_fast.step(PlayerInput(), BossActionId.SLASH, windup_delta_frames=-4, lunge_scale=1.35)
        arena_slow.step(PlayerInput(), BossActionId.SLASH, windup_delta_frames=+10, lunge_scale=0.75)
        fast_windup_frames = 0
        while arena_fast.state.boss.state == BossStateId.SLASH_WINDUP:
            arena_fast.step(PlayerInput(), BossActionId.IDLE)
            fast_windup_frames += 1
        slow_windup_frames = 0
        while arena_slow.state.boss.state == BossStateId.SLASH_WINDUP:
            arena_slow.step(PlayerInput(), BossActionId.IDLE)
            slow_windup_frames += 1
        self.assertEqual(fast_windup_frames, 14)
        self.assertEqual(slow_windup_frames, 28)

        # Verify formal Core A + Core B + Core C model check passes with zero counterexamples
        mc = run_all_model_checks()
        self.assertTrue(mc["all_passed"])
        core_names = {r["core_name"] for r in mc["results"]}
        self.assertIn("CoreC_ContinuousModulationBounds", core_names)

    def test_p1a_4_soul_anchor_persistence_evolution_and_sleep_reset(self) -> None:
        """P1A-4: Loaded soul persists past 90F without expiry, evolves to gen+1 under adversity,
        and sleep_reset() zeroes W_fast strictly and restores the loaded soul bit-exactly."""
        seed_code = [0] * 64
        seed_code[14] = 1
        seed_code[36] = 1
        pkt = export_boss_soul_packet(
            seed_code, order_flag=1, gain_bit=1, origin_tag="boss_adaptive_duelist", generation=4
        )["packet"]

        arena = DuelArena(spec=self.spec, seed=11)
        brain = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=11)
        brain.load_boss_soul(pkt)
        brain.reset(arena.get_delayed_boss_observation())
        init_m = brain.core.m_star_26bit

        # Favorable 150F stretch (past old 90F expiry): soul anchor must persist intact
        for _ in range(150):
            obs = arena.get_delayed_boss_observation()
            dec = brain.decide(obs)
            arena.step(PlayerInput(), dec)
        self.assertEqual(brain.core.m_star_26bit, init_m)
        self.assertEqual(brain.core.current_generation(), 4)

        # Adversity against delay_sniper_parry: soul must mutate and export gen+1 (5)
        arena_e = DuelArena(spec=self.spec, seed=22)
        brain_e = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=22)
        brain_e.load_boss_soul(pkt)
        brain_e.reset(arena_e.get_delayed_boss_observation())
        bot = ScriptedPlayerBot(style="delay_sniper_parry", seed=22)
        for _ in range(900):
            if arena_e.state.done:
                break
            dec = brain_e.decide(arena_e.get_delayed_boss_observation())
            arena_e.step(bot.act(arena_e.state), dec)
        evolved = brain_e.export_current_boss_soul()
        self.assertNotEqual(int(evolved["m_star_26bit"]), init_m)
        self.assertEqual(int(evolved["generation"]), 5)
        # Round-trip CRC-4 check on evolved soul
        decoded = import_boss_soul_packet(evolved["packet"])
        self.assertEqual(int(decoded["generation"]), 5)

        # sleep_reset() strictly zeroes W_fast and restores loaded soul bit-exactly
        brain_e.sleep_reset()
        self.assertTrue(all(v == 0.0 for row in brain_e.core.w_fast for v in row))
        self.assertEqual(brain_e.core.m_star_26bit, init_m)
        self.assertEqual(brain_e.core.current_generation(), 4)

    def test_s2_r1_thin_layer3_adapter_contract(self) -> None:
        """S2-R1: Layer 3 DuelArenaAdapter is strictly thin (scalar reward, linear param map,
        no feedback_flags, no private core._* access, no dead exaff/smc on AdaptiveBossBrain)."""
        adapter = DuelArenaAdapter(self.spec)
        self.assertFalse(hasattr(adapter, "extract_reward_and_feedback"))
        self.assertFalse(hasattr(adapter, "LONG_WINDUP_MASK"))
        self.assertEqual(adapter.map_params((-1.0, -1.0)), (-4, 0.75))
        self.assertEqual(adapter.map_params((1.0, 1.0)), (14, 1.35))
        w0, l0 = adapter.map_params((0.0, 0.0))
        self.assertEqual(w0, 0)
        self.assertAlmostEqual(l0, 1.0, places=6)

        brain = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=11)
        self.assertFalse(hasattr(brain, "exaff"))
        self.assertFalse(hasattr(brain, "smc"))

        src = (ROOT / "src" / "haguruma" / "game_env" / "tactical_adapter.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "core"
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "self"
                ):
                    self.fail(f"Private core attribute access forbidden: self.core.{node.attr}")

    def test_p1a_5_python_js_parity(self) -> None:
        """P1A-5 / S2-R3: Python and Node.js (M8_3_adaptive_boss_arena.html) match frame-by-frame including think_ticks."""
        res = verify_python_js_parity()
        self.assertTrue(res["all_matched"], f"Parity mismatches: {res['mismatches']}")
        self.assertGreaterEqual(res["cases_checked"], 6)
        for d in res["details"]:
            self.assertTrue(
                d.get("think_ticks_matched", False),
                f"think_ticks mismatch on {d['style']}(seed={d['seed']})",
            )

    def test_p1a_6_holdout_unseen_bots_g9_and_soul_diversity_g10(self) -> None:
        """P1A-6: Unseen hold-out bots beat baseline (G9) & >=3 distinct 26-bit gears discovered (G10)."""
        unseen = ("crossup_dodge", "delay_sniper_parry", "rushdown_spin", "chaos_phase_switch")
        existing = ("dodge_back_bias", "parry_greed", "kite_shooter", "non_stationary_switch")
        seeds = (11, 22, 33)

        def eval_group(styles: tuple[str, ...], adaptive: bool) -> tuple[float, float, set[int]]:
            wins, margins = 0, []
            gears: set[int] = set()
            for st_name in styles:
                for sd in seeds:
                    arena = DuelArena(spec=self.spec, seed=sd)
                    brain = AdaptiveBossBrain(spec=self.spec, adaptive=adaptive, seed=sd)
                    bot = ScriptedPlayerBot(style=st_name, seed=sd)
                    brain.reset(arena.get_delayed_boss_observation())
                    for _ in range(1800):
                        if arena.state.done:
                            break
                        dec = brain.decide(arena.get_delayed_boss_observation())
                        arena.step(bot.act(arena.state), dec)
                    wins += int(arena.state.winner == "boss")
                    margins.append(arena.state.boss.hp - arena.state.player.hp)
                    if adaptive and any(v != 0 for v in brain.core.gear_code):
                        gears.add(brain.core.m_star_26bit)
            return wins / (len(styles) * len(seeds)), sum(margins) / len(margins), gears

        off_wr, off_mg, _ = eval_group(unseen, adaptive=False)
        on_wr, on_mg, g_unseen = eval_group(unseen, adaptive=True)
        _, _, g_existing = eval_group(existing, adaptive=True)

        self.assertGreater(on_wr, off_wr)
        self.assertGreater(on_mg, off_mg + 10.0)
        self.assertGreaterEqual(len(g_unseen | g_existing), 3)

    def test_s3_r1_multi_seed_bot_variance_and_deterministic_parity_mode(self) -> None:
        """S3-R1: Multi-seed stochastic bots produce genuine non-zero variance across seeds
        while remaining seed-reproducible and keeping stochastic=False strictly deterministic."""
        all_styles = (
            "dodge_back_bias",
            "parry_greed",
            "kite_shooter",
            "non_stationary_switch",
            "crossup_dodge",
            "delay_sniper_parry",
            "rushdown_spin",
            "chaos_phase_switch",
        )
        seeds = (11, 22, 33, 44, 55)

        def run_once(style: str, seed: int, stochastic: bool) -> float:
            arena = DuelArena(spec=self.spec, seed=seed)
            brain = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=seed)
            bot = ScriptedPlayerBot(style=style, seed=seed, stochastic=stochastic)
            brain.reset(arena.get_delayed_boss_observation())
            for _ in range(1200):
                if arena.state.done:
                    break
                dec = brain.decide(arena.get_delayed_boss_observation())
                arena.step(bot.act(arena.state), dec)
            return float(arena.state.boss.hp - arena.state.player.hp)

        styles_with_variance = 0
        for style in all_styles:
            margins = [run_once(style, sd, stochastic=True) for sd in seeds]
            if min(margins) != max(margins):
                styles_with_variance += 1

        self.assertGreaterEqual(
            styles_with_variance,
            len(all_styles) // 2,
            f"Expected >= {len(all_styles) // 2} styles with non-zero seed variance, got {styles_with_variance}",
        )

        # Same seed with stochastic=True must be bit-reproducible
        m_a = run_once("parry_greed", 22, stochastic=True)
        m_b = run_once("parry_greed", 22, stochastic=True)
        self.assertEqual(m_a, m_b)

        # stochastic=False must remain seed-invariant for Python<->JS parity
        p_a = run_once("parry_greed", 11, stochastic=False)
        p_b = run_once("parry_greed", 55, stochastic=False)
        self.assertEqual(p_a, p_b)

    def test_s3_r2_multi_round_non_stationary_readaptation(self) -> None:
        """S3-R2: 3-round sequential match carrying brain online memory across arena resets
        re-switches gears after round transitions and beats non-adaptive baseline."""
        from eval_adaptive_boss import eval_multi_round_non_stationary

        seeds = (11, 22, 33)
        off_mr = eval_multi_round_non_stationary(self.spec, adaptive=False, seeds=seeds)
        on_mr = eval_multi_round_non_stationary(self.spec, adaptive=True, seeds=seeds)

        self.assertGreater(
            on_mr["round_gear_switches"],
            0,
            "Adaptive boss failed to re-switch gears after round transitions",
        )
        self.assertTrue(
            on_mr["overall_win_rate"] > off_mr["overall_win_rate"]
            or on_mr["overall_mean_hp_margin"] > off_mr["overall_mean_hp_margin"],
            f"Multi-round adaptive ON ({on_mr['overall_win_rate']:.2f}, margin={on_mr['overall_mean_hp_margin']}) "
            f"did not beat OFF ({off_mr['overall_win_rate']:.2f}, margin={off_mr['overall_mean_hp_margin']})",
        )


if __name__ == "__main__":
    unittest.main()
