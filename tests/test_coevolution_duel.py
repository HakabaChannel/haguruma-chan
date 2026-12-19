"""B1-B4 Co-Evolution Duel Test Suite (`AdaptivePlayerBrain` vs `AdaptiveBossBrain`).

Verifies:
- B1: Player-side `CausalDelayGuard(delay_frames >= 9)` strictly prevents future frame leakage.
- B2: Thin Layer 3 `HagurumaPlayerAdapter` + `AdaptivePlayerBrain` (linear param mapping,
      40-bit soul packet round-trip, `sleep_reset()` strict zeroing of `W_fast`).
- B4: 3-round co-evolution duel (carrying over both brains' online memory without reset)
      discovers non-zero 26-bit gears on BOTH sides, triggers cross-round gear switching,
      meets combined CPU budget `<= 0.5 ms/step`, and passes 360F Python<->JS exact parity.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from check_python_js_parity import verify_python_js_parity
from haguruma.game_env.contracts import (
    BossActionId,
    PlayerActionId,
    PlayerInput,
    load_duel_spec,
)
from haguruma.game_env.duel_arena import DuelArena
from haguruma.game_env.tactical_adapter import (
    AdaptiveBossBrain,
    AdaptivePlayerBrain,
    HagurumaPlayerAdapter,
    import_boss_soul_packet,
)


class TestCoevolutionDuel(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_duel_spec()

    def test_b1_player_causal_delay_zero_future_leak(self) -> None:
        """B1: Haguruma-chan AI observation strictly enforces delay_frames >= 9 with zero future leak."""
        delay = int(self.spec["observation"]["delay_frames"])
        self.assertGreaterEqual(delay, 9)

        arena_a = DuelArena(spec=self.spec, seed=17)
        arena_b = DuelArena(spec=self.spec, seed=17)
        for _ in range(20):
            arena_a.step(PlayerInput(move_dir=1), BossActionId.APPROACH)
            arena_b.step(PlayerInput(move_dir=1), BossActionId.APPROACH)

        # Diverge boss action at frame 20; for the next `delay` frames, delayed boss state must stay identical
        for _ in range(delay):
            arena_a.step(PlayerInput(move_dir=0), BossActionId.SLASH)
            arena_b.step(PlayerInput(move_dir=0), BossActionId.STEP_CHASE)
            obs_a = arena_a.get_delayed_player_observation()
            obs_b = arena_b.get_delayed_player_observation()
            self.assertGreaterEqual(obs_a.delay_frames, 9)
            self.assertLessEqual(obs_a.observed_boss_frame, obs_a.current_frame - delay)
            self.assertEqual(obs_a.delayed_boss_x, obs_b.delayed_boss_x)
            self.assertEqual(obs_a.delayed_boss_vx, obs_b.delayed_boss_vx)
            self.assertEqual(obs_a.delayed_boss_state, obs_b.delayed_boss_state)

        # After `delay` frames have elapsed, the divergence becomes visible
        arena_a.step(PlayerInput(move_dir=0), BossActionId.IDLE)
        arena_b.step(PlayerInput(move_dir=0), BossActionId.IDLE)
        obs_a_after = arena_a.get_delayed_player_observation()
        obs_b_after = arena_b.get_delayed_player_observation()
        self.assertNotEqual(obs_a_after.delayed_boss_state, obs_b_after.delayed_boss_state)

    def test_b2_player_adapter_linear_params_and_soul_roundtrip(self) -> None:
        """B2: Linear param_vec mapping, 40-bit player soul export/load, and strict sleep_reset()."""
        adapter = HagurumaPlayerAdapter(self.spec)
        self.assertEqual(adapter.map_params((0.0, 0.0)), (0.0, 0.0))
        sp_pos, ag_pos = adapter.map_params((1.0, 1.0))
        sp_neg, ag_neg = adapter.map_params((-1.0, -1.0))
        self.assertAlmostEqual(sp_pos, -sp_neg, places=6)
        self.assertAlmostEqual(ag_pos, -ag_neg, places=6)
        self.assertGreater(sp_pos, 0.0)
        self.assertGreater(ag_pos, 0.0)

        arena = DuelArena(spec=self.spec, seed=29)
        p_brain = AdaptivePlayerBrain(spec=self.spec, adaptive=True, seed=29)
        b_brain = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=29)
        p_brain.reset(arena.get_delayed_player_observation())
        b_brain.reset(arena.get_delayed_boss_observation())

        for _ in range(420):
            if arena.state.done:
                break
            p_dec = p_brain.decide(arena.get_delayed_player_observation())
            b_dec = b_brain.decide(arena.get_delayed_boss_observation())
            self.assertIsInstance(p_dec.action, PlayerActionId)
            arena.step(p_dec.player_input, b_dec)

        pkt = p_brain.export_current_player_soul()
        decoded = import_boss_soul_packet(pkt["packet"])
        self.assertEqual(int(decoded["origin_id"]), 38)
        self.assertEqual(decoded["boss_origin_name"], "player_adaptive_haguruma")

        p_brain2 = AdaptivePlayerBrain(spec=self.spec, adaptive=True, seed=99)
        p_brain2.load_player_soul(pkt["packet"])
        self.assertEqual(p_brain2.core.m_star_26bit, p_brain.core.m_star_26bit)
        p_brain2.sleep_reset()
        self.assertTrue(all(v == 0.0 for row in p_brain2.core.w_fast for v in row))
        self.assertEqual(p_brain2.core.m_star_26bit, p_brain.core.m_star_26bit)

    def test_b4_three_round_coevolution_and_cpu_budget(self) -> None:
        """B4: 3-round co-evolution duel discovers non-zero gears on both sides, switches across rounds,
        and stays within <= 0.5 ms/step combined CPU budget."""
        arena = DuelArena(spec=self.spec, seed=77)
        p_brain = AdaptivePlayerBrain(spec=self.spec, adaptive=True, seed=77)
        b_brain = AdaptiveBossBrain(spec=self.spec, adaptive=True, seed=77)
        p_brain.reset(arena.get_delayed_player_observation())
        b_brain.reset(arena.get_delayed_boss_observation())

        p_gears_seen: set[int] = set()
        b_gears_seen: set[int] = set()
        p_switches = 0
        b_switches = 0
        prev_pm = p_brain.core.m_star_26bit
        prev_bm = b_brain.core.m_star_26bit

        total_steps = 0
        t_start = time.perf_counter()
        for r_idx in range(3):
            if r_idx > 0:
                # Reset only arena; keep both brains' online memory for cross-round co-evolution
                arena.reset(seed=77 + r_idx * 100)
            for _ in range(1200):
                if arena.state.done:
                    break
                p_dec = p_brain.decide(arena.get_delayed_player_observation())
                b_dec = b_brain.decide(arena.get_delayed_boss_observation())
                if p_dec.m_star_26bit != prev_pm:
                    p_switches += 1
                    prev_pm = p_dec.m_star_26bit
                if b_dec.m_star_26bit != prev_bm:
                    b_switches += 1
                    prev_bm = b_dec.m_star_26bit
                if any(v != 0 for v in p_dec.gear_code):
                    p_gears_seen.add(p_dec.m_star_26bit)
                if any(v != 0 for v in b_dec.gear_code):
                    b_gears_seen.add(b_dec.m_star_26bit)
                arena.step(p_dec.player_input, b_dec)
                total_steps += 1
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ms_per_step = elapsed_ms / max(1, total_steps)

        self.assertGreater(len(p_gears_seen), 0, "Player AI must discover at least one non-zero 26-bit gear")
        self.assertGreater(len(b_gears_seen), 0, "Boss AI must discover at least one non-zero 26-bit gear")
        self.assertGreaterEqual(p_switches, 1, "Player AI must perform gear switching during co-evolution")
        self.assertGreaterEqual(b_switches, 1, "Boss AI must perform gear switching during co-evolution")
        self.assertLessEqual(
            ms_per_step,
            0.5,
            f"Combined player+boss CPU inference exceeded 0.5 ms/step budget: {ms_per_step:.4f} ms/step",
        )

    def test_b4_coevolution_python_js_parity(self) -> None:
        """B4: 360F AdaptivePlayerBrain vs AdaptiveBossBrain matches 100% bit-exact between Python and JS."""
        res = verify_python_js_parity(cases=[("adaptive_player_vs_boss", 77, 360)])
        self.assertTrue(res["all_matched"], f"Co-evolution parity mismatch: {res['mismatches']}")
        self.assertEqual(res["cases_checked"], 1)
        detail = res["details"][0]
        self.assertTrue(detail["think_ticks_matched"])
        self.assertTrue(detail["py_player_soul"].startswith("H2A-"))
        self.assertEqual(detail["py_player_soul"], detail["js_player_soul"])
        self.assertEqual(detail["py_soul"], detail["js_soul"])


if __name__ == "__main__":
    unittest.main()
