"""M8.3 Adaptive Duel Boss — LOCKED Pre-Implementation Acceptance & Property-Based Tests.

CONTRACT RULE:
  This test suite is frozen BEFORE implementing `duel_arena.py` and `tactical_adapter.py`.
  Do NOT relax assertions, thresholds, or invariants during implementation.
"""

from __future__ import annotations

import hashlib
import random
import statistics
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from haguruma.agent.embodied_adapt import (
    BaseExafferenceAdapter,
    BaseSMCObserver,
    CROCKFORD_ALPHABET,
    unpack_gear_packet_v1,
)
from haguruma.game_env.contracts import (
    BOSS_ORIGIN_ID_TO_NAME,
    BossActionId,
    BossDecision,
    BossStateId,
    DelayedBossObservation,
    DuelEventKind,
    PlayerInput,
    PlayerStateId,
    load_duel_spec,
)
from verify_duel_core_model import run_all_model_checks


def _import_impl():
    from haguruma.game_env.duel_arena import DuelArena, ScriptedPlayerBot
    from haguruma.game_env.tactical_adapter import (
        AdaptiveBossBrain,
        TacticalExafference,
        TacticalSMCObserver,
        export_boss_soul_packet,
        import_boss_soul_packet,
    )

    return (
        DuelArena,
        ScriptedPlayerBot,
        AdaptiveBossBrain,
        TacticalExafference,
        TacticalSMCObserver,
        export_boss_soul_packet,
        import_boss_soul_packet,
    )


class TestM83LockedContractsAndFormalModel(unittest.TestCase):
    """Contracts, schema, and formal model checking (must pass before & after impl)."""

    def test_formal_model_check_zero_counterexamples(self) -> None:
        summary = run_all_model_checks()
        self.assertTrue(
            summary["all_passed"],
            f"Formal model checker found counterexamples: {summary}",
        )
        for r in summary["results"]:
            self.assertEqual(r["counterexamples"], [])
            self.assertGreater(r["states_explored"], 10)

    def test_spec_and_causal_contract_validators(self) -> None:
        spec = load_duel_spec()
        d = int(spec["observation"]["delay_frames"])
        self.assertGreaterEqual(d, 9)
        self.assertLessEqual(d, 12)

        # Causal leak in DelayedBossObservation must raise ValueError immediately
        with self.assertRaises(ValueError):
            DelayedBossObservation(
                current_frame=20,
                observed_player_frame=15,  # violates <= 20 - 10 = 10
                delay_frames=10,
                boss_x=9.0,
                boss_vx=0.0,
                boss_facing=-1,
                boss_hp_ratio=1.0,
                boss_stamina_ratio=1.0,
                boss_state=BossStateId.IDLE,
                boss_state_frame=0,
                boss_consecutive_feints=0,
                delayed_player_x=3.0,
                delayed_player_vx=0.0,
                delayed_player_state=PlayerStateId.IDLE,
                delayed_player_state_frame=0,
                delayed_player_hp_ratio=1.0,
                delayed_projectile_count=0,
                delayed_nearest_projectile_dx=0.0,
                delayed_last_event=DuelEventKind.NONE,
            )

        # Startup causal leak (t < d with observed_player_frame > 0) must raise
        with self.assertRaises(ValueError):
            DelayedBossObservation(
                current_frame=5,
                observed_player_frame=1,
                delay_frames=10,
                boss_x=9.0,
                boss_vx=0.0,
                boss_facing=-1,
                boss_hp_ratio=1.0,
                boss_stamina_ratio=1.0,
                boss_state=BossStateId.IDLE,
                boss_state_frame=0,
                boss_consecutive_feints=0,
                delayed_player_x=3.0,
                delayed_player_vx=0.0,
                delayed_player_state=PlayerStateId.IDLE,
                delayed_player_state_frame=0,
                delayed_player_hp_ratio=1.0,
                delayed_projectile_count=0,
                delayed_nearest_projectile_dx=0.0,
                delayed_last_event=DuelEventKind.NONE,
            )

        # Sparsity > 4 in BossDecision must raise
        bad_code = tuple([1] * 5 + [0] * 59)
        with self.assertRaises(ValueError):
            BossDecision(action=BossActionId.SLASH, gear_code=bad_code)


class TestM83InvariantsAndAcceptance(unittest.TestCase):
    """Locked acceptance & property-based tests for M8.3 implementation."""

    def test_adapters_inherit_m8_base_seams(self) -> None:
        (_, _, _, TacticalExafference, TacticalSMCObserver, _, _) = _import_impl()
        self.assertTrue(issubclass(TacticalExafference, BaseExafferenceAdapter))
        self.assertTrue(issubclass(TacticalSMCObserver, BaseSMCObserver))

    def test_inv1_causal_delay_zero_future_leak_and_clean_reset(self) -> None:
        """INVARIANT 1 (Anti-cheat): Mutating player inputs in (t - d, t] MUST NOT
        change DelayedBossObservation or BossDecision at frame t (bit-exact)."""
        (DuelArena, _, AdaptiveBossBrain, _, _, _, _) = _import_impl()
        spec = load_duel_spec()
        d = int(spec["observation"]["delay_frames"])

        for probe_t in (4, 10, 25, 45):
            rng_base = random.Random(1000 + probe_t)
            base_inputs = [
                PlayerInput(
                    move_dir=rng_base.choice((-1, 0, 1)),
                    dodge=rng_base.random() < 0.12,
                    parry=rng_base.random() < 0.12,
                    melee=rng_base.random() < 0.10,
                    shoot=rng_base.random() < 0.10,
                )
                for _ in range(probe_t + 1)
            ]

            def run_until(inputs: list[PlayerInput]) -> tuple[DelayedBossObservation, BossDecision]:
                arena = DuelArena(spec=spec, seed=42)
                brain = AdaptiveBossBrain(spec=spec, adaptive=True, seed=42)
                brain.reset(arena.get_delayed_boss_observation())
                last_obs = arena.get_delayed_boss_observation()
                last_dec = brain.decide(last_obs)
                for step_i in range(probe_t):
                    arena.step(inputs[step_i], last_dec.action)
                    last_obs = arena.get_delayed_boss_observation()
                    last_dec = brain.decide(last_obs)
                return last_obs, last_dec

            ref_obs, ref_dec = run_until(base_inputs)
            cutoff = max(0, probe_t - d)
            self.assertLessEqual(ref_obs.observed_player_frame, cutoff)

            # Mutate ONLY inputs strictly inside the blind window [cutoff, probe_t)
            # Wait: at step_i = cutoff, arena.step produces state frame = cutoff + 1,
            # which is strictly AFTER cutoff and MUST NOT be visible at frame probe_t!
            for trial in range(8):
                rng_mut = random.Random(9000 + probe_t * 31 + trial)
                mut_inputs = list(base_inputs)
                for idx in range(cutoff, probe_t):
                    mut_inputs[idx] = PlayerInput(
                        move_dir=rng_mut.choice((-1, 0, 1)),
                        dodge=rng_mut.random() < 0.5,
                        parry=rng_mut.random() < 0.5,
                        melee=rng_mut.random() < 0.5,
                        shoot=rng_mut.random() < 0.5,
                    )
                mut_obs, mut_dec = run_until(mut_inputs)
                self.assertEqual(
                    mut_obs.delayed_player_x,
                    ref_obs.delayed_player_x,
                    f"Future leak in delayed_player_x at t={probe_t}, trial={trial}",
                )
                self.assertEqual(
                    mut_obs.delayed_player_state,
                    ref_obs.delayed_player_state,
                    f"Future leak in delayed_player_state at t={probe_t}, trial={trial}",
                )
                self.assertEqual(
                    mut_obs.delayed_last_event,
                    ref_obs.delayed_last_event,
                    f"Future leak in delayed_last_event at t={probe_t}, trial={trial}",
                )
                self.assertEqual(
                    mut_dec.action,
                    ref_dec.action,
                    f"Future leak in BossDecision.action at t={probe_t}, trial={trial}",
                )
                self.assertEqual(
                    mut_dec.m_star_26bit,
                    ref_dec.m_star_26bit,
                    f"Future leak in BossDecision.m_star_26bit at t={probe_t}, trial={trial}",
                )

        # Clean reset check: no stale ring buffer residue across rematch
        arena = DuelArena(spec=spec, seed=42)
        for _ in range(30):
            arena.step(PlayerInput(move_dir=1, shoot=True), BossActionId.SLASH)
        arena.reset(seed=42)
        obs0 = arena.get_delayed_boss_observation()
        self.assertEqual(obs0.current_frame, 0)
        self.assertEqual(obs0.observed_player_frame, 0)
        self.assertAlmostEqual(obs0.delayed_player_x, float(spec["arena"]["player_spawn_x"]), places=6)
        self.assertEqual(obs0.delayed_last_event, DuelEventKind.NONE)

    def test_inv3_property_based_random_inputs_and_no_deadlock(self) -> None:
        """INVARIANT 3 (PBT): 40 random seeds x 120 frames must maintain finite bounds,
        zero wall penetration, feint cap <= 2, and finite-step neutral recovery."""
        (DuelArena, _, AdaptiveBossBrain, _, _, _, _) = _import_impl()
        spec = load_duel_spec()

        for seed in range(40):
            rng = random.Random(2026 + seed)
            arena = DuelArena(spec=spec, seed=seed)
            brain = AdaptiveBossBrain(spec=spec, adaptive=True, seed=seed)
            brain.reset(arena.get_delayed_boss_observation())

            for _ in range(120):
                if arena.state.done:
                    break
                p_in = PlayerInput(
                    move_dir=rng.choice((-1, 0, 1)),
                    dodge=rng.random() < 0.15,
                    parry=rng.random() < 0.15,
                    melee=rng.random() < 0.15,
                    shoot=rng.random() < 0.15,
                )
                obs = arena.get_delayed_boss_observation()
                dec = brain.decide(obs)
                st = arena.step(p_in, dec.action)
                st.validate_bounds(spec)

            # Neutral recovery check (no deadlock): stop inputs for up to 70 frames
            if not arena.state.done:
                for _ in range(70):
                    if arena.state.done:
                        break
                    st = arena.step(PlayerInput(), BossActionId.IDLE)
                    st.validate_bounds(spec)
                if not arena.state.done:
                    self.assertEqual(
                        arena.state.player.state,
                        PlayerStateId.IDLE,
                        f"Player deadlocked in state {arena.state.player.state}",
                    )
                    self.assertEqual(
                        arena.state.boss.state,
                        BossStateId.IDLE,
                        f"Boss deadlocked in state {arena.state.boss.state}",
                    )

    def test_shield_gear_parry_notch_stagger_and_ranged_crit(self) -> None:
        """User core mechanic: Haguruma-chan's outer shield-gear notch parry catches
        boss blade -> boss enters STAGGER -> ranged mini-gear shot deals 2.0x crit."""
        (DuelArena, _, _, _, _, _, _) = _import_impl()
        spec = load_duel_spec()
        arena = DuelArena(spec=spec, seed=7)

        # Move Haguruma-chan right (`->`) into boss sword slash range
        for _ in range(80):
            dist = abs(arena.state.boss.x - arena.state.player.x)
            if dist <= 2.1:
                break
            arena.step(PlayerInput(move_dir=1), BossActionId.IDLE)

        hp_before = arena.state.player.hp
        # Trigger boss SLASH
        arena.step(PlayerInput(), BossActionId.SLASH)
        windup = int(spec["boss"]["attacks"]["slash"]["windup_frames"])
        parry_startup = int(spec["player"]["parry"]["startup_frames"])

        parried = False
        for f in range(1, windup + 6):
            # Trigger shield-gear parry just before active blade frames
            trigger_parry = f == (windup - parry_startup - 1)
            st = arena.step(PlayerInput(parry=trigger_parry), BossActionId.IDLE)
            if st.last_event == DuelEventKind.PLAYER_PARRIED_BOSS:
                parried = True
                break

        self.assertTrue(parried, "Shield-gear notch parry failed to catch boss sword slash")
        self.assertEqual(arena.state.player.hp, hp_before, "Player took damage during successful parry")
        self.assertEqual(arena.state.boss.state, BossStateId.STAGGER, "Boss did not enter STAGGER after parry")

        # Immediately fire ranged mini-gear shot during STAGGER -> must deal 2.0x crit damage
        boss_hp_before = arena.state.boss.hp
        crit_hit = False
        for f in range(40):
            st = arena.step(PlayerInput(shoot=(f == 0)), BossActionId.IDLE)
            if st.last_event == DuelEventKind.PLAYER_SHOT_CRIT_STAGGER:
                crit_hit = True
                break

        self.assertTrue(crit_hit, "Ranged mini-gear shot during STAGGER did not register crit")
        expected_dmg = float(spec["player"]["ranged_shot"]["base_damage"]) * float(
            spec["player"]["ranged_shot"]["stagger_crit_multiplier"]
        )
        self.assertAlmostEqual(boss_hp_before - arena.state.boss.hp, expected_dmg, places=4)

    def test_inv2_m8_core_immutability_and_cpu_latency_budget(self) -> None:
        """INVARIANT 2: M8 core weights SHA-256 unchanged, sleep_reset diff == 0.0,
        and full tactical brain CPU inference mean <= 1.5 ms/step."""
        (DuelArena, ScriptedPlayerBot, AdaptiveBossBrain, _, _, _, _) = _import_impl()
        spec = load_duel_spec()

        ckpt_path = ROOT / "out" / "checkpoints" / "embodied_m8_seed42.pt"
        ckpt_sha_before = (
            hashlib.sha256(ckpt_path.read_bytes()).hexdigest() if ckpt_path.exists() else None
        )

        arena = DuelArena(spec=spec, seed=42)
        brain = AdaptiveBossBrain(spec=spec, adaptive=True, seed=42)
        core_sha_before = brain.core_weights_sha256()

        obs0 = arena.get_delayed_boss_observation()
        brain.reset(obs0)
        base_dec0 = brain.decide(obs0)

        bot = ScriptedPlayerBot(style="parry_greed", seed=42)
        latencies_ms: list[float] = []
        for _ in range(200):
            if arena.state.done:
                arena.reset(seed=42)
            obs = arena.get_delayed_boss_observation()
            t0 = time.perf_counter()
            dec = brain.decide(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            p_in = bot.act(arena.state)
            arena.step(p_in, dec.action)

        mean_ms = statistics.mean(latencies_ms)
        self.assertLessEqual(
            mean_ms,
            1.5,
            f"CPU inference budget exceeded: mean={mean_ms:.3f}ms > 1.5ms/step",
        )
        self.assertEqual(brain.core_weights_sha256(), core_sha_before, "M8 core weights mutated!")
        if ckpt_sha_before is not None:
            self.assertEqual(
                hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                ckpt_sha_before,
                "M8 checkpoint file on disk was modified!",
            )

        # sleep_reset must restore bit-identical base decision
        brain.sleep_reset()
        brain.reset(obs0)
        reset_dec0 = brain.decide(obs0)
        self.assertEqual(reset_dec0.action, base_dec0.action)
        self.assertEqual(reset_dec0.m_star_26bit, base_dec0.m_star_26bit)

    def test_boss_soul_40bit_packet_roundtrip_and_crc_reject(self) -> None:
        """R7: 5-byte Boss Soul packet uses M8 40-bit H2A-XXXX-XXXX format with CRC-4."""
        (_, _, _, _, _, export_boss_soul_packet, import_boss_soul_packet) = _import_impl()

        code = np.zeros(64, dtype=np.int8)
        code[3] = 1
        code[19] = -1
        code[42] = 1
        for origin_id, origin_name in BOSS_ORIGIN_ID_TO_NAME.items():
            pkt = export_boss_soul_packet(
                code=code,
                order_flag=1,
                gain_bit=1,
                origin_tag=origin_name,
                generation=3,
            )
            self.assertTrue(pkt["packet"].startswith("H2A-"))
            # Must decode via existing M8 unpack_gear_packet_v1 without modification
            m8_decoded = unpack_gear_packet_v1(pkt["packet"])
            self.assertEqual(m8_decoded["origin_id"], origin_id)
            self.assertEqual(m8_decoded["generation"], 3)
            self.assertTrue(np.array_equal(m8_decoded["code"], code))

            # Must decode via M8.3 helper with boss origin label
            boss_decoded = import_boss_soul_packet(pkt["packet"])
            self.assertEqual(boss_decoded["boss_origin_name"], origin_name)
            self.assertEqual(boss_decoded["m_star_26bit"], pkt["m_star_26bit"])

            # Single-bit corruption in CRC-4 LSB must always be rejected
            chars = list(pkt["packet"])
            last_idx = CROCKFORD_ALPHABET.index(chars[-1])
            chars[-1] = CROCKFORD_ALPHABET[last_idx ^ 1]
            with self.assertRaises(ValueError):
                import_boss_soul_packet("".join(chars))

    def test_r4_adversarial_coadaptation_beats_non_adaptive_baseline(self) -> None:
        """R4: Adaptive boss beats identical non-adaptive baseline across 3 fixed styles
        + 1 mid-match switching non-stationary bot."""
        (DuelArena, ScriptedPlayerBot, AdaptiveBossBrain, _, _, _, _) = _import_impl()
        spec = load_duel_spec()

        styles = ("dodge_back_bias", "parry_greed", "kite_shooter", "non_stationary_switch")

        def eval_mode(adaptive: bool) -> dict[str, float]:
            wins = 0
            total = 0
            hp_margins: list[float] = []
            gear_switches = 0
            feint_probes = 0
            for style in styles:
                for seed in (11, 22, 33):
                    arena = DuelArena(spec=spec, seed=seed)
                    brain = AdaptiveBossBrain(spec=spec, adaptive=adaptive, seed=seed)
                    bot = ScriptedPlayerBot(style=style, seed=seed)
                    brain.reset(arena.get_delayed_boss_observation())
                    prev_m = -1
                    for _ in range(1200):
                        if arena.state.done:
                            break
                        obs = arena.get_delayed_boss_observation()
                        dec = brain.decide(obs)
                        if prev_m != -1 and dec.m_star_26bit != prev_m:
                            gear_switches += 1
                        prev_m = dec.m_star_26bit
                        if dec.probe_active:
                            feint_probes += 1
                        p_in = bot.act(arena.state)
                        arena.step(p_in, dec.action)
                    total += 1
                    if arena.state.winner == "boss":
                        wins += 1
                    hp_margins.append(arena.state.boss.hp - arena.state.player.hp)
            return {
                "win_rate": wins / max(1, total),
                "mean_hp_margin": statistics.mean(hp_margins),
                "gear_switches": float(gear_switches),
                "feint_probes": float(feint_probes),
            }

        off_res = eval_mode(adaptive=False)
        on_res = eval_mode(adaptive=True)

        self.assertGreater(
            on_res["win_rate"],
            off_res["win_rate"],
            f"Adaptive win_rate {on_res['win_rate']:.3f} did not beat baseline {off_res['win_rate']:.3f}",
        )
        self.assertGreater(
            on_res["mean_hp_margin"],
            off_res["mean_hp_margin"] + 10.0,
            f"Adaptive HP margin {on_res['mean_hp_margin']:.1f} did not clearly beat baseline {off_res['mean_hp_margin']:.1f}",
        )
        self.assertGreater(on_res["gear_switches"], 0.0, "Adaptive boss never switched 26-bit gears")
        self.assertGreater(on_res["feint_probes"], 0.0, "Adaptive boss never fired feint active probe")

    def test_p0_1_delayed_snapshot_time_axis_alignment(self) -> None:
        """P0-1: DelayedBossObservation carries t-d boss state/x and SMC aligns t-d player with t-d boss."""
        (DuelArena, _, _, _, TacticalSMCObserver, _, _) = _import_impl()
        spec = load_duel_spec()
        d = int(spec["observation"]["delay_frames"])
        arena = DuelArena(spec=spec, seed=42)

        # Advance 12 frames with boss approaching; delayed_boss_x must lag current boss_x
        boss_x_hist = [arena.state.boss.x]
        boss_st_hist = [BossStateId(arena.state.boss.state)]
        for _ in range(d + 5):
            st = arena.step(PlayerInput(), BossActionId.APPROACH)
            boss_x_hist.append(st.boss.x)
            boss_st_hist.append(BossStateId(st.boss.state))

        obs = arena.get_delayed_boss_observation()
        self.assertTrue(hasattr(obs, "delayed_boss_x"), "DelayedBossObservation missing delayed_boss_x")
        self.assertTrue(hasattr(obs, "delayed_boss_state"), "DelayedBossObservation missing delayed_boss_state")
        idx = obs.observed_player_frame
        self.assertAlmostEqual(obs.delayed_boss_x, boss_x_hist[idx], places=6)
        self.assertEqual(obs.delayed_boss_state, boss_st_hist[idx])
        self.assertNotAlmostEqual(obs.delayed_boss_x, obs.boss_x, places=3)

        # SMC punish_speed must use delayed_boss_state (t-d), NOT current boss_state (t)
        smc_true = TacticalSMCObserver(lam=0.90)
        obs_true_punish = DelayedBossObservation(
            current_frame=20,
            observed_player_frame=10,
            delay_frames=10,
            boss_x=6.0,
            boss_vx=0.0,
            boss_facing=-1,
            boss_hp_ratio=1.0,
            boss_stamina_ratio=1.0,
            boss_state=BossStateId.IDLE,  # current t is IDLE
            boss_state_frame=0,
            boss_consecutive_feints=0,
            delayed_player_x=4.5,
            delayed_player_vx=0.0,
            delayed_player_state=PlayerStateId.MELEE_WINDUP,
            delayed_player_state_frame=1,
            delayed_player_hp_ratio=1.0,
            delayed_projectile_count=0,
            delayed_nearest_projectile_dx=0.0,
            delayed_last_event=DuelEventKind.NONE,
            delayed_boss_x=6.0,
            delayed_boss_state=BossStateId.SLASH_RECOVER,  # t-d was SLASH_RECOVER
            delayed_boss_facing=-1,
            delayed_events=(),
        )
        smc_true.reset(obs_true_punish.to_feature_vector())
        out_true = smc_true.observe(
            np.array([0.0], dtype=np.float32), obs_true_punish.to_feature_vector(), obs=obs_true_punish
        )
        self.assertGreater(
            out_true["smc_vec"].r_punish_speed,
            0.05,
            "SMC failed to detect punish when delayed_boss_state was SLASH_RECOVER",
        )

        # False punish case: current t is SLASH_RECOVER, but t-d was IDLE -> must NOT trigger punish
        smc_false = TacticalSMCObserver(lam=0.90)
        obs_false_punish = DelayedBossObservation(
            current_frame=20,
            observed_player_frame=10,
            delay_frames=10,
            boss_x=6.0,
            boss_vx=0.0,
            boss_facing=-1,
            boss_hp_ratio=1.0,
            boss_stamina_ratio=1.0,
            boss_state=BossStateId.SLASH_RECOVER,  # current t is SLASH_RECOVER
            boss_state_frame=1,
            boss_consecutive_feints=0,
            delayed_player_x=4.5,
            delayed_player_vx=0.0,
            delayed_player_state=PlayerStateId.MELEE_WINDUP,
            delayed_player_state_frame=1,
            delayed_player_hp_ratio=1.0,
            delayed_projectile_count=0,
            delayed_nearest_projectile_dx=0.0,
            delayed_last_event=DuelEventKind.NONE,
            delayed_boss_x=6.0,
            delayed_boss_state=BossStateId.IDLE,  # t-d was IDLE
            delayed_boss_facing=-1,
            delayed_events=(),
        )
        smc_false.reset(obs_false_punish.to_feature_vector())
        out_false = smc_false.observe(
            np.array([0.0], dtype=np.float32), obs_false_punish.to_feature_vector(), obs=obs_false_punish
        )
        self.assertEqual(
            out_false["smc_vec"].r_punish_speed,
            0.0,
            "SMC falsely triggered punish from current-frame boss_state instead of delayed_boss_state",
        )

        # SMC kite_pressure must use |delayed_player_x - delayed_boss_x|, NOT |delayed_player_x - boss_x|
        smc_kite = TacticalSMCObserver(lam=0.90)
        obs_kite = DelayedBossObservation(
            current_frame=20,
            observed_player_frame=10,
            delay_frames=10,
            boss_x=4.0,  # boss already closed in at frame t (|3.0 - 4.0| = 1.0)
            boss_vx=0.0,
            boss_facing=-1,
            boss_hp_ratio=1.0,
            boss_stamina_ratio=1.0,
            boss_state=BossStateId.IDLE,
            boss_state_frame=0,
            boss_consecutive_feints=0,
            delayed_player_x=3.0,
            delayed_player_vx=0.0,
            delayed_player_state=PlayerStateId.IDLE,
            delayed_player_state_frame=0,
            delayed_player_hp_ratio=1.0,
            delayed_projectile_count=0,
            delayed_nearest_projectile_dx=0.0,
            delayed_last_event=DuelEventKind.NONE,
            delayed_boss_x=9.0,  # at t-d distance was 6.0 > 3.5
            delayed_boss_state=BossStateId.IDLE,
            delayed_boss_facing=-1,
            delayed_events=(),
        )
        smc_kite.reset(obs_kite.to_feature_vector())
        out_kite = smc_kite.observe(
            np.array([0.0], dtype=np.float32), obs_kite.to_feature_vector(), obs=obs_kite
        )
        self.assertGreater(
            out_kite["smc_vec"].r_kite_pressure,
            0.0,
            "SMC failed to measure kite distance from delayed_boss_x (t-d)",
        )

    def test_p0_2_true_exafference_no_self_motion_false_positive(self) -> None:
        """P0-2: Boss self-motion (APPROACH/STEP_CHASE/RETREAT) while player stands still
        MUST NOT cause Exafference position error or surprise Z false spikes."""
        (DuelArena, _, AdaptiveBossBrain, TacticalExafference, _, _, _) = _import_impl()
        spec = load_duel_spec()
        d = int(spec["observation"]["delay_frames"])
        arena = DuelArena(spec=spec, seed=42)
        exaff = TacticalExafference(delay_frames=d)
        brain = AdaptiveBossBrain(spec=spec, adaptive=True, seed=42)
        brain.reset(arena.get_delayed_boss_observation())

        # Boss performs STEP_CHASE, RETREAT, APPROACH cycles while player sends empty PlayerInput()
        actions = (
            [BossActionId.STEP_CHASE]
            + [BossActionId.IDLE] * 14
            + [BossActionId.RETREAT] * 15
            + [BossActionId.APPROACH] * 15
            + [BossActionId.RETREAT] * 15
        )
        max_pos_err = 0.0
        max_z = -999.0
        max_ema = 0.0
        for act in actions:
            obs = arena.get_delayed_boss_observation()
            pred_vx = obs.delayed_player_vx * 0.85
            pred_x = max(0.0, min(12.0, obs.delayed_player_x + pred_vx * float(obs.delay_frames)))
            z_pred = np.array([pred_x / 12.0, pred_vx * 4.0, 0.0, 0.0], dtype=np.float32)
            ex = exaff.step(z_pred, obs.to_feature_vector(), probe_active=False, obs=obs)
            dec = brain.decide(obs)
            max_pos_err = max(max_pos_err, abs(float(ex["e_exaff"][0])))
            max_z = max(max_z, float(ex["exaff_z"]), float(dec.surprise_z))
            max_ema = max(max_ema, float(ex["ema_surprise_z"]))
            arena.step(PlayerInput(), act)

        self.assertLess(
            max_pos_err,
            1e-4,
            f"Exafference leaked boss self-motion into position error: max_pos_err={max_pos_err:.6f}",
        )
        self.assertLess(
            max_z,
            0.5,
            f"Exafference surprise_z false spike during boss self-motion: max_z={max_z:.3f}",
        )
        self.assertLess(
            max_ema,
            0.5,
            f"Exafference ema_surprise_z false spike during boss self-motion: max_ema={max_ema:.3f}",
        )

    def test_p0_3_multi_event_no_overwrite_and_feint_bait_window(self) -> None:
        """P0-3: Same-frame multi-events are never overwritten, feint bait covers PARRY_RECOVER/CANCEL,
        and SMC processes consecutive identical events without dropping."""
        (DuelArena, _, _, _, TacticalSMCObserver, _, _) = _import_impl()
        spec = load_duel_spec()

        # 1) Multi-event same-frame check: projectile hits boss on exact same frame as BOSS_HIT_PLAYER
        arena = DuelArena(spec=spec, seed=42)
        # Walk player close enough for slash and projectile collision timing
        for _ in range(55):
            if abs(arena.state.boss.x - arena.state.player.x) <= 2.4:
                break
            arena.step(PlayerInput(move_dir=1), BossActionId.IDLE)
        # Start boss SLASH (windup=18); cast player shot so projectile hits boss on SLASH_ACTIVE frame 1
        # Shot cast=5 frames, spawns at px + 0.55, speed=0.34, proj_r=0.22+0.62=0.84.
        # Find exact frame offset where both happen simultaneously.
        multi_found = False
        for shoot_delay in range(0, 16):
            a2 = DuelArena(spec=spec, seed=42)
            for _ in range(55):
                if abs(a2.state.boss.x - a2.state.player.x) <= 2.4:
                    break
                a2.step(PlayerInput(move_dir=1), BossActionId.IDLE)
            a2.step(PlayerInput(), BossActionId.SLASH)
            for f in range(1, 25):
                st = a2.step(PlayerInput(shoot=(f == shoot_delay)), BossActionId.IDLE)
                evs = getattr(st, "events", ())
                if (
                    DuelEventKind.PLAYER_SHOT_HIT_BOSS in evs
                    and DuelEventKind.BOSS_HIT_PLAYER in evs
                ):
                    multi_found = True
                    # Advance delay_frames and verify delayed_events also contains both
                    for _ in range(int(spec["observation"]["delay_frames"])):
                        a2.step(PlayerInput(), BossActionId.IDLE)
                    d_obs = a2.get_delayed_boss_observation()
                    self.assertIn(DuelEventKind.PLAYER_SHOT_HIT_BOSS, d_obs.delayed_events)
                    self.assertIn(DuelEventKind.BOSS_HIT_PLAYER, d_obs.delayed_events)
                    break
            if multi_found:
                break
        self.assertTrue(multi_found, "Failed to preserve simultaneous SHOT_HIT_BOSS + BOSS_HIT_PLAYER in st.events")

        # 2) Feint bait window: player parries very early (entering PARRY_RECOVER before FEINT_WINDUP ends)
        a3 = DuelArena(spec=spec, seed=42)
        for _ in range(60):
            if abs(a3.state.boss.x - a3.state.player.x) <= 2.2:
                break
            a3.step(PlayerInput(move_dir=1), BossActionId.IDLE)
        # Player parries 2 frames BEFORE boss starts FEINT -> enters PARRY_RECOVER at feint b_sf=10
        a3.step(PlayerInput(parry=True), BossActionId.IDLE)
        a3.step(PlayerInput(), BossActionId.IDLE)
        a3.step(PlayerInput(), BossActionId.FEINT)
        bait_count = 0
        for _ in range(20):
            st = a3.step(PlayerInput(), BossActionId.IDLE)
            evs = getattr(st, "events", (st.last_event,))
            bait_count += sum(1 for e in evs if e == DuelEventKind.BOSS_FEINT_BAITED_PARRY)
        self.assertEqual(
            bait_count,
            1,
            f"BOSS_FEINT_BAITED_PARRY should fire exactly once even when player reaches PARRY_RECOVER, got {bait_count}",
        )

        # 3) Consecutive identical events must NOT be dropped by TacticalSMCObserver
        smc = TacticalSMCObserver(lam=0.90)
        obs_ev = DelayedBossObservation(
            current_frame=20,
            observed_player_frame=10,
            delay_frames=10,
            boss_x=6.0,
            boss_vx=0.0,
            boss_facing=-1,
            boss_hp_ratio=1.0,
            boss_stamina_ratio=1.0,
            boss_state=BossStateId.IDLE,
            boss_state_frame=0,
            boss_consecutive_feints=0,
            delayed_player_x=4.0,
            delayed_player_vx=0.0,
            delayed_player_state=PlayerStateId.IDLE,
            delayed_player_state_frame=0,
            delayed_player_hp_ratio=1.0,
            delayed_projectile_count=0,
            delayed_nearest_projectile_dx=0.0,
            delayed_last_event=DuelEventKind.PLAYER_SHOT_HIT_BOSS,
            delayed_boss_x=6.0,
            delayed_boss_state=BossStateId.IDLE,
            delayed_boss_facing=-1,
            delayed_events=(DuelEventKind.PLAYER_SHOT_HIT_BOSS,),
        )
        smc.reset(obs_ev.to_feature_vector())
        out1 = smc.observe(np.array([0.0], dtype=np.float32), obs_ev.to_feature_vector(), obs=obs_ev)
        k1 = out1["smc_vec"].r_kite_pressure
        out2 = smc.observe(np.array([0.0], dtype=np.float32), obs_ev.to_feature_vector(), obs=obs_ev)
        k2 = out2["smc_vec"].r_kite_pressure
        self.assertGreater(
            k2,
            k1 + 0.15,
            f"Consecutive identical event PLAYER_SHOT_HIT_BOSS was dropped: k1={k1:.3f}, k2={k2:.3f}",
        )

    def test_p0_4_formal_model_sync_and_no_tautology(self) -> None:
        """P0-4: Formal model checker includes APPROACH->attack transitions, uses real collision logic,
        and verifies Core B OR switching condition (hysteresis OR surprise)."""
        summary = run_all_model_checks()
        self.assertTrue(summary["all_passed"], f"Model check failed: {summary}")
        by_name = {r["core_name"]: r for r in summary["results"]}
        core_a = by_name["CoreA_CombatFSM_ShieldParry"]
        core_b = by_name["CoreB_CausalDelay_GearHysteresis"]
        self.assertTrue(
            core_a.get("includes_approach_transitions", False),
            "CoreA must model boss attack transitions from APPROACH as well as IDLE",
        )
        self.assertTrue(
            core_a.get("uses_real_collision_resolver", False),
            "CoreA must verify actual DuelArena collision resolution logic (no tautology)",
        )
        self.assertTrue(
            core_b.get("uses_or_switch_condition", False),
            "CoreB must model OR switching condition (hysteresis_met OR high_surprise)",
        )

    def test_p0_5_parry_greed_win_and_all_styles_non_degradation(self) -> None:
        """P0-5: Adaptive boss decisively beats parry_greed (>50% win, positive HP margin, fewer parries)
        and does not degrade against any of the 4 styles compared to baseline."""
        (DuelArena, ScriptedPlayerBot, AdaptiveBossBrain, _, _, _, _) = _import_impl()
        spec = load_duel_spec()
        styles = ("dodge_back_bias", "parry_greed", "kite_shooter", "non_stationary_switch")
        seeds = (11, 22, 33, 44, 55)

        def eval_per_style(adaptive: bool) -> dict[str, dict[str, float]]:
            res: dict[str, dict[str, float]] = {}
            for style in styles:
                wins = 0
                margins: list[float] = []
                parries = 0
                for seed in seeds:
                    arena = DuelArena(spec=spec, seed=seed)
                    brain = AdaptiveBossBrain(spec=spec, adaptive=adaptive, seed=seed)
                    bot = ScriptedPlayerBot(style=style, seed=seed)
                    brain.reset(arena.get_delayed_boss_observation())
                    for _ in range(1200):
                        if arena.state.done:
                            break
                        obs = arena.get_delayed_boss_observation()
                        dec = brain.decide(obs)
                        st = arena.step(bot.act(arena.state), dec.action)
                        evs = getattr(st, "events", (st.last_event,))
                        if DuelEventKind.PLAYER_PARRIED_BOSS in evs:
                            parries += 1
                    if arena.state.winner == "boss":
                        wins += 1
                    margins.append(float(arena.state.boss.hp - arena.state.player.hp))
                res[style] = {
                    "win_rate": wins / len(seeds),
                    "mean_hp_margin": statistics.mean(margins),
                    "parries_suffered": float(parries),
                }
            return res

        off = eval_per_style(adaptive=False)
        on = eval_per_style(adaptive=True)

        # parry_greed individual victory gate
        self.assertGreater(
            on["parry_greed"]["win_rate"],
            0.5,
            f"parry_greed win_rate={on['parry_greed']['win_rate']:.2f} must be > 0.5",
        )
        self.assertGreater(
            on["parry_greed"]["mean_hp_margin"],
            20.0,
            f"parry_greed mean_hp_margin={on['parry_greed']['mean_hp_margin']:.2f} must be > 20.0",
        )
        self.assertLess(
            on["parry_greed"]["parries_suffered"],
            off["parry_greed"]["parries_suffered"],
            f"parry_greed parries_suffered={on['parry_greed']['parries_suffered']} did not drop below baseline {off['parry_greed']['parries_suffered']}",
        )

        # All-styles non-degradation gate
        for style in styles:
            self.assertGreaterEqual(
                on[style]["win_rate"],
                off[style]["win_rate"],
                f"Style {style} win_rate degraded: {on[style]['win_rate']:.2f} < {off[style]['win_rate']:.2f}",
            )
            self.assertGreaterEqual(
                on[style]["mean_hp_margin"],
                off[style]["mean_hp_margin"],
                f"Style {style} HP margin degraded: {on[style]['mean_hp_margin']:.2f} < {off[style]['mean_hp_margin']:.2f}",
            )


if __name__ == "__main__":
    unittest.main()
