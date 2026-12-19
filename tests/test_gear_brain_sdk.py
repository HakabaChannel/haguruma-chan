"""M8.3 P1 Step 1 Locked SDK Unit, Property-Based & Prohibition Tests (`test_gear_brain_sdk.py`).

CONTRACT RULE:
  Locked BEFORE implementing Step 1 Layer 1 core (`gear_brain_core.py`).
  Do NOT relax assertions, thresholds, or prohibitions during implementation.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import asdict
import math
from pathlib import Path
import random
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from haguruma.sdk import (
    CausalDelayGuard,
    GearBrainConfig,
    GearBrainCore,
    GearBrainInput,
    GearBrainOutput,
    GearBrainState,
    init_gear_brain_state,
    should_switch_gear_code,
    step_gear_brain,
)


class TestSdkIsolationAndProhibitions(unittest.TestCase):
    """Invariant 3 & Prohibitions: Strict Layer 1/2 game-agnosticism and pure-stdlib isolation."""

    def test_sdk_zero_game_tokens_and_zero_heavy_deps(self) -> None:
        sdk_dir = ROOT / "src" / "haguruma" / "sdk"
        py_files = sorted(p for p in sdk_dir.glob("*.py") if p.is_file())
        self.assertGreaterEqual(len(py_files), 2)

        forbidden_imports = ("game_env", "torch", "numpy")
        forbidden_tokens = (
            "windup",
            "lunge",
            "timing_countered",
            "timing_evaded",
            "reach_shortfall",
            "pressure_close",
            "hit_landed",
            "commit_long",
            "order_pair_a",
            "order_pair_b",
            "feedback_flags",
            "game_env",
            "BossActionId",
            "BossStateId",
            "PlayerStateId",
            "DuelEventKind",
            "duel_spec",
            "DuelArena",
        )

        for py_file in py_files:
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_imports:
                            self.assertNotIn(
                                bad,
                                alias.name,
                                f"{py_file.name} must not import {bad!r}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_imports:
                        self.assertNotIn(
                            bad,
                            mod,
                            f"{py_file.name} must not import from {bad!r}",
                        )

            src_lower = src.lower()
            for tok in forbidden_tokens:
                self.assertNotIn(
                    tok.lower(),
                    src_lower,
                    f"SDK file {py_file.name} must not contain prohibited token {tok!r}",
                )


class TestCausalDelayGuard(unittest.TestCase):
    """Layer 2: Generic CausalDelayGuard anti-cheat & reset invariants."""

    def test_rejects_delay_below_9(self) -> None:
        with self.assertRaises(ValueError):
            CausalDelayGuard(delay_frames=8)

    def test_strict_causal_fifo_and_clean_reset(self) -> None:
        guard: CausalDelayGuard[int] = CausalDelayGuard(delay_frames=10)
        guard.reset(0, initial_frame=0)
        for t in range(30):
            obs_f, snap = guard.peek(current_frame=t)
            if t < 10:
                self.assertEqual(obs_f, 0)
                self.assertEqual(snap, 0)
            else:
                self.assertLessEqual(obs_f, t - 10)
                self.assertEqual(snap, t - 10)
            guard.push(t + 1, t + 1)

        guard.reset(999, initial_frame=0)
        obs_f, snap = guard.peek(current_frame=0)
        self.assertEqual(obs_f, 0)
        self.assertEqual(snap, 999)


class TestPureStepFunction(unittest.TestCase):
    """R2 & Invariant 1: Pure deterministic step_gear_brain without mutating input state."""

    def test_pure_function_determinism_and_immutability(self) -> None:
        cfg = GearBrainConfig(delay_frames=10)
        state0 = init_gear_brain_state(cfg)
        inp = GearBrainInput(
            obs_vec=(0.25, -0.15, 0.40, 0.05),
            z_pred=(0.20, -0.10, 0.35, 0.05),
            phi=(1.0, 0.8, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0),
            base_logits=(0.1, 0.5, -0.2, 1.1, 0.9, 0.3, 0.4, -1.0),
            valid_action_mask=(True, True, True, True, True, True, True, False),
            reward_signal=0.6,
            probe_mask=(False, False, False, False, False, False, True, False),
            commit_actions_mask=(False, False, False, True, True, True, True, True),
            can_decide=True,
            adaptive=True,
        )

        snap_before = asdict(state0)
        next_s1, out1 = step_gear_brain(state0, inp, cfg)
        next_s2, out2 = step_gear_brain(state0, inp, cfg)
        snap_after = asdict(state0)

        self.assertEqual(snap_before, snap_after, "Input GearBrainState must never be mutated")
        self.assertEqual(next_s1, next_s2, "step_gear_brain must be bit-exact deterministic")
        self.assertEqual(out1, out2, "GearBrainOutput must be bit-exact deterministic")
        self.assertIsInstance(next_s1, GearBrainState)
        self.assertIsInstance(out1, GearBrainOutput)

    def test_stateful_wrapper_matches_pure_function(self) -> None:
        cfg = GearBrainConfig(delay_frames=10)
        core = GearBrainCore(cfg)
        state = init_gear_brain_state(cfg)

        for t in range(15):
            inp = GearBrainInput(
                obs_vec=(0.2 + 0.03 * t, -0.1, 0.05 * (t % 3), 0.0),
                z_pred=(0.2, -0.1, 0.0, 0.0),
                phi=(1.0, 0.5 if t % 2 == 0 else 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
                base_logits=(0.0, 0.2, 0.1, 1.0, 0.8, 0.5, 0.4, -2.0),
                valid_action_mask=(True, True, True, True, True, True, True, False),
                reward_signal=0.5 if t == 12 else 0.0,
                can_decide=True,
                adaptive=True,
            )
            state, out_pure = step_gear_brain(state, inp, cfg)
            out_wrap = core.step(
                obs_vec=inp.obs_vec,
                z_pred=inp.z_pred,
                phi=inp.phi,
                base_logits=inp.base_logits,
                valid_action_mask=inp.valid_action_mask,
                reward_signal=inp.reward_signal,
                can_decide=inp.can_decide,
                adaptive=inp.adaptive,
            )
            self.assertEqual(out_pure, out_wrap)
            self.assertEqual(state, core.state)


class TestIterativeSynchronyCore(unittest.TestCase):
    """R1: True iterative latent dynamics z^(t) with synchrony and margin-based early exit."""

    def test_early_exit_on_confident_calm_vs_multi_tick_on_conflict_and_surprise(self) -> None:
        cfg = GearBrainConfig(delay_frames=10)
        # Warm up a calm, low-uncertainty state with strong evidence
        state = init_gear_brain_state(cfg)
        calm_inp = GearBrainInput(
            obs_vec=(0.25, 0.0, 0.0, 0.0),
            z_pred=(0.25, 0.0, 0.0, 0.0),
            phi=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_logits=(-1.0, -1.0, -1.0, 5.0, -1.0, -1.0, -1.0, -1.0),
            valid_action_mask=(True, True, True, True, True, True, True, True),
            reward_signal=1.0,
            can_decide=True,
            adaptive=True,
        )
        for _ in range(18):
            state, out_calm = step_gear_brain(state, calm_inp, cfg)

        self.assertEqual(
            out_calm.think_ticks,
            1,
            f"Confident calm state should early-exit at think_ticks==1, got {out_calm.think_ticks}",
        )

        # Competing logits (near-tie) -> must iterate think_ticks >= 2 and evolve z^(t) & logits
        conflict_inp = GearBrainInput(
            obs_vec=(0.25, 0.1, -0.1, 0.0),
            z_pred=(0.25, 0.0, 0.0, 0.0),
            phi=(1.0, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_logits=(0.0, 0.0, 0.0, 1.00, 0.99, 0.98, 0.0, 0.0),
            valid_action_mask=(True, True, True, True, True, True, True, True),
            reward_signal=0.0,
            can_decide=True,
            adaptive=True,
        )
        _, out_conflict = step_gear_brain(state, conflict_inp, cfg)
        self.assertGreaterEqual(out_conflict.think_ticks, 2)
        self.assertLessEqual(out_conflict.think_ticks, 4)
        self.assertNotEqual(
            out_conflict.latent_z,
            out_conflict.tick1_latent_z,
            "Latent state z^(t) must genuinely evolve across ticks",
        )
        self.assertNotEqual(
            out_conflict.action_logits,
            out_conflict.tick1_logits,
            "Action logits must genuinely evolve across ticks",
        )

        # High surprise jump -> must iterate think_ticks >= 2 and evolve z^(t) & logits
        surp_state = state
        for t in range(15):
            surp_inp = GearBrainInput(
                obs_vec=(0.95 if t % 2 == 0 else -0.85, 0.9, -0.9, 0.8),
                z_pred=(0.25, 0.0, 0.0, 0.0),
                phi=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                base_logits=(0.0, 0.0, 0.0, 2.2, 1.8, 0.0, 0.0, 0.0),
                valid_action_mask=(True, True, True, True, True, True, True, True),
                reward_signal=0.0,
                can_decide=True,
                adaptive=True,
            )
            surp_state, out_surp = step_gear_brain(surp_state, surp_inp, cfg)

        self.assertGreaterEqual(out_surp.think_ticks, 2)
        self.assertLessEqual(out_surp.think_ticks, 4)
        self.assertNotEqual(out_surp.latent_z, out_surp.tick1_latent_z)
        self.assertNotEqual(out_surp.action_logits, out_surp.tick1_logits)


class TestGenericContinuousParamExploration(unittest.TestCase):
    """R3: Event-free generic online continuous parameter adaptation in [-1, 1]^P."""

    def _run_blackbox_target(self, target: tuple[float, float], steps: int = 160) -> tuple[float, tuple[float, float]]:
        core = GearBrainCore(GearBrainConfig(delay_frames=10))
        core.reset()
        last_rew = 0.0
        out = None
        for _ in range(steps):
            out = core.step(
                obs_vec=(0.2, 0.0, 0.0, 0.0),
                z_pred=(0.2, 0.0, 0.0, 0.0),
                phi=(1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                base_logits=(0.0, 0.1, 0.2, 1.0, 0.8, 0.5, 0.4, 0.0),
                valid_action_mask=(True,) * 8,
                reward_signal=last_rew,
                can_decide=True,
                adaptive=True,
            )
            self.assertEqual(len(out.param_vec), 2)
            for p in out.param_vec:
                self.assertGreaterEqual(p, -1.0)
                self.assertLessEqual(p, 1.0)
                self.assertTrue(math.isfinite(p))
            # Pure distance-based black-box reward (zero event names)
            dist = math.hypot(out.param_vec[0] - target[0], out.param_vec[1] - target[1])
            last_rew = 1.0 - dist
        assert out is not None
        final_dist = math.hypot(out.param_vec[0] - target[0], out.param_vec[1] - target[1])
        return final_dist, (out.param_vec[0], out.param_vec[1])

    def test_adapts_to_arbitrary_hidden_targets_without_event_flags(self) -> None:
        for target in ((-0.7, 0.6), (0.8, -0.5)):
            init_dist = math.hypot(target[0], target[1])
            final_dist, final_p = self._run_blackbox_target(target, steps=160)
            self.assertLess(
                final_dist,
                init_dist * 0.35,
                f"param_vec {final_p} failed to converge toward hidden target {target} (dist={final_dist:.3f})",
            )
            self.assertEqual(math.copysign(1.0, final_p[0]), math.copysign(1.0, target[0]))
            self.assertEqual(math.copysign(1.0, final_p[1]), math.copysign(1.0, target[1]))

    def test_adapts_under_causal_delay_and_strong_penalty_revert(self) -> None:
        """S3.5-R1: Black-box target under 10-frame causal reward delay with strong penalty zone."""
        delay = 10
        core = GearBrainCore(GearBrainConfig(delay_frames=delay))
        core.reset()
        target = (-0.65, 0.55)
        rew_q: deque[float] = deque([0.0] * delay, maxlen=delay)
        out = None
        for _ in range(220):
            delayed_rew = rew_q[0]
            out = core.step(
                obs_vec=(0.2, 0.0, 0.0, 0.0),
                z_pred=(0.2, 0.0, 0.0, 0.0),
                phi=(1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                base_logits=(0.0, 0.1, 0.2, 1.0, 0.8, 0.5, 0.4, 0.0),
                valid_action_mask=(True,) * 8,
                reward_signal=delayed_rew,
                can_decide=True,
                adaptive=True,
            )
            # Strong penalty on positive p0; smooth distance reward elsewhere
            if out.param_vec[0] > 0.15:
                rew = -1.6
            else:
                dist = math.hypot(out.param_vec[0] - target[0], out.param_vec[1] - target[1])
                rew = 1.0 - dist
            rew_q.append(rew)

        assert out is not None
        init_dist = math.hypot(target[0], target[1])
        final_dist = math.hypot(out.param_vec[0] - target[0], out.param_vec[1] - target[1])
        self.assertLess(
            final_dist,
            init_dist * 0.40,
            f"Delayed black-box param_vec {out.param_vec} failed to converge to {target} (dist={final_dist:.3f})",
        )
        self.assertLess(out.param_vec[0], 0.0, "Must escape positive strong-penalty zone toward negative p0")
        self.assertGreater(out.param_vec[1], 0.0)


class TestArbitraryPairNonCommutativeOrder(unittest.TestCase):
    """R3: Online discovery of non-commutative ordering V(a->b) - V(b->a) for arbitrary pairs."""

    def _train_order_pair(self, core: GearBrainCore, good_pair: tuple[int, int], bad_pair: tuple[int, int]) -> None:
        all_commit = (True,) * 8
        for _ in range(8):
            for pair, rew in ((good_pair, 1.5), (bad_pair, -1.2)):
                a0, a1 = pair
                for act in (a0, a1):
                    mask = tuple(i == act for i in range(8))
                    logits = tuple(4.0 if i == act else -4.0 for i in range(8))
                    core.step(
                        obs_vec=(0.2, 0.0, 0.0, 0.0),
                        z_pred=(0.2, 0.0, 0.0, 0.0),
                        phi=(1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                        base_logits=logits,
                        valid_action_mask=mask,
                        reward_signal=0.0,
                        commit_actions_mask=all_commit,
                        can_decide=True,
                        adaptive=True,
                    )
                for k in range(12):
                    core.step(
                        obs_vec=(0.2, 0.0, 0.0, 0.0),
                        z_pred=(0.2, 0.0, 0.0, 0.0),
                        phi=(1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                        base_logits=(0.0,) * 8,
                        valid_action_mask=(True,) * 8,
                        reward_signal=rew if k == 10 else 0.0,
                        commit_actions_mask=all_commit,
                        can_decide=False,
                        adaptive=True,
                    )

    def test_discovers_arbitrary_pair_2_to_5_non_commutative_advantage(self) -> None:
        core = GearBrainCore(GearBrainConfig(delay_frames=10, gear_switch_cooldown=4))
        core.reset()
        self._train_order_pair(core, good_pair=(2, 5), bad_pair=(5, 2))

        self.assertEqual(core.state.dominant_order_pair, (2, 5))
        self.assertGreater(core.state.trans_ema[2][5], core.state.trans_ema[5][2] + 0.5)

        # After committing action 2, action 5 should receive a strong non-commutative boost over action 2
        all_commit = (True,) * 8
        core.step(
            obs_vec=(0.2, 0.0, 0.0, 0.0),
            z_pred=(0.2, 0.0, 0.0, 0.0),
            phi=(1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_logits=tuple(4.0 if i == 2 else -4.0 for i in range(8)),
            valid_action_mask=tuple(i == 2 for i in range(8)),
            reward_signal=0.0,
            commit_actions_mask=all_commit,
            can_decide=True,
            adaptive=True,
        )
        out_after_2 = core.step(
            obs_vec=(0.2, 0.0, 0.0, 0.0),
            z_pred=(0.2, 0.0, 0.0, 0.0),
            phi=(1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_logits=(0.0,) * 8,
            valid_action_mask=(False, False, True, False, False, True, False, False),
            reward_signal=0.0,
            commit_actions_mask=all_commit,
            can_decide=True,
            adaptive=True,
        )
        self.assertEqual(out_after_2.action_idx, 5)
        self.assertGreater(out_after_2.action_logits[5], out_after_2.action_logits[2])


class TestOnlineGearAndSoulAnchor(unittest.TestCase):
    """R4: Online 26-bit sparse gear discovery, surprise forgetting, rollback, permanent soul anchor."""

    def _base_step_args(self) -> dict:
        return dict(
            obs_vec=(0.25, 0.0, 0.0, 0.0),
            z_pred=(0.25, 0.0, 0.0, 0.0),
            phi=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            base_logits=(0.0, 0.2, -0.5, 1.8, 1.2, 1.1, 0.9, -1e3),
            valid_action_mask=(True, True, True, True, True, True, True, False),
            reward_signal=0.0,
            probe_mask=(False, False, False, False, False, False, True, False),
            commit_actions_mask=(False, False, False, True, True, True, True, True),
            can_decide=True,
            adaptive=True,
        )

    def test_blank_slate_discovers_sparse_26bit_gear_online(self) -> None:
        core = GearBrainCore(GearBrainConfig(delay_frames=10, gear_switch_cooldown=10))
        core.reset()
        self.assertEqual(sum(1 for v in core.gear_code if v != 0), 0)

        args = self._base_step_args()
        rew_q = deque([0.0] * 10, maxlen=10)
        discovered = False
        for _ in range(120):
            args["reward_signal"] = rew_q[0]
            out = core.step(**args)
            self.assertGreaterEqual(out.think_ticks, 1)
            self.assertLessEqual(out.think_ticks, 4)
            nz = sum(1 for v in out.gear_code if v != 0)
            self.assertLessEqual(nz, 4)
            if nz > 0:
                discovered = True
            rew = -1.2 if out.action_idx == 3 else (1.0 if out.action_idx in (4, 6) else 0.0)
            rew_q.append(rew)

        self.assertTrue(discovered, "GearBrainCore failed to forge a non-zero 26-bit gear from blank slate")
        self.assertLess(core.w_fast[1][3], 0.0)

    def test_surprise_accelerated_forgetting(self) -> None:
        cfg = GearBrainConfig(delay_frames=10)
        base_s = init_gear_brain_state(cfg)
        w_init = tuple(
            tuple(2.0 if (c == 1 and a == 3) else 0.0 for a in range(8))
            for c in range(8)
        )
        s_calm = GearBrainState(**{**asdict(base_s), "w_fast": w_init})
        s_surp = GearBrainState(**{**asdict(base_s), "w_fast": w_init})

        for t in range(40):
            s_calm, _ = step_gear_brain(
                s_calm,
                GearBrainInput(
                    obs_vec=(0.25, 0.0, 0.0, 0.0),
                    z_pred=(0.25, 0.0, 0.0, 0.0),
                    phi=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    base_logits=(0.0,) * 8,
                    valid_action_mask=(True,) * 8,
                    reward_signal=0.0,
                    can_decide=False,
                    adaptive=True,
                ),
                cfg,
            )
            obs_jump = (0.95 if (t % 2 == 0) else 0.05, 1.0 if (t % 2 == 0) else -1.0, 1.0, 0.8)
            s_surp, _ = step_gear_brain(
                s_surp,
                GearBrainInput(
                    obs_vec=obs_jump,
                    z_pred=(0.25, 0.0, 0.0, 0.0),
                    phi=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    base_logits=(0.0,) * 8,
                    valid_action_mask=(True,) * 8,
                    reward_signal=0.0,
                    can_decide=False,
                    adaptive=True,
                ),
                cfg,
            )

        self.assertLess(
            abs(s_surp.w_fast[1][3]),
            abs(s_calm.w_fast[1][3]) * 0.75,
            "Sustained surprise must accelerate W_fast forgetting",
        )

    def test_soul_anchor_persistence_evolution_and_sleep_reset(self) -> None:
        core = GearBrainCore(GearBrainConfig(delay_frames=10, gear_switch_cooldown=12))
        soul_code = [0] * 64
        soul_code[14] = 1
        soul_code[36] = 1
        core.load_soul_anchor(soul_code, order_flag=1, gain_bit=1, generation=3)
        initial_m_star = core.m_star_26bit

        base = self._base_step_args()
        for _ in range(150):
            out = core.step(**{**base, "reward_signal": 0.0, "can_decide": False})
        self.assertEqual(
            out.m_star_26bit,
            initial_m_star,
            "Loaded soul must persist past 90F without expiry",
        )
        self.assertEqual(core.current_generation(), 3)

        mutated = False
        for t in range(140):
            out = core.step(
                obs_vec=(0.95 if t % 2 == 0 else 0.05, 1.0, 1.0, 0.5),
                z_pred=(0.25, 0.0, 0.0, 0.0),
                phi=(1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                base_logits=(0.0, 0.2, -0.5, 1.8, 1.2, 1.1, 0.9, -1e3),
                valid_action_mask=(True, True, True, True, True, True, True, False),
                reward_signal=-1.5 if out.action_idx in (4, 6) else 1.5,
                can_decide=True,
                adaptive=True,
            )
            if out.m_star_26bit != initial_m_star:
                mutated = True
        self.assertTrue(mutated, "Loaded soul must mutate under sustained adversity")
        self.assertEqual(core.current_generation(), 4)

        core.sleep_reset()
        self.assertTrue(all(v == 0.0 for row in core.w_fast for v in row), "sleep_reset must zero W_fast")
        self.assertEqual(core.m_star_26bit, initial_m_star, "sleep_reset must restore loaded soul m_star")
        self.assertEqual(core.current_generation(), 3, "sleep_reset must restore loaded soul generation")


class TestPropertyBasedInvariantsAndLatency(unittest.TestCase):
    """Invariant 2 & R1: 1000-step random PBT invariants and <= 0.3ms average CPU latency."""

    def test_random_1000_steps_invariants_and_latency(self) -> None:
        rng = random.Random(20261218)
        cfg = GearBrainConfig(delay_frames=10)
        state = init_gear_brain_state(cfg)

        inputs: list[GearBrainInput] = []
        for _ in range(1000):
            obs = tuple(rng.uniform(-5.0, 5.0) for _ in range(4))
            z_pred = tuple(rng.uniform(-5.0, 5.0) for _ in range(4))
            phi = tuple(rng.uniform(0.0, 1.5) for _ in range(8))
            base_logits = tuple(rng.uniform(-6.0, 6.0) for _ in range(8))
            mask = tuple(rng.random() > 0.25 for _ in range(8))
            if not any(mask):
                mask = (True, False, False, False, False, False, False, False)
            rew = rng.uniform(-3.0, 3.0) if rng.random() < 0.35 else 0.0
            inputs.append(
                GearBrainInput(
                    obs_vec=obs,
                    z_pred=z_pred,
                    phi=phi,
                    base_logits=base_logits,
                    valid_action_mask=mask,
                    reward_signal=rew,
                    probe_mask=(False, False, False, False, False, False, True, False),
                    commit_actions_mask=(False, False, False, True, True, True, True, True),
                    can_decide=rng.random() > 0.1,
                    adaptive=True,
                )
            )

        t0 = time.perf_counter()
        for inp in inputs:
            state, out = step_gear_brain(state, inp, cfg)
            # Invariant 2: boundedness & finiteness
            self.assertEqual(len(out.param_vec), cfg.param_dim)
            for p in out.param_vec:
                self.assertGreaterEqual(p, -1.0)
                self.assertLessEqual(p, 1.0)
                self.assertTrue(math.isfinite(p))
            nz = sum(1 for v in out.gear_code if v != 0)
            self.assertLessEqual(nz, 4)
            for v in out.gear_code:
                self.assertIn(v, (-1, 0, 1))
            self.assertGreaterEqual(out.think_ticks, 1)
            self.assertLessEqual(out.think_ticks, 4)
            self.assertGreaterEqual(out.action_idx, 0)
            self.assertLess(out.action_idx, 8)
            for val in (
                out.surprise_z,
                out.ema_surprise_z,
                out.uncertainty,
                out.synchrony,
                *out.latent_z,
                *out.tick1_latent_z,
                *out.action_logits,
                *out.tick1_logits,
            ):
                self.assertTrue(math.isfinite(val), f"Non-finite output detected: {val}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / 1000.0
        self.assertLessEqual(
            avg_ms,
            0.30,
            f"Average CPU inference latency {avg_ms:.4f} ms exceeds 0.30 ms budget",
        )


if __name__ == "__main__":
    unittest.main()
