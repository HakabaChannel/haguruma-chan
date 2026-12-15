"""Unit, invariant, and Day-Night evolution tests for M4 GearSmith & SleepCycle (T-M4-01).

Run with:
    python -m unittest discover -s tests -p "test_*.py"
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from haguruma.agent.sleep_cycle import (
    AwakeForgeAgent,
    CompositeGearAdapter,
    SleepConfig,
    SleepCycle,
    infer_with_forged_adaptive,
)
from haguruma.agent.think_loop import NoiseGateConfig, ThinkLoopAgent, ThinkLoopConfig
from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import RuleConfig, STANDARD_RULES, TaskType
from haguruma.env.generator import generate_dataset
from haguruma.models.fast_weights import (
    DualFastWeightsConfig,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.gear_smith import (
    GearSmith,
    GearSmithConfig,
    ProbeObservation,
    build_probe_observation,
    exact_low_rank_frobenius_norm,
    stack_probe_observations,
)
from haguruma.models.sync_ctm import SyncCTMConfig, SyncCTMModel


def _build_tiny_sync_ctm(seed: int = 2026) -> SyncCTMModel:
    torch.manual_seed(seed)
    cfg = SyncCTMConfig(
        d_model=32,
        n_heads=4,
        n_prelude_layers=1,
        n_core_sublayers=2,
        d_ff_prelude=32,
        d_ff_core=32,
        history_len=4,
        nlm_hidden=4,
        n_sync_groups=4,
        default_train_ticks=4,
        default_max_ticks=6,
        default_min_halt_ticks=2,
        default_halt_patience=1,
    )
    return SyncCTMModel(cfg)


def _dummy_probe(d_model: int = 32, vocab_size: int = 64, seed: int = 0) -> ProbeObservation:
    g = torch.Generator().manual_seed(seed)
    return ProbeObservation(
        z_task=torch.randn(d_model, generator=g),
        h_base=torch.randn(d_model, generator=g),
        err_sig=torch.randn(vocab_size, generator=g) * 0.2,
        wall_stats=torch.tensor(
            [0.0, 0.85, 0.9, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
        ),
    )


class TestGearSmithContracts(unittest.TestCase):
    def test_parameter_budget_and_forged_gear_contract(self) -> None:
        default_smith = GearSmith(GearSmithConfig())
        self.assertLess(default_smith.count_parameters(), 120_000)

        cfg = GearSmithConfig(d_model=128, d_ctx=128, n_gears=16)
        smith = GearSmith(cfg)
        n_params = smith.count_parameters()
        # INV-1: micro hypernetwork strictly under 150k params
        self.assertGreater(n_params, 20_000)
        self.assertLess(n_params, 150_000)

        # Single context forging (squeezed 2D pairs)
        z_single = torch.randn(1, 128)
        gear_s = smith.forge(z_single, squeeze_single=True)
        self.assertEqual(tuple(gear_s.core_pair[0].shape), (128, 16))
        self.assertEqual(tuple(gear_s.core_pair[1].shape), (16, 128))
        self.assertEqual(tuple(gear_s.readout_pair[0].shape), (128, 16))
        self.assertEqual(tuple(gear_s.readout_pair[1].shape), (16, 128))
        self.assertEqual(tuple(gear_s.gear_codes.shape), (1, 16))
        self.assertTrue(gear_s.norms["within_bounds"])
        # Untrained Day-1 initialization stays safely near zero
        self.assertLess(gear_s.norms["total_norm"], 0.15)

        # Batched context forging (3D pairs)
        z_batch = torch.randn(3, 128)
        gear_b = smith.forge(z_batch, squeeze_single=False)
        self.assertEqual(tuple(gear_b.core_pair[0].shape), (3, 128, 16))
        self.assertEqual(tuple(gear_b.readout_pair[1].shape), (3, 16, 128))
        self.assertEqual(tuple(gear_b.gear_codes.shape), (3, 16))
        self.assertTrue(gear_b.norms["within_bounds"])

    def test_context_encoder_permutation_invariance_and_zero_probe_fallback(self) -> None:
        cfg = GearSmithConfig(d_model=32, d_ctx=32, n_gears=8, probe_hidden=32, router_hidden=32)
        smith = GearSmith(cfg)
        p1 = _dummy_probe(32, 64, seed=1)
        p2 = _dummy_probe(32, 64, seed=2)
        p3 = _dummy_probe(32, 64, seed=3)

        t_abc = stack_probe_observations([p1, p2, p3])
        t_cab = stack_probe_observations([p3, p1, p2])
        smith.eval()
        with torch.no_grad():
            z_abc = smith.encode_context(t_abc)
            z_cab = smith.encode_context(t_cab)
        self.assertTrue(torch.allclose(z_abc, z_cab, atol=1e-5))

        # Zero-probe z_task fallback
        z_task = torch.randn(2, 32)
        z_fallback = smith.encode_context(z_task=z_task)
        self.assertEqual(tuple(z_fallback.shape), (2, 32))

    def test_code_modes_continuous_sparse_topk_and_binary_ste(self) -> None:
        cfg = GearSmithConfig(
            d_model=32,
            d_ctx=32,
            n_gears=8,
            top_k=3,
            probe_hidden=32,
            router_hidden=32,
            binary_threshold=0.05,
        )
        smith = GearSmith(cfg)
        # Boost gate so codes are active and testable across all modes
        with torch.no_grad():
            smith.router.gate_head.bias.fill_(3.0)
            smith.router.code_head.weight.mul_(25.0)

        z = torch.randn(2, 32, requires_grad=True)

        g_cont = smith.forge(z, code_mode="continuous")
        self.assertEqual(g_cont.code_mode, "continuous")
        self.assertTrue(torch.all(g_cont.gear_codes.abs() <= 1.0 + 1e-6))

        g_sparse = smith.forge(z, code_mode="sparse_topk", top_k=3)
        self.assertEqual(g_sparse.code_mode, "sparse_topk")
        nnz_per_row = (g_sparse.gear_codes.abs() > 1e-8).sum(dim=-1)
        self.assertTrue(torch.all(nnz_per_row <= 3))

        g_bin_signed = smith.forge(z, code_mode="binary_ste", binary_mode="signed")
        uniq_signed = set(g_bin_signed.gear_codes.detach().unique().tolist())
        self.assertTrue(uniq_signed.issubset({-1.0, 0.0, 1.0}))
        # STE preserves non-zero gradient flow back to router parameters
        loss = g_bin_signed.core_pair[0].pow(2).sum() + g_bin_signed.readout_pair[0].pow(2).sum()
        loss.backward()
        self.assertIsNotNone(smith.router.code_head.weight.grad)
        self.assertGreater(float(smith.router.code_head.weight.grad.abs().sum().item()), 0.0)

        smith.zero_grad()
        g_bin_unsigned = smith.forge(z.detach(), code_mode="binary_ste", binary_mode="unsigned")
        uniq_unsigned = set(g_bin_unsigned.gear_codes.detach().unique().tolist())
        self.assertTrue(uniq_unsigned.issubset({0.0, 1.0}))

    def test_risk02_norm_bounds_enforced_under_extreme_weights(self) -> None:
        cfg = GearSmithConfig(
            d_model=32,
            d_ctx=32,
            n_gears=8,
            core_max_norm=0.30,
            readout_max_norm=1.25,
            probe_hidden=32,
            router_hidden=32,
        )
        smith = GearSmith(cfg)
        with torch.no_grad():
            smith.gear_bank.core_u.mul_(50.0)
            smith.gear_bank.readout_u.mul_(50.0)
            smith.router.gate_head.bias.fill_(5.0)
            smith.router.code_head.weight.mul_(20.0)

        z = torch.randn(3, 32)
        gear = smith.forge(z)
        self.assertTrue(gear.norms["within_bounds"])

        w_core, w_read = gear.effective_matrices()
        for b in range(3):
            c_dense = float(torch.linalg.norm(w_core[b], ord="fro").item())
            r_dense = float(torch.linalg.norm(w_read[b], ord="fro").item())
            self.assertLessEqual(c_dense, 0.30 + 1e-4)
            self.assertLessEqual(r_dense, 1.25 + 1e-4)
            c_fast = float(
                exact_low_rank_frobenius_norm(gear.core_pair[0][b], gear.core_pair[1][b]).item()
            )
            self.assertAlmostEqual(c_dense, c_fast, places=4)

    def test_checkpoint_roundtrip_bit_exact(self) -> None:
        cfg = GearSmithConfig(d_model=32, d_ctx=32, n_gears=6, probe_hidden=32, router_hidden=32)
        smith = GearSmith(cfg)
        smith.eval()
        z = torch.randn(2, 32)
        with torch.no_grad():
            g1 = smith.forge(z)
        payload = smith.to_checkpoint(extra={"day": 2})
        restored = GearSmith.from_checkpoint(payload)
        restored.eval()
        with torch.no_grad():
            g2 = restored.forge(z)
        self.assertTrue(torch.equal(g1.gear_codes, g2.gear_codes))
        self.assertTrue(torch.equal(g1.core_pair[0], g2.core_pair[0]))
        self.assertTrue(torch.equal(g1.readout_pair[0], g2.readout_pair[0]))

    def test_surprise_only_probe_has_zero_gold_leakage(self) -> None:
        logits = torch.randn(4, 64)
        p_fail = build_probe_observation(
            z_task=torch.zeros(32),
            h_base=torch.zeros(32),
            base_logits=logits,
            task_type=TaskType.LOGIC,
            target_mask=(True, False, False, False),
            ok=False,
            surprise=0.85,
            certainty=0.92,
            halt_tick=5,
            error_code="LOGIC_CONTRADICTION",
            observed_target_ids=None,
        )
        self.assertTrue(torch.all(p_fail.err_sig <= 0.0))
        self.assertAlmostEqual(float(p_fail.err_sig.sum().item()), -0.85, places=4)

        p_ok = build_probe_observation(
            z_task=torch.zeros(32),
            h_base=torch.zeros(32),
            base_logits=logits,
            task_type=TaskType.LOGIC,
            target_mask=(True, False, False, False),
            ok=True,
            surprise=0.0,
            certainty=0.98,
            halt_tick=3,
            error_code=None,
            observed_target_ids=None,
        )
        self.assertAlmostEqual(float(p_ok.err_sig.abs().sum().item()), 0.0, places=6)

    def test_zero_surprise_structural_safety_gate_inv4(self) -> None:
        cfg = GearSmithConfig(d_model=32, d_ctx=32, n_gears=8, probe_hidden=32, router_hidden=32)
        smith = GearSmith(cfg)
        # Aggressively boost router weights; structural gate must still enforce exact 0 on zero-surprise probes
        with torch.no_grad():
            smith.router.gate_head.bias.fill_(6.0)
            smith.router.code_head.weight.mul_(25.0)

        logits = torch.randn(4, 64)
        p_ok1 = build_probe_observation(
            z_task=torch.randn(32),
            h_base=torch.randn(32),
            base_logits=logits,
            task_type=TaskType.LOGIC,
            target_mask=(True, False, False, False),
            ok=True,
            surprise=0.0,
            certainty=0.99,
            halt_tick=3,
            error_code=None,
            observed_target_ids=(10, 0, 0, 0),
        )
        p_ok2 = build_probe_observation(
            z_task=torch.randn(32),
            h_base=torch.randn(32),
            base_logits=logits,
            task_type=TaskType.LOGIC,
            target_mask=(True, False, False, False),
            ok=True,
            surprise=0.0,
            certainty=0.98,
            halt_tick=4,
            error_code=None,
            observed_target_ids=(11, 0, 0, 0),
        )
        for mode in ("continuous", "sparse_topk", "binary_ste"):
            gear = smith.forge_from_probes([p_ok1, p_ok2], code_mode=mode)  # type: ignore[arg-type]
            self.assertEqual(gear.norms["total_norm"], 0.0)
            self.assertTrue(torch.all(gear.gear_codes == 0.0))


class TestCompositeAdapterAndSleepCycle(unittest.TestCase):
    def test_composite_adapter_additive_composition_and_separate_reset(self) -> None:
        cfg = GearSmithConfig(d_model=32, d_ctx=32, n_gears=6, probe_hidden=32, router_hidden=32)
        smith = GearSmith(cfg)
        with torch.no_grad():
            smith.router.gate_head.bias.fill_(2.0)
            smith.router.code_head.weight.mul_(10.0)
            forged = smith.forge(torch.randn(1, 32), squeeze_single=True)

        adapter = CompositeGearAdapter(DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2))
        with torch.no_grad():
            adapter.core.A.normal_(0.0, 0.05)
            adapter.readout.A.normal_(0.0, 0.1)
        adapter.set_forged_gear(forged)

        u = torch.randn(2, 5, 32)
        mask = torch.ones(2, 5, dtype=torch.bool)
        h_out = torch.randn(2, 32)

        # Additive composition matches sum of forged + W_fast
        combined_core = adapter.core_hook(mask)(u)
        expected_core = forged.core_hook(mask)(u) + adapter.core.make_ans_hook(mask)(u)
        self.assertTrue(torch.allclose(combined_core, expected_core, atol=1e-5))

        combined_readout = adapter.apply_readout(h_out)
        expected_readout = h_out + forged.apply_readout_delta(h_out) + adapter.readout(h_out)
        self.assertTrue(torch.allclose(combined_readout, expected_readout, atol=1e-5))

        # Lossless concatenated low-rank export equals dense matrix sum
        pairs = adapter.as_low_rank_pairs(detach=True)
        wc_f, wr_f = forged.effective_matrices()
        wc_tot = pairs["core"][0] @ pairs["core"][1]
        wr_tot = pairs["readout"][0] @ pairs["readout"][1]
        self.assertTrue(torch.allclose(wc_tot, wc_f + adapter.core.effective_matrix(), atol=1e-5))
        self.assertTrue(torch.allclose(wr_tot, wr_f + adapter.readout.effective_matrix(), atol=1e-5))

        # reset() zeros W_fast without detaching forged_gear
        adapter.reset()
        self.assertAlmostEqual(adapter.w_fast_only_norm(), 0.0, places=7)
        self.assertIsNotNone(adapter.forged_gear)
        self.assertGreater(adapter.forged_norm(), 0.0)

        adapter.clear_forged_gear()
        self.assertAlmostEqual(adapter.total_effective_norm(), 0.0, places=7)

    def test_sleep_cycle_distillation_and_inv4_cockpit_protection(self) -> None:
        model = _build_tiny_sync_ctm(303)
        freeze_model_parameters(model)
        sha_before = model_weights_sha256(model)

        smith_cfg = GearSmithConfig(
            d_model=32, d_ctx=32, n_gears=8, probe_hidden=32, router_hidden=32
        )
        smith = GearSmith(smith_cfg)
        agent = AwakeForgeAgent(
            model,
            smith,
            think_config=ThinkLoopConfig(
                feedback_mode="observation",
                infer_max_ticks=6,
                update_ticks=4,
                update_steps_per_surprise=3,
                max_retries=2,
            ),
        )
        ex = GearLangExecutor()
        rules_mut = RuleConfig.from_mutation("invert_rule_rhs")
        mut_samples = generate_dataset(
            split="m4_ut_mut",
            task_types=("logic_chain",),
            depths=(3,),
            num_samples=6,
            base_seed=5101,
            rule_variant=rules_mut,
            require_variant_divergence=True,
        )
        std_samples = generate_dataset(
            split="m4_ut_std",
            task_types=("logic_chain",),
            depths=(3,),
            num_samples=5,
            base_seed=5102,
            rule_variant=STANDARD_RULES,
        )

        out_std = agent.run_session(
            std_samples,
            ex,
            rules=STANDARD_RULES,
            session_tag="ut_std",
            day_idx=1,
            n_probe=2,
            is_standard_anchor=True,
        )
        out_mut = agent.run_session(
            mut_samples,
            ex,
            rules=rules_mut,
            session_tag="ut_mut",
            day_idx=1,
            n_probe=2,
            is_standard_anchor=False,
        )

        sleep = SleepCycle(
            model,
            smith,
            SleepConfig(steps=12, func_ticks=4, early_ticks=(2,), min_retry_acc_to_consolidate=0.0),
        )
        self.assertTrue(sleep.record_experience(out_std.experience))
        self.assertTrue(sleep.record_experience(out_mut.experience))

        report = sleep.consolidate(night_idx=1, agent=agent)
        self.assertEqual(report.steps_run, 12)
        self.assertTrue(report.base_sha256_unchanged)
        self.assertEqual(model_weights_sha256(model), sha_before)
        self.assertAlmostEqual(report.w_fast_reset_norm, 0.0, places=7)
        self.assertLess(report.loss_end, report.loss_start)


class TestRealCheckpointSleepEvolution(unittest.TestCase):
    """End-to-end Day 1 -> Night 1 -> Day 2 proof on the real M2 SyncCTM checkpoint."""

    def test_day1_struggle_sleep_day2_instant_forge_on_real_checkpoint(self) -> None:
        ckpt_path = _REPO_ROOT / "out" / "checkpoints" / "sync_ctm_seed42.pt"
        if not ckpt_path.exists():
            self.skipTest(f"Checkpoint not present at {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = SyncCTMModel.from_checkpoint(ckpt, map_location="cpu")
        freeze_model_parameters(model)
        sha_before = model_weights_sha256(model)

        smith = GearSmith(GearSmithConfig(d_model=model.config.d_model, n_gears=16, seed=42))
        agent = AwakeForgeAgent(
            model,
            smith,
            think_config=ThinkLoopConfig(feedback_mode="observation", infer_max_ticks=16),
        )
        ex = GearLangExecutor()
        rules_inv = RuleConfig.from_mutation("invert_rule_rhs")

        day1_std = generate_dataset(
            split="m4_ut_d1_std",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=8,
            base_seed=8101,
            rule_variant=STANDARD_RULES,
        )
        day1_inv = generate_dataset(
            split="m4_ut_d1_inv",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=12,
            base_seed=8102,
            rule_variant=rules_inv,
            require_variant_divergence=True,
        )
        day2_inv = generate_dataset(
            split="m4_ut_d2_inv",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=12,
            base_seed=8202,
            rule_variant=rules_inv,
            require_variant_divergence=True,
        )
        day2_std = generate_dataset(
            split="m4_ut_d2_std",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=8,
            base_seed=8201,
            rule_variant=STANDARD_RULES,
        )

        # Day 1: untrained GearSmith -> struggles initially and adapts via W_fast
        d1_std_out = agent.run_session(
            day1_std, ex, rules=STANDARD_RULES, session_tag="d1_std", day_idx=1, n_probe=2, is_standard_anchor=True
        )
        d1_inv_out = agent.run_session(
            day1_inv, ex, rules=rules_inv, session_tag="d1_inv", day_idx=1, n_probe=2
        )
        self.assertGreater(d1_inv_out.total_w_fast_updates, 0)
        self.assertGreaterEqual(d1_inv_out.retry_final_acc, 0.90)

        # Night 1: sleep consolidation distills GearSmith & resets W_fast to 0
        sleep = SleepCycle(model, smith, SleepConfig(steps=40, func_ticks=8, early_ticks=(2, 4)))
        sleep.record_experience(d1_std_out.experience)
        sleep.record_experience(d1_inv_out.experience)
        rep = sleep.consolidate(night_idx=1, agent=agent)
        self.assertTrue(rep.base_sha256_unchanged)
        self.assertAlmostEqual(rep.w_fast_reset_norm, 0.0, places=7)

        # Day 2: ZERO W_fast updates allowed -> pure one-shot forged gear must solve unseen stream!
        d2_inv_out = agent.run_session(
            day2_inv,
            ex,
            rules=rules_inv,
            session_tag="d2_inv_pure_forge",
            day_idx=2,
            n_probe=2,
            enable_w_fast=False,
        )
        d2_std_out = agent.run_session(
            day2_std,
            ex,
            rules=STANDARD_RULES,
            session_tag="d2_std_pure_forge",
            day_idx=2,
            n_probe=2,
            is_standard_anchor=True,
            enable_w_fast=False,
        )

        self.assertEqual(d2_inv_out.total_w_fast_updates, 0)
        self.assertGreaterEqual(d2_inv_out.first_try_acc, 0.90)
        self.assertLess(d2_inv_out.mean_total_ticks, d1_inv_out.mean_total_ticks)
        # INV-4: standard world preserved with exact zero forged norm and bit-exact base weights
        self.assertGreaterEqual(d2_std_out.first_try_acc, 0.95)
        self.assertEqual(d2_std_out.forged_gear_norms["total_norm"], 0.0)
        self.assertEqual(model_weights_sha256(model), sha_before)




class TestM45CoreForgingAndSensoryGate(unittest.TestCase):
    """M4.5 (T-M4.5-01) unit tests for IDEA-06 layered ΔW forging & IDEA-07 sensory gate."""

    def test_idea06_split_layer_heads_and_all_tokens_core_hook(self) -> None:
        cfg = GearSmithConfig(
            d_model=64,
            d_ctx=32,
            n_gears=8,
            core_max_norm=0.85,
            readout_max_norm=2.0,
            core_apply_mode="all_tokens",
            split_layer_heads=True,
            seed=7,
        )
        smith = GearSmith(cfg)
        self.assertFalse(cfg.ans_only_core)
        self.assertEqual(cfg.core_apply_mode, "all_tokens")

        # Synthesize non-zero probe with surprise > 0
        probes = torch.randn(1, 2, cfg.probe_feature_dim)
        probes[..., -12 + 1] = 1.0  # wall_stats surprise = 1.0
        forged = smith.forge_from_probes(probes, squeeze_single=True)
        self.assertIsNotNone(forged.core_codes)
        self.assertEqual(len(forged.core_codes_list(0)), cfg.n_gears)

        # all_tokens core_hook must modify non-ANS tokens as well, while respecting mask=0
        u = torch.randn(1, 5, 64)
        mask = torch.tensor([[True, True, True, False, False]])
        delta = forged.core_hook(mask)(u)
        self.assertGreater(float(delta[0, 0].abs().sum().item()), 0.0)
        self.assertEqual(float(delta[0, 3:].abs().sum().item()), 0.0)

        # without_readout() zeros readout while preserving core gradient flow
        core_only = forged.without_readout()
        w_c, w_r = core_only.effective_matrices()
        self.assertEqual(float(w_r.abs().sum().item()), 0.0)
        loss = w_c.pow(2).sum()
        loss.backward()
        self.assertIsNotNone(smith.router.core_code_head.weight.grad)
        self.assertGreater(float(smith.router.core_code_head.weight.grad.abs().sum().item()), 0.0)

    def test_idea06_binary_ste_layered_codes_ternary_and_bounded(self) -> None:
        cfg = GearSmithConfig(
            d_model=64,
            d_ctx=32,
            n_gears=8,
            core_max_norm=0.85,
            readout_max_norm=2.0,
            core_apply_mode="all_tokens",
            split_layer_heads=True,
            code_mode="binary_ste",
            seed=11,
        )
        smith = GearSmith(cfg)
        probes = torch.randn(1, 2, cfg.probe_feature_dim)
        probes[..., -12 + 1] = 1.0
        forged = smith.forge_from_probes(probes, code_mode="binary_ste", squeeze_single=True)
        self.assertIsNotNone(forged.core_codes)
        for val in forged.codes_list(0):
            self.assertIn(round(val, 4), (-1.0, 0.0, 1.0))
        for val in forged.core_codes_list(0):
            self.assertIn(round(val, 4), (-1.0, 0.0, 1.0))
        self.assertLessEqual(forged.norms["core_norm"], cfg.core_max_norm + 1e-4)
        self.assertLessEqual(forged.norms["readout_norm"], cfg.readout_max_norm + 1e-4)
        self.assertTrue(forged.norms["within_bounds"])

    def test_idea06_zero_surprise_gate_zeros_both_layered_branches(self) -> None:
        cfg = GearSmithConfig(
            d_model=64,
            d_ctx=32,
            n_gears=8,
            core_max_norm=0.85,
            readout_max_norm=2.0,
            core_apply_mode="all_tokens",
            split_layer_heads=True,
            seed=13,
        )
        smith = GearSmith(cfg)
        # Inflate router weights to prove structural zero-surprise gate still zeroes both layers
        with torch.no_grad():
            for p_param in smith.router.parameters():
                p_param.fill_(0.5)
        probes = torch.randn(1, 2, cfg.probe_feature_dim)
        probes[..., -12 + 1] = 0.0  # zero surprise (standard world)
        forged = smith.forge_from_probes(probes, squeeze_single=True)
        self.assertEqual(forged.norms["core_norm"], 0.0)
        self.assertEqual(forged.norms["readout_norm"], 0.0)
        self.assertEqual(forged.norms["total_norm"], 0.0)

    def test_idea06_checkpoint_roundtrip_with_split_layer_heads(self) -> None:
        cfg = GearSmithConfig(
            d_model=64,
            d_ctx=32,
            n_gears=8,
            core_max_norm=0.85,
            core_apply_mode="all_tokens",
            split_layer_heads=True,
            seed=19,
        )
        smith = GearSmith(cfg)
        ckpt = smith.to_checkpoint()
        restored = GearSmith.from_checkpoint(ckpt)
        smith.eval()
        restored.eval()
        self.assertEqual(restored.config, smith.config)
        probes = torch.randn(1, 2, cfg.probe_feature_dim)
        probes[..., -12 + 1] = 0.9
        g1 = smith.forge_from_probes(probes, squeeze_single=True)
        g2 = restored.forge_from_probes(probes, squeeze_single=True)
        wc1, wr1 = g1.effective_matrices()
        wc2, wr2 = g2.effective_matrices()
        self.assertEqual(float((wc1 - wc2).abs().max().item()), 0.0)
        self.assertEqual(float((wr1 - wr2).abs().max().item()), 0.0)

    def test_idea07_noise_gate_suppresses_isolated_spike_when_forged_and_confident(self) -> None:
        model = _build_tiny_sync_ctm()
        tcfg = ThinkLoopConfig(noise_gate=NoiseGateConfig(enabled=True))
        agent = ThinkLoopAgent(model, config=tcfg)

        # Warm up 3 confident successes with mature forged gear
        for _ in range(3):
            dec_ok = agent.evaluate_and_record_gate(
                quality_score=1.0,
                is_error_spike=False,
                certainty=0.96,
                forged_ro_norm=2.0,
                forged_core_norm=0.05,
            )
            self.assertEqual(dec_ok.reason, "no_spike")

        # 1st isolated spike -> skipped (shield >= 0.75)
        dec1 = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.90,
            forged_ro_norm=2.0,
            forged_core_norm=0.05,
        )
        self.assertTrue(dec1.skip)
        self.assertEqual(dec1.steps, 0)
        self.assertEqual(dec1.reason, "skip_forge_noise")

        # 2nd consecutive spike -> attenuated (not skipped)
        dec2 = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.80,
            forged_ro_norm=2.0,
            forged_core_norm=0.05,
        )
        self.assertFalse(dec2.skip)
        self.assertGreater(dec2.steps, 0)
        self.assertLessEqual(dec2.lr_scale, 1.0)

        # 3rd consecutive spike -> full fire (real rule shift)
        dec3 = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.70,
            forged_ro_norm=2.0,
            forged_core_norm=0.05,
        )
        self.assertFalse(dec3.skip)
        self.assertEqual(dec3.reason, "full_fire")
        self.assertEqual(dec3.steps, tcfg.update_steps_per_surprise)

    def test_idea07_noise_gate_opens_on_day1_unforged_and_steady_state_noise(self) -> None:
        model = _build_tiny_sync_ctm()
        tcfg = ThinkLoopConfig(noise_gate=NoiseGateConfig(enabled=True))
        agent = ThinkLoopAgent(model, config=tcfg)

        # Day 1 unforged (norm=0, seen=0) -> must fire full update immediately
        d_day1 = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.60,
            forged_ro_norm=0.0,
            forged_core_norm=0.0,
        )
        self.assertFalse(d_day1.skip)
        self.assertEqual(d_day1.reason, "full_fire")

        # Standard world steady state (norm=0, 6 consecutive successes -> ema_acc >= 0.80)
        agent.sleep_reset()
        for _ in range(6):
            agent.evaluate_and_record_gate(
                quality_score=1.0,
                is_error_spike=False,
                certainty=0.97,
                forged_ro_norm=0.0,
                forged_core_norm=0.0,
            )
        d_std_noise = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.85,
            forged_ro_norm=0.0,
            forged_core_norm=0.0,
        )
        self.assertTrue(d_std_noise.skip)
        self.assertEqual(d_std_noise.reason, "skip_steady_noise")

    def test_idea07_disabled_by_default_preserves_m3_behavior(self) -> None:
        model = _build_tiny_sync_ctm()
        tcfg = ThinkLoopConfig()
        self.assertFalse(tcfg.noise_gate.enabled)
        agent = ThinkLoopAgent(model, config=tcfg)
        dec = agent.evaluate_and_record_gate(
            quality_score=0.0,
            is_error_spike=True,
            certainty=0.95,
            forged_ro_norm=2.0,
            forged_core_norm=0.85,
        )
        self.assertFalse(dec.skip)
        self.assertEqual(dec.reason, "disabled")
        self.assertEqual(dec.steps, tcfg.update_steps_per_surprise)

        # sleep_reset() must clear gate state cleanly
        agent.gate_state.seen_episodes = 9
        agent.gate_state.skipped_updates = 3
        agent.sleep_reset()
        self.assertEqual(agent.gate_state.seen_episodes, 0)
        self.assertEqual(agent.gate_state.skipped_updates, 0)

    def test_idea06_layered_sleep_curriculum_allocates_core_norm_and_preserves_inv4(self) -> None:
        model = _build_tiny_sync_ctm()
        freeze_model_parameters(model)
        sha_before = model_weights_sha256(model)

        smith = GearSmith(
            GearSmithConfig(
                d_model=model.config.d_model,
                d_ctx=32,
                n_gears=8,
                core_max_norm=0.85,
                readout_max_norm=2.0,
                core_apply_mode="all_tokens",
                split_layer_heads=True,
                seed=23,
            )
        )
        ex = GearLangExecutor()
        rules_code = RuleConfig.from_mutation("swap_turns")
        ds_code = generate_dataset(
            split="m45_ut_code",
            task_types=("code_grid_stack",),
            depths=(3,),
            num_samples=6,
            base_seed=9101,
            rule_variant=rules_code,
            require_variant_divergence=True,
        )
        ds_std = generate_dataset(
            split="m45_ut_std",
            task_types=("logic_chain",),
            depths=(3,),
            num_samples=6,
            base_seed=9102,
            rule_variant=STANDARD_RULES,
        )
        agent = AwakeForgeAgent(
            model,
            smith,
            think_config=ThinkLoopConfig(
                feedback_mode="observation",
                infer_max_ticks=6,
                update_ticks=4,
                update_steps_per_surprise=3,
                core_first_warmup_steps=1,
            ),
        )
        out_std = agent.run_session(
            ds_std, ex, rules=STANDARD_RULES, session_tag="ut_std", n_probe=2, is_standard_anchor=True
        )
        out_code = agent.run_session(
            ds_code, ex, rules=rules_code, session_tag="ut_code", n_probe=2
        )

        sleep = SleepCycle(
            model,
            smith,
            SleepConfig(
                steps=12,
                func_ticks=4,
                early_ticks=(2, 3),
                min_retry_acc_to_consolidate=0.0,
                layered_core_curriculum=True,
                code_readout_l2_weight=0.60,
                code_readout_dw_scale=0.0,
                logic_core_l2_weight=1.10,
                seed=23,
            ),
        )
        sleep.record_experience(out_std.experience)
        sleep.record_experience(out_code.experience)
        rep = sleep.consolidate(night_idx=1, agent=agent)

        self.assertTrue(rep.base_sha256_unchanged)
        self.assertAlmostEqual(rep.w_fast_reset_norm, 0.0, places=7)
        self.assertEqual(model_weights_sha256(model), sha_before)

        # Verify forged code gear has core_norm > 0 while standard anchor stays 0
        out_code_after = agent.run_session(
            ds_code, ex, rules=rules_code, session_tag="ut_code_after", n_probe=2, enable_w_fast=False
        )
        self.assertGreater(out_code_after.forged_gear_norms["core_norm"], 0.0)
        self.assertTrue(out_code_after.forged_gear_norms["within_bounds"])
        self.assertEqual(out_code_after.total_w_fast_updates, 0)


if __name__ == "__main__":
    unittest.main()
