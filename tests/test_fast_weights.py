"""Unit & invariant tests for M3 Fast Weights and Surprise-Gated ThinkLoop (T-M3-01).

Run with:
    python -m unittest discover -s tests -p "test_*.py"
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from haguruma.agent.think_loop import (
    ConsolidationRecord,
    ThinkLoopAgent,
    ThinkLoopConfig,
)
from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import PAD_ID, RuleConfig, STANDARD_RULES
from haguruma.env.generator import generate_dataset
from haguruma.models.fast_weights import (
    DualFastWeightAdapter,
    DualFastWeightsConfig,
    FastWeightAdapter,
    FastWeightsConfig,
    compute_delta_w_geometry,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.sync_ctm import SyncCTMConfig, SyncCTMModel


def _build_tiny_sync_ctm(seed: int = 1234) -> SyncCTMModel:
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


class TestFastWeightAdapter(unittest.TestCase):
    def test_zero_init_bit_exact_equivalence_to_base_model(self) -> None:
        model = _build_tiny_sync_ctm(101)
        freeze_model_parameters(model)
        adapter = DualFastWeightAdapter(DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2))

        self.assertAlmostEqual(adapter.norm_value(), 0.0, places=7)
        self.assertAlmostEqual(adapter.core_norm(), 0.0, places=7)
        self.assertAlmostEqual(adapter.readout_norm(), 0.0, places=7)
        self.assertEqual(adapter.count_parameters(), 2 * 32 * 2 + 2 * 32 * 2)

        x = torch.randint(1, 20, (2, 10))
        msk = torch.ones_like(x, dtype=torch.bool)
        with torch.no_grad():
            base_out = model(x, msk, max_ticks=4, delta_w=None, adaptive_halt=True, return_aux=True)
            adapt_out = model(
                x, msk, max_ticks=4, delta_w=adapter.core_hook(msk), adaptive_halt=True, return_aux=True
            )
            adapt_logits = model.coda(adapter.apply_readout(adapt_out.h_final))

        self.assertTrue(torch.equal(base_out.logits, adapt_logits))
        self.assertTrue(torch.equal(base_out.h_final, adapt_out.h_final))

    def test_exact_frobenius_norm_and_risk02_projection_bound(self) -> None:
        fw = FastWeightAdapter(FastWeightsConfig(d_model=32, rank=4, alpha=1.25, max_norm=0.75, seed=7))
        with torch.no_grad():
            fw.A.copy_(torch.randn_like(fw.A) * 3.0)
            fw.B.copy_(torch.randn_like(fw.B) * 2.0)

        fast_norm = float(fw.effective_frobenius_norm().item())
        dense_norm = float(torch.linalg.norm(fw.effective_matrix(), ord="fro").item())
        self.assertAlmostEqual(fast_norm, dense_norm, places=4)
        self.assertGreater(fast_norm, 0.75)

        projected = fw.project_norm()
        self.assertLessEqual(projected, 0.75 + 1e-5)
        self.assertAlmostEqual(projected, 0.75, places=4)
        dense_after = float(torch.linalg.norm(fw.effective_matrix(), ord="fro").item())
        self.assertLessEqual(dense_after, 0.75 + 1e-5)

        # DualFastWeightAdapter enforces both core and readout caps independently
        dual = DualFastWeightAdapter(
            DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2, core_max_norm=0.3, readout_max_norm=1.5)
        )
        with torch.no_grad():
            dual.core.A.fill_(5.0)
            dual.readout.A.fill_(5.0)
        c_n, r_n = dual.project_norm()
        self.assertLessEqual(c_n, 0.3 + 1e-5)
        self.assertLessEqual(r_n, 1.5 + 1e-5)
        self.assertLessEqual(dual.norm_value(), dual.max_total_norm() + 1e-5)

    def test_ans_hook_modifies_only_last_valid_token(self) -> None:
        fw = FastWeightAdapter(FastWeightsConfig(d_model=16, rank=2, max_norm=1.0, seed=11))
        with torch.no_grad():
            fw.A.copy_(torch.randn_like(fw.A))

        u = torch.randn(2, 6, 16)
        mask = torch.tensor(
            [
                [True, True, True, True, False, False],
                [True, True, True, True, True, True],
            ],
            dtype=torch.bool,
        )
        delta = fw.make_ans_hook(mask)(u)
        self.assertEqual(delta.shape, u.shape)
        # Non-ANS positions must remain strictly zero
        self.assertTrue(torch.equal(delta[0, :3], torch.zeros(3, 16)))
        self.assertTrue(torch.equal(delta[0, 4:], torch.zeros(2, 16)))
        self.assertTrue(torch.equal(delta[1, :5], torch.zeros(5, 16)))
        # ANS positions (idx 3 for row 0, idx 5 for row 1) must be non-zero
        self.assertGreater(float(delta[0, 3].abs().sum().item()), 1e-4)
        self.assertGreater(float(delta[1, 5].abs().sum().item()), 1e-4)

    def test_decay_and_deterministic_reset(self) -> None:
        fw = FastWeightAdapter(FastWeightsConfig(d_model=24, rank=3, max_norm=2.0, decay=0.5, seed=99))
        b_init = fw.B.detach().clone()
        with torch.no_grad():
            fw.A.copy_(torch.randn_like(fw.A) * 0.2)
        n_before = fw.norm_value()
        n_after = fw.apply_decay(0.5)
        self.assertAlmostEqual(n_after, n_before * 0.5, places=5)

        fw.reset()
        self.assertAlmostEqual(fw.norm_value(), 0.0, places=7)
        self.assertEqual(fw.update_count, 0)
        self.assertTrue(torch.equal(fw.B, b_init))

    def test_delta_w_geometry_diagnostics(self) -> None:
        torch.manual_seed(55)
        d1 = {"core": (torch.randn(16, 2), torch.randn(2, 16)), "readout": (torch.randn(16, 2), torch.randn(2, 16))}
        d2 = {"core": (torch.randn(16, 2), torch.randn(2, 16)), "readout": (torch.randn(16, 2), torch.randn(2, 16))}
        geom = compute_delta_w_geometry({"rule_a": d1, "rule_b": d2})
        self.assertEqual(geom["rules"], ["rule_a", "rule_b"])
        self.assertAlmostEqual(geom["pairwise_cosine_similarity"]["rule_a"]["rule_a"], 1.0, places=4)
        self.assertAlmostEqual(
            geom["pairwise_cosine_similarity"]["rule_a"]["rule_b"],
            geom["pairwise_cosine_similarity"]["rule_b"]["rule_a"],
            places=4,
        )
        self.assertGreaterEqual(geom["effective_ranks"]["rule_a"], 1.0)
        self.assertLessEqual(geom["effective_ranks"]["rule_a"], 4.0 + 1e-3)


class TestThinkLoopInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _build_tiny_sync_ctm(2026)
        self.ex = GearLangExecutor()
        self.rules = RuleConfig.from_mutation("invert_rule_rhs")
        self.samples = generate_dataset(
            split="unit_test_mut",
            task_types=("logic_chain",),
            depths=(3,),
            num_samples=4,
            base_seed=4242,
            rule_variant=self.rules,
            require_variant_divergence=True,
        )

    def test_inv4_base_weights_strictly_frozen_and_sleep_reset_bit_exact(self) -> None:
        sha_before = model_weights_sha256(self.model)
        x = torch.tensor([self.samples[0].encoded.prompt_ids], dtype=torch.long)
        msk = torch.ones_like(x, dtype=torch.bool)
        with torch.no_grad():
            base_logits_before = self.model(x, msk, max_ticks=6, adaptive_halt=True)

        agent = ThinkLoopAgent(
            self.model,
            DualFastWeightAdapter(DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2)),
            ThinkLoopConfig(
                feedback_mode="observation",
                max_retries=2,
                infer_max_ticks=6,
                update_ticks=4,
                update_steps_per_surprise=3,
            ),
        )
        outcome = agent.run_stream(
            self.samples,
            self.ex,
            rules=self.rules,
            session_tag="unit_obs",
            collect_trajectory_indices={0},
        )
        self.assertGreater(agent.adapter.norm_value(), 0.0)
        self.assertGreater(agent.adapter.update_count, 0)

        # Every base model parameter must remain untouched and requires_grad=False
        for p in self.model.parameters():
            self.assertFalse(p.requires_grad)
        sha_after = model_weights_sha256(self.model)
        self.assertEqual(sha_before, sha_after)

        # ConsolidationRecord M4 contract check
        rec: ConsolidationRecord = outcome.consolidation
        self.assertEqual(rec.rule_name, "invert_rule_rhs")
        self.assertEqual(rec.z_task_summary.shape, (32,))
        self.assertIn("core", rec.delta_w_pairs)
        self.assertIn("readout", rec.delta_w_pairs)
        meta_json = json.dumps(rec.to_metadata_dict())
        self.assertIn("invert_rule_rhs", meta_json)

        # Sleep reset restores bit-exact base predictions
        agent.sleep_reset()
        self.assertAlmostEqual(agent.adapter.norm_value(), 0.0, places=7)
        with torch.no_grad():
            out_reset = self.model(
                x, msk, max_ticks=6, delta_w=agent.adapter.core_hook(msk), adaptive_halt=True, return_aux=True
            )
            logits_reset = self.model.coda(agent.adapter.apply_readout(out_reset.h_final))
        self.assertTrue(torch.equal(base_logits_before, logits_reset))

    def test_zero_surprise_triggers_zero_updates(self) -> None:
        agent = ThinkLoopAgent(
            self.model,
            DualFastWeightAdapter(DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2)),
            ThinkLoopConfig(feedback_mode="surprise_only", max_retries=3, infer_max_ticks=6, update_ticks=4),
        )
        # Create an executor wrapper that always confirms ok=True, surprise=0.0
        class _AlwaysOkExecutor(GearLangExecutor):
            def evaluate(self, compiled, pred_tokens_or_ids, mode="final_state", rules=None):  # type: ignore[override]
                return {
                    "ok": True,
                    "error_code": None,
                    "step_failed": None,
                    "surprise": 0.0,
                    "trace": [],
                }

        ep = agent.solve_episode(self.samples[0], _AlwaysOkExecutor(), rules=self.rules)
        self.assertTrue(ep.first_try_ok)
        self.assertEqual(ep.total_update_steps, 0)
        self.assertEqual(len(ep.attempts), 1)
        self.assertAlmostEqual(agent.adapter.norm_value(), 0.0, places=7)
        self.assertEqual(agent.adapter.update_count, 0)

    def test_surprise_only_updates_without_reading_gold_tokens(self) -> None:
        agent = ThinkLoopAgent(
            self.model,
            DualFastWeightAdapter(DualFastWeightsConfig(d_model=32, core_rank=2, readout_rank=2)),
            ThinkLoopConfig(
                feedback_mode="surprise_only",
                max_retries=3,
                infer_max_ticks=6,
                update_ticks=4,
                update_steps_per_surprise=5,
                readout_lr=0.12,
            ),
        )
        ep = agent.solve_episode(
            self.samples[0], self.ex, rules=self.rules, collect_trajectory=True
        )
        # Confirm working memory never stores gold target IDs in surprise_only mode
        for item in agent._working_memory:
            self.assertIsNone(item.observed_target_ids)
        # If attempt 1 failed, surprise > 0 must have triggered bounded updates & trajectory capture
        if not ep.first_try_ok:
            self.assertGreater(ep.peak_surprise, 0.0)
            self.assertGreater(ep.total_update_steps, 0)
            self.assertGreater(agent.adapter.norm_value(), 0.0)
            self.assertIsNotNone(ep.attempts[0].nlm_trajectory)
            self.assertIsNotNone(ep.attempts[0].h_out_trajectory)


class TestRealCheckpointOnlineAdaptation(unittest.TestCase):
    """Integration gate on the real trained M2 SyncCTM checkpoint (if present)."""

    CKPT_PATH = _REPO_ROOT / "out" / "checkpoints" / "sync_ctm_seed42.pt"

    @unittest.skipUnless(CKPT_PATH.exists(), "Real M2 checkpoint not present in out/checkpoints/")
    def test_real_sync_ctm_adapts_and_preserves_inv4(self) -> None:
        ckpt = torch.load(self.CKPT_PATH, map_location="cpu", weights_only=False)
        model = SyncCTMModel.from_checkpoint(ckpt)
        freeze_model_parameters(model)
        sha_before = model_weights_sha256(model)

        ex = GearLangExecutor()
        rules = RuleConfig.from_mutation("invert_rule_rhs")
        mut_samples = generate_dataset(
            split="test_m3_int_mut",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=8,
            base_seed=9101,
            rule_variant=rules,
            require_variant_divergence=True,
        )
        std_logic = generate_dataset(
            split="test_m3_int_std_l",
            task_types=("logic_chain",),
            depths=(3, 5),
            num_samples=6,
            base_seed=9102,
            rule_variant=STANDARD_RULES,
        )
        std_code = generate_dataset(
            split="test_m3_int_std_c",
            task_types=("code_grid_stack",),
            depths=(3, 4),
            num_samples=6,
            base_seed=9103,
            rule_variant=STANDARD_RULES,
        )

        # Pure surprise_only adaptation (ZERO gold label access!)
        agent = ThinkLoopAgent(
            model,
            DualFastWeightAdapter(DualFastWeightsConfig(d_model=model.config.d_model)),
            ThinkLoopConfig(feedback_mode="surprise_only"),
        )
        stream = agent.run_stream(
            mut_samples, ex, rules=rules, session_tag="int_surprise_only"
        )
        # Base starts at 0% on invert_rule_rhs d=(3,5); after 2-3 surprises late 1st-try should jump sharply
        self.assertGreaterEqual(stream.consolidation.first_try_acc_late, 0.75)
        self.assertGreaterEqual(stream.consolidation.retry_final_acc, 0.85)
        self.assertLessEqual(agent.adapter.core_norm(), agent.adapter.core.max_norm + 1e-4)
        self.assertLessEqual(agent.adapter.readout_norm(), agent.adapter.readout.max_norm + 1e-4)

        # Cross-domain non-collapse: Code has 0% SYNTAX_ERR while Logic W_fast is attached
        for s in std_code:
            inp = torch.tensor([s.encoded.prompt_ids], dtype=torch.long)
            msk = torch.ones_like(inp, dtype=torch.bool)
            with torch.no_grad():
                out = model(inp, msk, max_ticks=16, delta_w=agent.adapter.core_hook(msk), adaptive_halt=True, return_aux=True)
                pred = model.coda(agent.adapter.apply_readout(out.h_final))[0].argmax(dim=-1).tolist()
            ev = ex.evaluate(s.compiled, pred, rules=STANDARD_RULES)
            self.assertNotEqual(ev["error_code"], "SYNTAX_ERR")

        # Base SHA-256 unchanged & sleep_reset restores 100% standard Logic
        self.assertEqual(sha_before, model_weights_sha256(model))
        agent.sleep_reset()
        std_ok = 0
        for s in std_logic:
            ep = agent.solve_episode(s, ex, rules=STANDARD_RULES)
            std_ok += int(ep.first_try_ok)
            self.assertEqual(ep.total_update_steps, 0)
        self.assertEqual(std_ok, len(std_logic))


if __name__ == "__main__":
    unittest.main()
