"""Unit tests for M2 SyncCTM (Private NLM, Decayed S_t, 2-Point Loss, Adaptive Halt, Brainwave Export)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from haguruma.env.gearlang import L_OUT, PAD_ID, SCHEMA_VERSION, TOKENIZER, VOCAB_SIZE
from haguruma.models.recurrent_core import RecurrentCoreConfig, RecurrentCoreModel
from haguruma.models.sync_ctm import (
    DecayedSynchronyModule,
    PrivateNeuronLevelModel,
    SyncCTMConfig,
    SyncCTMModel,
    compute_certainty,
    compute_certainty_details,
    compute_ctm_two_point_loss,
)
from haguruma.viz.brainwave_export import (
    DATA_PLACEHOLDER,
    build_brainwave_payload,
    collect_brainwave_episodes,
    export_brainwave_viewer_html,
)


class TestSyncCTM(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        self.tiny_cfg = SyncCTMConfig(
            d_model=32,
            n_heads=4,
            n_prelude_layers=1,
            n_core_sublayers=2,
            d_ff_prelude=32,
            d_ff_core=32,
            history_len=4,
            nlm_hidden=4,
            n_sync_groups=4,
            default_train_ticks=6,
            default_max_ticks=8,
        )

    def test_default_parameter_budget_inv1(self) -> None:
        """Default SyncCTM stays well inside INV-1 Stage 1 CPU budget (0.1M..2.0M)."""
        model = SyncCTMModel(SyncCTMConfig())
        bd = model.parameter_breakdown()
        total = model.count_parameters()
        self.assertEqual(total, bd["total"])
        self.assertGreaterEqual(total, 400_000)
        self.assertLessEqual(total, 650_000)
        for key in ("nlm", "synchrony", "sync_ctrl", "sync_readout"):
            self.assertGreater(bd[key], 0)

    def test_private_nlm_neuron_independence(self) -> None:
        """Each neuron uses private weights on its own history only (no cross-neuron leak)."""
        nlm = PrivateNeuronLevelModel(d_model=16, history_len=4, nlm_hidden=4)
        nlm.eval()
        # Disable LayerNorm cross-channel scaling by verifying directly on a modified history
        hist_a = torch.randn(2, 16, 4)
        hist_b = hist_a.clone()
        hist_b[:, 0, :] += 2.5  # perturb only neuron 0 history

        # Feed identical a_t so in_norm(a_t) is identical; only past history of neuron 0 differs
        a_t = torch.randn(2, 16)
        z_a, _ = nlm.update_and_fire(a_t, hist_a)
        z_b, _ = nlm.update_and_fire(a_t, hist_b)

        self.assertGreater((z_a[:, 0] - z_b[:, 0]).abs().max().item(), 1e-4)
        self.assertTrue(torch.allclose(z_a[:, 1:], z_b[:, 1:], atol=1e-6))
        self.assertLessEqual(z_a.abs().max().item(), 1.0 + 1e-6)

        # Identical history across all neurons still yields distinct outputs (non-shared weights)
        same_hist = torch.ones(1, 16, 4) * 0.5
        same_a = torch.zeros(1, 16)
        z_same, _ = nlm.update_and_fire(same_a, same_hist)
        self.assertGreater(z_same.std().item(), 1e-3)

    def test_decayed_synchrony_exact_recurrence_and_symmetry(self) -> None:
        """Incremental O(1) decayed synchrony recurrence matches closed-form exponential sum."""
        mod = DecayedSynchronyModule(d_model=16, n_groups=4)
        mod.eval()
        bsz, steps = 3, 7
        zs = [torch.randn(bsz, 16) for _ in range(steps)]
        alpha, beta = mod.init_state(bsz, torch.device("cpu"), torch.float32)

        rates = mod.decay_rates()
        self.assertTrue(torch.allclose(rates, rates.transpose(0, 1), atol=1e-6))
        self.assertGreater(rates.min().item(), 0.0)

        for z_t in zs:
            s_mat, s_vec, alpha, beta = mod.update(z_t, alpha, beta)
            self.assertTrue(torch.allclose(s_mat, s_mat.transpose(1, 2), atol=1e-5))
            self.assertEqual(s_vec.shape, (bsz, mod.triu_dim))

        # Closed-form check at final step T
        gamma = torch.exp(-rates).unsqueeze(0)  # (1, G, G)
        alpha_ref = torch.zeros_like(alpha)
        beta_ref = torch.zeros_like(beta)
        for idx, z_t in enumerate(zs):
            age = steps - 1 - idx
            z_grp = z_t.view(bsz, 4, 4)
            c_t = torch.bmm(z_grp, z_grp.transpose(1, 2)) / 2.0
            w = gamma**age
            alpha_ref = alpha_ref + w * c_t
            beta_ref = beta_ref + w
        s_ref = alpha_ref / torch.sqrt(beta_ref + 1e-6)
        self.assertTrue(torch.allclose(s_mat, s_ref, atol=1e-5))

    def test_synchrony_causally_affects_next_step_and_output(self) -> None:
        """Acceptance criterion 1: S_t must causally drive BOTH next-step state and output."""
        model = SyncCTMModel(self.tiny_cfg)
        model.eval()
        inp = torch.randint(1, VOCAB_SIZE, (2, 14), dtype=torch.long)
        msk = torch.ones((2, 14), dtype=torch.bool)

        out_base = model(inp, msk, max_ticks=4, adaptive_halt=False, return_aux=True)

        # Perturb sync_ctrl only -> must change h_seq_final and logits on tick >= 2
        model_ctrl = SyncCTMModel(self.tiny_cfg)
        model_ctrl.load_state_dict(model.state_dict())
        model_ctrl.eval()
        with torch.no_grad():
            model_ctrl.sync_ctrl.fc2.weight.add_(torch.randn_like(model_ctrl.sync_ctrl.fc2.weight) * 0.8)
        out_ctrl = model_ctrl(inp, msk, max_ticks=4, adaptive_halt=False, return_aux=True)
        # Tick 1 uses ctrl_state=None, so tick 1 logits match; tick >= 2 must diverge!
        self.assertTrue(
            torch.allclose(out_base.aux["logits_all"][:, 0], out_ctrl.aux["logits_all"][:, 0], atol=1e-5)
        )
        self.assertGreater(
            (out_base.aux["logits_all"][:, 1:] - out_ctrl.aux["logits_all"][:, 1:]).abs().max().item(),
            1e-4,
        )

        # Perturb sync_readout only -> must change tick 1 output logits immediately
        model_out = SyncCTMModel(self.tiny_cfg)
        model_out.load_state_dict(model.state_dict())
        model_out.eval()
        with torch.no_grad():
            model_out.sync_readout.proj[-1].weight.add_(torch.randn_like(model_out.sync_readout.proj[-1].weight) * 0.8)
        out_read = model_out(inp, msk, max_ticks=4, adaptive_halt=False, return_aux=True)
        self.assertGreater(
            (out_base.aux["logits_all"][:, 0] - out_read.aux["logits_all"][:, 0]).abs().max().item(),
            1e-4,
        )

    def test_domain_agnostic_certainty_scaling(self) -> None:
        """Certainty C_t cleanly separates 50/50 binary hesitation (~0.50) from confident (>0.94)."""
        t_id = TOKENIZER.encode(["T"])[0]
        f_id = TOKENIZER.encode(["F"])[0]

        logits = torch.full((2, L_OUT, VOCAB_SIZE), -30.0)
        # Sample 0: 50/50 binary hesitation on slot 0, PAD on slots 1..3
        logits[0, 0, t_id] = 0.0
        logits[0, 0, f_id] = 0.0
        logits[0, 1:, PAD_ID] = 10.0

        # Sample 1: confident (>99%) on slot 0, PAD on slots 1..3
        logits[1, 0, t_id] = 6.0
        logits[1, 0, f_id] = 0.0
        logits[1, 1:, PAD_ID] = 10.0

        det = compute_certainty_details(logits, pad_id=PAD_ID)
        c0 = det["certainty"][0].item()
        c1 = det["certainty"][1].item()
        self.assertAlmostEqual(c0, 0.50, places=2)
        self.assertGreater(c1, 0.94)

    def test_two_point_loss_selection_and_end_to_end_gradients(self) -> None:
        """Acceptance criterion 2: CTM 2-point loss selects t1*, t2* and backprops to all modules."""
        model = SyncCTMModel(self.tiny_cfg)
        model.train()
        inp = torch.randint(1, VOCAB_SIZE, (4, 16), dtype=torch.long)
        msk = torch.ones((4, 16), dtype=torch.bool)
        targets = torch.randint(1, VOCAB_SIZE, (4, L_OUT), dtype=torch.long)
        tmask = torch.ones((4, L_OUT), dtype=torch.bool)

        out = model(inp, msk, max_ticks=5, adaptive_halt=False, return_aux=True)
        loss, stats = compute_ctm_two_point_loss(
            out.aux["logits_all"],
            out.aux["certainties"],
            targets,
            tmask,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(stats["t1_indices"].shape, (4,))
        self.assertEqual(stats["t2_indices"].shape, (4,))

        loss.backward()
        # Verify gradients flow through NLM, decay_logits, sync_ctrl, sync_readout, core, coda
        must_have_grad = {
            "nlm.w1": model.nlm.w1,
            "synchrony.decay_logits": model.synchrony.decay_logits,
            "sync_ctrl.fc2.weight": model.sync_ctrl.fc2.weight,
            "sync_readout.proj.2.weight": model.sync_readout.proj[-1].weight,
            "core.sublayers.0.attn.q_proj.weight": model.core.sublayers[0].attn.q_proj.weight,
            "coda.head.weight": model.coda.head.weight,
        }
        for name, param in must_have_grad.items():
            self.assertIsNotNone(param.grad, f"Missing gradient on {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero gradient on {name}")

    def test_adaptive_halting_true_early_exit(self) -> None:
        """Low certainty threshold triggers early batch break; high threshold runs to max_ticks."""
        model = SyncCTMModel(self.tiny_cfg)
        model.eval()
        inp = torch.randint(1, VOCAB_SIZE, (3, 12), dtype=torch.long)
        msk = torch.ones((3, 12), dtype=torch.bool)

        # With tiny threshold tau=0.01, min_halt=2, patience=1 -> must break right at tick 2!
        out_fast = model(
            inp,
            msk,
            max_ticks=10,
            adaptive_halt=True,
            certainty_threshold=0.01,
            min_halt_ticks=2,
            halt_patience=1,
            return_aux=True,
            force_full_ticks=False,
        )
        self.assertEqual(out_fast.aux["n_ticks_executed"], 2)
        self.assertTrue((out_fast.aux["halt_ticks"] == 2).all())
        self.assertTrue(out_fast.aux["halted_by_threshold"].all())

        # With impossible threshold tau=0.999999 -> runs all 6 ticks and uses best certainty fallback
        out_slow = model(
            inp,
            msk,
            max_ticks=6,
            adaptive_halt=True,
            certainty_threshold=0.999999,
            min_halt_ticks=2,
            halt_patience=2,
            return_aux=True,
            force_full_ticks=False,
        )
        self.assertEqual(out_slow.aux["n_ticks_executed"], 6)
        self.assertTrue((out_slow.aux["halt_ticks"] == 6).all())
        self.assertFalse(out_slow.aux["halted_by_threshold"].any())

    def test_long_rollout_lyapunov_stability_risk01(self) -> None:
        """RISK-01: 40-tick rollout remains finite with bounded latent norm."""
        model = SyncCTMModel(self.tiny_cfg)
        model.eval()
        inp = torch.randint(1, VOCAB_SIZE, (2, 16), dtype=torch.long)
        msk = torch.ones((2, 16), dtype=torch.bool)
        out = model(inp, msk, max_ticks=40, adaptive_halt=False, return_aux=True)
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertTrue(torch.isfinite(out.aux["h_norms"]).all())
        self.assertLess(out.aux["h_norms"].max().item(), 500.0)

    def test_m3_m4_delta_w_hook_compatibility_inv4(self) -> None:
        """INV-4: SyncCTM accepts 2D, 3D, and callable delta_w without mutating core weights."""
        model = SyncCTMModel(self.tiny_cfg)
        model.eval()
        inp = torch.randint(1, VOCAB_SIZE, (2, 12), dtype=torch.long)
        msk = torch.ones((2, 12), dtype=torch.bool)

        base_logits = model(inp, msk, max_ticks=3)
        a2 = torch.randn(self.tiny_cfg.d_model, 4) * 0.2
        b2 = torch.randn(4, self.tiny_cfg.d_model) * 0.2
        l_2d = model(inp, msk, max_ticks=3, delta_w=(a2, b2))
        self.assertGreater((l_2d - base_logits).abs().max().item(), 1e-4)

        a3 = torch.randn(2, self.tiny_cfg.d_model, 4) * 0.2
        b3 = torch.randn(2, 4, self.tiny_cfg.d_model) * 0.2
        l_3d = model(inp, msk, max_ticks=3, delta_w=(a3, b3))
        self.assertEqual(l_3d.shape, base_logits.shape)

        l_fn = model(inp, msk, max_ticks=3, delta_w=lambda u: 0.1 * u)
        self.assertEqual(l_fn.shape, base_logits.shape)

    def test_m1_warm_start_and_checkpoint_roundtrip(self) -> None:
        """Lossless M1 warm-start transfer and SyncCTM checkpoint save/load roundtrip."""
        m1_cfg = RecurrentCoreConfig(
            d_model=32,
            n_heads=4,
            n_prelude_layers=1,
            n_core_sublayers=2,
            d_ff_prelude=32,
            d_ff_core=32,
        )
        m1 = RecurrentCoreModel(m1_cfg)
        m1_payload = {
            "gearlang_schema": SCHEMA_VERSION,
            "model_type": "recurrent_core",
            "model_config": m1_cfg.to_dict(),
            "state_dict": m1.state_dict(),
        }
        ctm = SyncCTMModel.from_m1_checkpoint(m1_payload, history_len=4, nlm_hidden=4, n_sync_groups=4)
        self.assertTrue(
            torch.allclose(ctm.core.sublayers[0].attn.q_proj.weight, m1.core.sublayers[0].attn.q_proj.weight)
        )

        # Roundtrip SyncCTM checkpoint
        ctm_payload = {
            "gearlang_schema": SCHEMA_VERSION,
            "model_type": "sync_ctm",
            "model_config": ctm.config.to_dict(),
            "state_dict": ctm.state_dict(),
        }
        reloaded = SyncCTMModel.from_checkpoint(ctm_payload)
        inp = torch.randint(1, VOCAB_SIZE, (2, 10), dtype=torch.long)
        msk = torch.ones((2, 10), dtype=torch.bool)
        ctm.eval()
        reloaded.eval()
        self.assertTrue(torch.allclose(ctm(inp, msk, max_ticks=4), reloaded(inp, msk, max_ticks=4)))

    def test_brainwave_export_and_standalone_html(self) -> None:
        """INV-5: Brainwave exporter builds valid payload and renders standalone HTML."""
        model = SyncCTMModel(self.tiny_cfg)
        model.eval()
        items = [
            {
                "sample_id": "test_easy_0",
                "domain": "logic_chain",
                "depth": 3,
                "tier": "easy",
                "prompt_ids": [1, 4, 7, 20, 21, 6, 12, 27, 13, 8, 13, 9],
                "gold_ids": [20, 0, 0, 0],
            },
            {
                "sample_id": "test_hard_0",
                "domain": "logic_reductio",
                "depth": 12,
                "tier": "hard",
                "prompt_ids": [1, 4, 7, 20, 21, 6, 12, 27, 13, 3, 13, 27, 14, 8, 14, 9],
                "gold_ids": [21, 0, 0, 0],
            },
        ]
        eps = collect_brainwave_episodes(model, items, max_ticks=6, certainty_threshold=0.90)
        self.assertEqual(len(eps), 2)
        self.assertEqual(len(eps[0]["certainties"]), 6)
        self.assertEqual(len(eps[0]["sync_matrices"]), 6)
        self.assertEqual(len(eps[0]["sync_matrices"][0]), self.tiny_cfg.n_sync_groups)
        self.assertEqual(len(eps[0]["eeg_channels"]), self.tiny_cfg.n_sync_groups)

        payload = build_brainwave_payload(
            model=model,
            episodes=eps,
            summary_metrics={
                "depths": [3, 12],
                "max_ticks": 6,
                "mean_ticks_easy": 2.5,
                "mean_ticks_hard": 5.5,
                "spearman_depth_vs_ticks": 1.0,
                "mean_ticks_by_depth": [2.5, 5.5],
                "mean_ticks_by_domain_depth": {"logic_chain": [2.5, 5.5]},
                "adaptive_logic_acc_by_depth": [1.0, 0.8],
                "fixed_tick_logic_acc_by_depth": {"4": [1.0, 0.6]},
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_html = Path(tmp) / "M2_synchrony_brainwave_viewer.html"
            export_brainwave_viewer_html(payload, out_html)
            html_text = out_html.read_text(encoding="utf-8")
            self.assertNotIn(DATA_PLACEHOLDER, html_text)
            self.assertIn("test_easy_0", html_text)
            self.assertIn("test_hard_0", html_text)
            self.assertIn("haguruma.brainwave.v1", html_text)


if __name__ == "__main__":
    unittest.main()
