"""Unit tests for T-M1-01 RecurrentCoreModel v2, RecurrentCoreAdapter, and M2/M3/M4 hooks."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from haguruma.env.executor import GearLangExecutor
from haguruma.env.gearlang import (
    L_OUT,
    PAD_ID,
    SCHEMA_VERSION,
    VOCAB_SHA256,
    VOCAB_SIZE,
)
from haguruma.env.generator import generate_sample
from haguruma.models.baseline_onepass import BaselineOnePassModel, ForwardOutput
from haguruma.models.recurrent_core import (
    RecurrentCoreConfig,
    RecurrentCoreModel,
    apply_delta_w,
)


class TestRecurrentCoreContract(unittest.TestCase):
    """Verify INV-1/INV-2 parameter budget, RISK-01 Lyapunov stability, BPTT, and M2/M3/M4 hooks."""

    def test_parameter_budget_strictly_within_m0_baseline(self) -> None:
        m0 = BaselineOnePassModel()
        m1 = RecurrentCoreModel()
        self.assertLessEqual(m1.count_parameters(), m0.count_parameters())
        self.assertLessEqual(m1.count_parameters(), 500_000)

        bd = m1.parameter_breakdown()
        self.assertEqual(bd["total"], m1.count_parameters())
        self.assertEqual(bd["prelude_emb"], 8_448)
        self.assertGreater(bd["prelude_enc"], 0)
        self.assertGreater(bd["core"], 0)
        self.assertEqual(bd["coda"], 33_280)
        # Ensure zero training-only aux probe keys leak into RecurrentCoreModel
        for key in m1.state_dict():
            self.assertNotIn("aux_", key)
            self.assertNotIn("probe", key)

    def test_continuous_trajectory_and_capture_ticks_contract(self) -> None:
        torch.manual_seed(0)
        model = RecurrentCoreModel()
        model.eval()

        ids = torch.randint(1, VOCAB_SIZE, (3, 32), dtype=torch.long)
        ids[:, -4:] = PAD_ID
        out = model(ids, n_ticks=12, capture_ticks=[4, 8, 12], return_aux=True)

        self.assertIsInstance(out, ForwardOutput)
        self.assertEqual(tuple(out.logits.shape), (3, L_OUT, VOCAB_SIZE))
        self.assertEqual(tuple(out.h_final.shape), (3, 128))
        self.assertEqual(tuple(out.z_task.shape), (3, 128))
        self.assertEqual(out.aux["n_ticks"], 12)
        self.assertEqual(tuple(out.aux["h_trajectory"].shape), (3, 12, 128))
        self.assertEqual(tuple(out.aux["h_norms"].shape), (3, 12))
        self.assertEqual(tuple(out.aux["step_deltas"].shape), (3, 12))
        self.assertEqual(tuple(out.aux["gate_means"].shape), (3, 12))
        self.assertEqual(sorted(out.aux["logits_by_tick"].keys()), [4, 8, 12])
        self.assertNotIn("h_seq_final", out.aux)

        # Captured tick 12 must exactly match final logits, and observer probe must match
        self.assertTrue(torch.allclose(out.logits, out.aux["logits_by_tick"][12], atol=1e-6))
        probed = model.probe_trajectory_logits(out.aux["h_trajectory"])
        self.assertEqual(tuple(probed.shape), (3, 12, L_OUT, VOCAB_SIZE))
        self.assertTrue(torch.allclose(probed[:, 3], out.aux["logits_by_tick"][4], atol=1e-5))
        self.assertTrue(torch.allclose(probed[:, 7], out.aux["logits_by_tick"][8], atol=1e-5))

    def test_pad_invariance_and_rope_alibi_shift_invariance(self) -> None:
        torch.manual_seed(7)
        model = RecurrentCoreModel()
        model.eval()

        short_ids = torch.randint(1, VOCAB_SIZE, (2, 24), dtype=torch.long)
        padded_ids = torch.full((2, 48), PAD_ID, dtype=torch.long)
        padded_ids[:, :24] = short_ids

        out_short = model(short_ids, n_ticks=6, return_aux=True)
        out_padded = model(padded_ids, n_ticks=6, return_aux=True)
        self.assertTrue(torch.allclose(out_short.logits, out_padded.logits, atol=1e-5))
        self.assertTrue(
            torch.allclose(out_short.aux["h_trajectory"], out_padded.aux["h_trajectory"], atol=1e-5)
        )

        pos_base = torch.arange(24).unsqueeze(0).expand(2, 24)
        pos_shifted = pos_base + 32
        logits_shifted = model(short_ids, n_ticks=6, position_ids=pos_shifted)
        self.assertTrue(torch.allclose(out_short.logits, logits_shifted, atol=1e-4))

    def test_bptt_and_tbptt_gradients_flow_to_prelude_core_and_coda(self) -> None:
        torch.manual_seed(11)
        cfg = RecurrentCoreConfig(d_model=32, n_heads=4, n_prelude_layers=1, d_ff_prelude=32, d_ff_core=32)
        model = RecurrentCoreModel(cfg)
        model.train()

        ids = torch.randint(1, VOCAB_SIZE, (4, 24), dtype=torch.long)
        out = model(ids, n_ticks=8, bptt_steps=4, return_aux=True, return_hidden_seq=True)
        self.assertIn("h_seq_final", out.aux)
        self.assertEqual(tuple(out.aux["h_seq_final"].shape), (4, 24, 32))
        loss = out.logits.pow(2).mean() + 0.1 * out.aux["h_seq_final"].pow(2).mean()
        loss.backward()

        self.assertEqual(out.aux["bptt_steps"], 4)
        self.assertIsNotNone(model.prelude.embedding.weight.grad)
        self.assertGreater(float(model.prelude.embedding.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(model.core.sublayers[0].x_scale.grad)
        self.assertGreater(float(model.core.sublayers[0].x_scale.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(model.core.sublayers[0].conv.dw.weight.grad)
        self.assertGreater(float(model.core.sublayers[0].conv.dw.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(model.coda.head.weight.grad)
        self.assertGreater(float(model.coda.head.weight.grad.abs().sum().item()), 0.0)
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()))

    def test_step_api_and_m3_m4_delta_w_hooks(self) -> None:
        torch.manual_seed(19)
        cfg = RecurrentCoreConfig(d_model=32, n_heads=4, n_prelude_layers=1, d_ff_prelude=32, d_ff_core=32)
        model = RecurrentCoreModel(cfg)
        model.eval()

        ids = torch.randint(1, VOCAB_SIZE, (3, 20), dtype=torch.long)
        x_emb, _z, mask, pos_ids = model.encode_prelude(ids)
        h0 = model.init_latent(x_emb, mask, add_noise=False)

        h1_none, aux1 = model.step(
            h0, x_emb, tick=1, delta_w=None, attention_mask=mask, position_ids=pos_ids, return_aux=True
        )
        self.assertIn("gate_mean", aux1)
        a_zero = torch.zeros(32, 4)
        b_zero = torch.zeros(4, 32)
        h1_zero = model.step(
            h0, x_emb, tick=1, delta_w=(a_zero, b_zero), attention_mask=mask, position_ids=pos_ids
        )
        self.assertTrue(torch.allclose(h1_none, h1_zero, atol=1e-6))

        a_2d = torch.randn(32, 4, requires_grad=True)
        b_2d = torch.randn(4, 32, requires_grad=True)
        logits_base = model(ids, n_ticks=4, delta_w=None)
        logits_2d = model(ids, n_ticks=4, delta_w=(a_2d, b_2d))
        self.assertFalse(torch.allclose(logits_base, logits_2d))
        logits_2d.pow(2).mean().backward()
        self.assertIsNotNone(a_2d.grad)
        self.assertIsNotNone(b_2d.grad)
        self.assertGreater(float(a_2d.grad.abs().sum().item()), 0.0)

        a_3d = torch.randn(3, 32, 4)
        b_3d = torch.randn(3, 4, 32)
        logits_3d = model(ids, n_ticks=4, delta_w=(a_3d, b_3d))
        self.assertEqual(tuple(logits_3d.shape), (3, L_OUT, VOCAB_SIZE))
        self.assertFalse(torch.allclose(logits_base, logits_3d))

        vec = torch.randn(3, 32)
        out_vec = apply_delta_w(vec, (a_3d, b_3d))
        self.assertEqual(tuple(out_vec.shape), (3, 32))

        logits_fn = model(ids, n_ticks=4, delta_w=lambda u: 0.1 * u)
        self.assertFalse(torch.allclose(logits_base, logits_fn))

    def test_long_horizon_rollout_stability_risk01(self) -> None:
        torch.manual_seed(29)
        model = RecurrentCoreModel()
        model.eval()

        ids = torch.randint(1, VOCAB_SIZE, (2, 48), dtype=torch.long)
        out = model(ids, n_ticks=48, return_aux=True)
        norms = out.aux["h_norms"]
        self.assertTrue(bool(torch.isfinite(out.logits).all()))
        self.assertTrue(bool(torch.isfinite(norms).all()))
        # Theoretical Lyapunov envelope: ||h_t|| stays strictly bounded and plateaus at large T
        self.assertLess(float(norms.max().item()), 350.0)
        ratio_48_vs_16 = float(norms[:, 47].max().item()) / max(1e-6, float(norms[:, 15].max().item()))
        self.assertLess(ratio_48_vs_16, 1.35)

    def test_executor_trace_probes_isolated_from_model(self) -> None:
        import train_recurrent  # noqa: PLC0415

        samples = [
            generate_sample("logic_chain", depth=4, seed=101),
            generate_sample("logic_reductio", depth=4, seed=102),
            generate_sample("code_grid_stack", depth=4, seed=103),
        ]
        ds = train_recurrent.TensorGearDataset(samples, include_trace=True)
        batch = train_recurrent.collate_dynamic_pad([ds[0], ds[1], ds[2]])
        cfg = RecurrentCoreConfig(d_model=32, n_heads=4, n_prelude_layers=1, d_ff_prelude=32, d_ff_core=32)
        model = RecurrentCoreModel(cfg)
        probes = train_recurrent.ExecutorTraceProbes(d_model=32)
        out = model(batch["input_ids"], batch["attention_mask"], n_ticks=4, return_aux=True, return_hidden_seq=True)
        loss_c, loss_t, loss_code = probes.compute_trace_losses(out.aux["h_seq_final"], batch)
        for lv in (loss_c, loss_t, loss_code):
            self.assertTrue(bool(torch.isfinite(lv)))
            self.assertGreater(float(lv.item()), 0.0)

    def test_checkpoint_roundtrip_and_eval_adapter_contract(self) -> None:
        import eval_depth  # noqa: PLC0415

        torch.manual_seed(123)
        cfg = RecurrentCoreConfig(d_model=32, n_heads=4, n_prelude_layers=1, d_ff_prelude=32, d_ff_core=32)
        model = RecurrentCoreModel(cfg)
        model.eval()

        payload = {
            "checkpoint_schema": "haguruma.ckpt.v1",
            "gearlang_schema": SCHEMA_VERSION,
            "vocab_sha256": VOCAB_SHA256,
            "model_type": cfg.model_type,
            "model_config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "train_config": {"seed": 42, "t_min": 6, "t_max": 9, "bptt_steps": 9},
        }
        restored = RecurrentCoreModel.from_checkpoint(payload)
        ids = torch.randint(1, VOCAB_SIZE, (2, 32), dtype=torch.long)
        self.assertTrue(torch.allclose(model(ids, n_ticks=6), restored(ids, n_ticks=6), atol=1e-6))

        self.assertIn("recurrent", eval_depth.MODEL_REGISTRY)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "recurrent_test.pt"
            torch.save(payload, ckpt_path)
            adapter = eval_depth.MODEL_REGISTRY["recurrent"](ckpt_path)
            meta = adapter.metadata()
            self.assertEqual(meta["name"], "recurrent")
            self.assertEqual(meta["model_type"], "recurrent_core")

            mask = ids.ne(PAD_ID)
            logits_map = adapter.predict_logits(ids, mask, ticks=[2, 6])
            self.assertEqual(sorted(logits_map.keys()), [2, 6])
            self.assertEqual(tuple(logits_map[6].shape), (2, L_OUT, VOCAB_SIZE))

            samples = [
                generate_sample("code_grid_stack", depth=3, seed=10),
                generate_sample("logic_chain", depth=6, seed=11),
            ]
            eval_items = [eval_depth._eval_item_from_generated(s) for s in samples]
            walk = adapter.extract_latent_walk(eval_items, n_ticks=6, executor=GearLangExecutor())
            self.assertEqual(walk["h_trajectory"].shape, (2, 6, 32))
            self.assertEqual(walk["ok_by_tick"].shape, (2, 6))


if __name__ == "__main__":
    unittest.main()