"""Lightweight contract smoke tests (<1s) for T-M0-02 BaselineOnePassModel."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from haguruma.env.gearlang import (
    ANS_ID,
    L_OUT,
    PAD_ID,
    QUERY_ID,
    RULE_ID,
    SCHEMA_VERSION,
    SEP_ID,
    VOCAB_SHA256,
    VOCAB_SIZE,
)
from haguruma.env.generator import generate_sample
from haguruma.models.baseline_onepass import (
    BaselineOnePassConfig,
    BaselineOnePassModel,
    ForwardOutput,
    build_stretched_positions,
    sample_clause_jitter_positions,
)


class TestBaselineOnePassContract(unittest.TestCase):
    """Verify INV-1 parameter budget, M0-M4 tensor contracts, RoPE invariance, and PAD safety."""

    def test_parameter_budget_and_exact_breakdown(self) -> None:
        model = BaselineOnePassModel()
        total = model.count_parameters()
        breakdown = model.parameter_breakdown()
        self.assertLessEqual(total, 500_000)
        self.assertEqual(total, 477_952)
        self.assertEqual(breakdown["total"], total)
        self.assertEqual(breakdown["prelude"], 8_448)
        self.assertEqual(breakdown["trunk"], 436_224)
        self.assertEqual(breakdown["coda"], 33_280)

    def test_prelude_coda_and_aux_shapes_up_to_len_128(self) -> None:
        torch.manual_seed(0)
        model = BaselineOnePassModel()
        model.eval()
        for seq_len in (32, 64, 109, 128):
            ids = torch.randint(1, VOCAB_SIZE, (3, seq_len), dtype=torch.long)
            ids[:, -4:] = PAD_ID
            x_emb, z_task, mask = model.encode_prelude(ids)
            self.assertEqual(tuple(x_emb.shape), (3, seq_len, 128))
            self.assertEqual(tuple(z_task.shape), (3, 128))
            self.assertEqual(tuple(mask.shape), (3, seq_len))
            self.assertTrue(torch.equal(x_emb[:, -4:, :], torch.zeros(3, 4, 128)))

            out = model(ids, return_aux=True)
            self.assertIsInstance(out, ForwardOutput)
            self.assertEqual(tuple(out.logits.shape), (3, L_OUT, VOCAB_SIZE))
            self.assertEqual(tuple(out.h_final.shape), (3, 128))
            self.assertEqual(tuple(out.aux["h_trajectory"].shape), (3, 1, 128))
            self.assertEqual(out.aux["n_ticks"], 1)

    def test_pad_invariance_and_rope_uniform_shift_invariance(self) -> None:
        torch.manual_seed(7)
        model = BaselineOnePassModel()
        model.eval()

        short_ids = torch.randint(1, VOCAB_SIZE, (2, 24), dtype=torch.long)
        padded_ids = torch.full((2, 48), PAD_ID, dtype=torch.long)
        padded_ids[:, :24] = short_ids

        logits_short = model(short_ids)
        logits_padded = model(padded_ids)
        self.assertTrue(torch.allclose(logits_short, logits_padded, atol=1e-5))

        pos_base = torch.arange(24).unsqueeze(0).expand(2, 24)
        pos_shifted = pos_base + 32
        logits_shifted = model(short_ids, position_ids=pos_shifted)
        self.assertTrue(torch.allclose(logits_short, logits_shifted, atol=1e-5))

    def test_clause_jitter_and_stretch_preserve_state_block_contiguity(self) -> None:
        # Use a real logic_chain prompt so [STATE] T F ... (8 props) sits at indices 2..10
        sample = generate_sample("logic_chain", depth=4, seed=42)
        seq = list(sample.encoded.prompt_ids)
        n = len(seq)
        ids = torch.full((1, 64), PAD_ID, dtype=torch.long)
        ids[0, :n] = torch.tensor(seq, dtype=torch.long)
        mask = ids.ne(PAD_ID)

        gen = torch.Generator().manual_seed(42)
        jp = sample_clause_jitter_positions(ids, mask, max_pos=128, prob=1.0, generator=gen)[0, :n]
        sp = build_stretched_positions(ids, mask, target_max_pos=108)[0, :n]

        # Monotonic and bounded
        self.assertTrue(bool((jp[1:] > jp[:-1]).all()))
        self.assertTrue(bool((sp[1:] > sp[:-1]).all()))
        self.assertLess(int(jp[-1].item()), 128)
        self.assertEqual(int(sp[-1].item()), 108)

        # Every step inside [BOS]..[STATE] P0..P7 (before [RULE]) MUST stay delta=1!
        rule_idx = seq.index(RULE_ID)
        for pos_vec in (jp, sp):
            diffs = pos_vec[1:rule_idx] - pos_vec[: rule_idx - 1]
            self.assertTrue(bool((diffs == 1).all()))
        # Gaps may only occur at clause boundaries
        boundary_tokens = {RULE_ID, SEP_ID, QUERY_ID, ANS_ID}
        for i in range(1, n):
            if seq[i] not in boundary_tokens:
                self.assertEqual(int((jp[i] - jp[i - 1]).item()), 1)
                self.assertEqual(int((sp[i] - sp[i - 1]).item()), 1)

    def test_checkpoint_roundtrip_strict(self) -> None:
        torch.manual_seed(123)
        cfg = BaselineOnePassConfig()
        model = BaselineOnePassModel(cfg)
        model.eval()

        payload = {
            "gearlang_schema": SCHEMA_VERSION,
            "vocab_sha256": VOCAB_SHA256,
            "model_type": cfg.model_type,
            "model_config": cfg.to_dict(),
            "state_dict": model.state_dict(),
        }
        restored = BaselineOnePassModel.from_checkpoint(payload)
        ids = torch.randint(1, VOCAB_SIZE, (2, 32), dtype=torch.long)
        self.assertTrue(torch.equal(model(ids), restored(ids)))


if __name__ == "__main__":
    unittest.main()
