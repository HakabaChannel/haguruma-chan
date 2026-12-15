"""Unit tests for canonical train/eval overlap hashing (T-M4.9-01)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from haguruma.env.gearlang import RuleConfig, episode_canonical_hash  # noqa: E402
from haguruma.env.generator import generate_dataset  # noqa: E402


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OverlapAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval_m3 = _load_script_module(
            "eval_online_adaptation",
            _REPO_ROOT / "scripts" / "eval_online_adaptation.py",
        )
        cls.day_night = _load_script_module(
            "run_day_night_cycle",
            _REPO_ROOT / "scripts" / "run_day_night_cycle.py",
        )

    def test_sample_canonical_hash_matches_blake2b_24_char(self) -> None:
        samples = generate_dataset(
            split="test_overlap_unit",
            task_types=("logic_chain", "code_grid_stack"),
            depths=(3,),
            num_samples=4,
            base_seed=1234,
        )
        for sample in samples:
            expected = episode_canonical_hash(sample.episode)
            self.assertEqual(len(expected), 24)
            self.assertEqual(self.eval_m3._sample_canonical_hash(sample), expected)
            self.assertEqual(self.day_night._sample_canonical_hash(sample), expected)

    def test_load_train_hashes_rejects_wrong_digest_length(self) -> None:
        bad_hash = "a" * 64  # SHA-256 hex instead of 24-char BLAKE2b
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_hashes.json"
            bad_path.write_text(json.dumps({"hashes": [bad_hash]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.eval_m3._load_train_hashes(bad_path)
            with self.assertRaises(ValueError):
                self.day_night._load_train_hashes(bad_path)

    def test_m3_and_m4_5_streams_have_true_zero_overlap_with_m2_train(self) -> None:
        train_hashes_path = _REPO_ROOT / "out" / "M2_train_hashes.json"
        if not train_hashes_path.exists():
            self.skipTest("out/M2_train_hashes.json not present")

        train_hashes = self.eval_m3._load_train_hashes(train_hashes_path)
        self.assertEqual(len(train_hashes), 18000)
        self.assertTrue(all(len(h) == 24 for h in train_hashes))

        # M3 7 suites x 16 = 112 samples
        m3_suites = [
            ("logic_chain", "invert_rule_rhs", (3, 5)),
            ("logic_chain", "invert_rule_rhs", (3, 5)),
            ("logic_reductio", "invert_rule_rhs", (3, 5)),
            ("logic_reductio", "invert_rule_rhs", (3, 5)),
            ("code_grid_stack", "swap_turns", (3, 4, 5)),
            ("code_grid_stack", "swap_add_sub", (3, 4, 5)),
            ("code_grid_stack", "invert_if_wall", (3, 4, 5)),
        ]
        m3_checked = 0
        m3_overlap = 0
        for s_idx, (task, preset, depths) in enumerate(m3_suites):
            samples = generate_dataset(
                split=f"m3_eval_{s_idx}",
                task_types=(task,),  # type: ignore[arg-type]
                depths=depths,
                num_samples=16,
                base_seed=9002 + s_idx * 17,
                rule_variant=RuleConfig.from_mutation(preset),  # type: ignore[arg-type]
                require_variant_divergence=True,
            )
            for s in samples:
                m3_checked += 1
                if self.eval_m3._sample_canonical_hash(s) in train_hashes:
                    m3_overlap += 1
        self.assertEqual(m3_checked, 112)
        self.assertEqual(m3_overlap, 0)

        # M4 / M4.5 3 days x 5 suites x 14 = 210 samples
        specs = self.day_night._suite_specs()
        m4_checked = 0
        m4_overlap = 0
        for day_idx in range(1, 4):
            day_data = self.day_night._build_day_datasets(
                day_idx=day_idx,
                specs=specs,
                n_total_per_suite=14,
                base_seed=42 * 100 + 7000,
            )
            for _, samples in day_data.values():
                for s in samples:
                    m4_checked += 1
                    if self.day_night._sample_canonical_hash(s) in train_hashes:
                        m4_overlap += 1
        self.assertEqual(m4_checked, 210)
        self.assertEqual(m4_overlap, 0)


if __name__ == "__main__":
    unittest.main()
