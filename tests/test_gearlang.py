"""Unit tests, anti-shortcut sanity gates, and <1ms performance benchmark for GearLang v0.1.

Verification command:
    python -m unittest discover -s tests -p "test_*.py"
"""

from __future__ import annotations

from pathlib import Path
import random
import statistics
import sys
import time
import unittest

# Allow `python -m unittest discover -s tests -p "test_*.py"` without extra PYTHONPATH
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from haguruma.env.executor import GearLangExecutor, evaluate_output, solve_task
from haguruma.env.gearlang import (
    AssertClause,
    AssignRule,
    AtomicOp,
    BlockStmt,
    CodeEpisode,
    CodeTarget,
    Coord,
    Direction,
    GearLangDecodeError,
    GearLangSyntaxError,
    GearLangTokenError,
    GridState,
    ID_TO_TOKEN,
    IfStmt,
    L_OUT,
    LiteralRef,
    LogicEpisode,
    MAX_SEQ_LEN,
    RepeatStmt,
    RuleConfig,
    SCHEMA_VERSION,
    STANDARD_RULES,
    TOKENIZER,
    TOKEN_TO_ID,
    TRAIN_MAX_SEQ_LEN,
    TaskType,
    TruthValue,
    VOCAB_SIZE,
    parse_tokens,
    schema_manifest,
    serialize_episode,
    serialize_prompt,
    validate_episode,
)
from haguruma.env.generator import (
    FULL_SUPPORTED_DEPTHS,
    generate_dataset,
    generate_sample,
    render_samples_report,
)


class TestGearLangVocabAndSchema(unittest.TestCase):
    """Category 1: Vocabulary bounds, schema contract, and lossless roundtrip."""

    def test_schema_and_vocab_bounds(self) -> None:
        self.assertEqual(SCHEMA_VERSION, "gearlang_v0.1")
        self.assertEqual(VOCAB_SIZE, 64)
        self.assertLessEqual(len(ID_TO_TOKEN), 64)
        self.assertEqual(len(ID_TO_TOKEN), VOCAB_SIZE)
        self.assertEqual(len(set(ID_TO_TOKEN)), VOCAB_SIZE)
        manifest = schema_manifest()
        self.assertEqual(manifest["schema_version"], "gearlang_v0.1")
        self.assertEqual(manifest["l_out"], L_OUT)

    def test_tokenizer_full_roundtrip(self) -> None:
        all_ids = TOKENIZER.encode(ID_TO_TOKEN)
        self.assertEqual(all_ids, list(range(VOCAB_SIZE)))
        decoded = TOKENIZER.decode(all_ids, strip_pad=False)
        self.assertEqual(tuple(decoded), ID_TO_TOKEN)

        with self.assertRaises(GearLangTokenError):
            TOKENIZER.encode(["UNKNOWN_TOKEN"])
        with self.assertRaises(GearLangTokenError):
            TOKENIZER.decode([999])

    def test_target_slot_encoding_and_decoding(self) -> None:
        l_ids, l_mask = TOKENIZER.encode_target(TruthValue.CONTRA)
        self.assertEqual(len(l_ids), L_OUT)
        self.assertEqual(l_mask, (True, False, False, False))
        self.assertEqual(TOKENIZER.decode_target(l_ids, TaskType.LOGIC), TruthValue.CONTRA)

        c_target = CodeTarget(pos=Coord(5, 2), direction=Direction.W, r0=14)
        c_ids, c_mask = TOKENIZER.encode_target(c_target)
        self.assertEqual(len(c_ids), L_OUT)
        self.assertEqual(c_mask, (True, True, True, True))
        self.assertEqual(TOKENIZER.decode_target(c_ids, TaskType.CODE), c_target)

        with self.assertRaises(GearLangDecodeError):
            TOKENIZER.decode_target([TOKEN_TO_ID["FWD"]], TaskType.LOGIC)
        with self.assertRaises(GearLangDecodeError):
            TOKENIZER.decode_target([TOKEN_TO_ID["9"], TOKEN_TO_ID["0"], TOKEN_TO_ID["N"], TOKEN_TO_ID["0"]], TaskType.CODE)

    def test_parse_serialize_roundtrip_both_domains(self) -> None:
        for task_type in ("logic_chain", "logic_reductio", "code_grid_stack"):
            sample = generate_sample(task_type, depth=6, seed=101)  # type: ignore[arg-type]
            toks = serialize_episode(sample.episode)
            reparsed = parse_tokens(toks, require_answer=True)
            self.assertEqual(reparsed, sample.episode)
            self.assertEqual(validate_episode(reparsed), [])

    def test_design_spec_alias_compat(self) -> None:
        # Accepts human-readable `;` and `WALL_2_2` aliases when accept_aliases=True
        raw = "[BOS] [TASK_CODE] [STATE] POS 2 3 N R0 0 ; WALL_2_2 [QUERY] FWD IF_WALL TURN_R FWD [ANS]"
        ep = parse_tokens(raw, accept_aliases=True)
        ans, _trace = solve_task(ep)
        self.assertEqual(ans, ("3", "3", "E", "0"))


class TestDeterminismAndDepthCoverage(unittest.TestCase):
    """Category 2 & 3: Deterministic seeding, zero split leakage, depth 3..20 coverage."""

    def test_seed_determinism_independent_of_global_random(self) -> None:
        random.seed(1)
        s1 = generate_sample("code_grid_stack", depth=10, seed=777)
        random.seed(999999)
        s2 = generate_sample("code_grid_stack", depth=10, seed=777)
        s3 = generate_sample("code_grid_stack", depth=10, seed=778)
        self.assertEqual(s1.prompt_text, s2.prompt_text)
        self.assertEqual(s1.target_text, s2.target_text)
        self.assertEqual(s1.compiled.oracle_trace, s2.compiled.oracle_trace)
        self.assertNotEqual(s1.prompt_text, s3.prompt_text)

    def test_depth_3_to_20_full_coverage_all_domains(self) -> None:
        executor = GearLangExecutor()
        for depth in FULL_SUPPORTED_DEPTHS:
            for t_type in ("logic_chain", "logic_reductio", "code_grid_stack"):
                sample = generate_sample(t_type, depth=depth, seed=42 + depth)  # type: ignore[arg-type]
                max_len = TRAIN_MAX_SEQ_LEN if depth <= 5 else MAX_SEQ_LEN
                self.assertLessEqual(
                    len(sample.encoded.prompt_ids),
                    max_len,
                    f"Prompt too long for {t_type} depth={depth}: {len(sample.encoded.prompt_ids)}",
                )
                self.assertEqual(sample.encoded.true_depth, depth)
                if t_type == "code_grid_stack":
                    self.assertEqual(sample.compiled.actual_steps, depth)
                else:
                    self.assertGreaterEqual(sample.compiled.actual_steps, depth)
                res = executor.evaluate(sample.prompt_text, sample.target_text)
                self.assertTrue(res["ok"], f"Gold failed for {t_type} depth={depth}: {res}")
                self.assertIsNone(res["error_code"])
                self.assertEqual(res["surprise"], 0.0)

    def test_zero_leak_and_stratified_balance(self) -> None:
        train = generate_dataset(
            "train",
            ("logic_chain", "logic_reductio", "code_grid_stack"),
            (3, 4, 5),
            num_samples=90,
            base_seed=2026,
        )
        train_hashes = {s.encoded.canonical_hash for s in train}
        val = generate_dataset(
            "val",
            ("logic_chain", "logic_reductio", "code_grid_stack"),
            (3, 4, 5),
            num_samples=45,
            base_seed=2026,
            exclude_hashes=train_hashes,
        )
        val_hashes = {s.encoded.canonical_hash for s in val}
        self.assertEqual(len(train_hashes & val_hashes), 0)

        # Verify exact 50:50 label balance per task type in train
        for t_type in ("logic_chain", "logic_reductio"):
            sub = [s for s in train if s.gen_task_type == t_type]
            t_count = sum(1 for s in sub if s.target_text == "T")
            self.assertEqual(t_count, len(sub) // 2)

        code_sub = [s for s in train if s.gen_task_type == "code_grid_stack"]
        coll_count = sum(1 for s in code_sub if s.compiled.had_collision)
        self.assertEqual(coll_count, len(code_sub) // 2)


class TestLogicAndCodeEdgeCases(unittest.TestCase):
    """Category 4 & 5: Exhaustive logic and grid/mini-stack edge cases."""

    def test_logic_chain_contradiction_and_reductio(self) -> None:
        # 1. Explicit contradiction on fixed initial state -> CONTRA
        ep_contra = LogicEpisode(
            init_state=(TruthValue.T,) + (TruthValue.F,) * 7,
            clauses=(
                AssignRule(LiteralRef(0), "ID", None, LiteralRef(1)),
                AssertClause(var_idx=1, expected=False),
            ),
            query_var=1,
        )
        ans, trace = solve_task(ep_contra)
        self.assertEqual(ans, ("CONTRA",))
        self.assertEqual(trace[-1]["kind"], "assert")
        self.assertFalse(trace[-1]["ok"])

        # 2. Reductio: P0=UNK, P0 -> P1, assert P1==F => P0 must be F
        ep_red = LogicEpisode(
            init_state=(TruthValue.UNK,) + (TruthValue.F,) * 7,
            clauses=(
                AssignRule(LiteralRef(0), "ID", None, LiteralRef(1)),
                AssertClause(var_idx=1, expected=False),
            ),
            query_var=0,
        )
        ans_red, _ = solve_task(ep_red)
        self.assertEqual(ans_red, ("F",))

        # 3. Unconstrained UNK -> UNK
        ep_unk = LogicEpisode(
            init_state=(TruthValue.UNK,) + (TruthValue.F,) * 7,
            clauses=(AssignRule(LiteralRef(1), "ID", None, LiteralRef(2)),),
            query_var=0,
        )
        ans_unk, _ = solve_task(ep_unk)
        self.assertEqual(ans_unk, ("UNK",))

        # 4. Generated reductio samples must match the surviving hypothesis branch
        for d in (3, 10, 20):
            s = generate_sample("logic_reductio", depth=d, seed=42 + d)
            asserts = [r for r in s.compiled.oracle_trace if r.get("kind") == "assert"]
            self.assertEqual(len(asserts), 2)
            ok_branches = [r["branch"] for r in asserts if r["ok"]]
            self.assertEqual(len(ok_branches), 1)
            expected_hyp = ok_branches[0].split("=")[1]
            self.assertEqual(s.target_text, expected_hyp)

    def test_grid_border_wall_stack_clamp_and_halt(self) -> None:
        # Test border collision, IF_WALL, PUSH/POP rollback, R0 clamp, REPEAT_3, and HALT
        ep = CodeEpisode(
            initial_state=GridState(
                pos=Coord(0, 0),
                direction=Direction.N,
                r0=14,
                walls=frozenset({Coord(1, 0)}),
            ),
            program=(
                AtomicOp("FWD"),  # blocked by top border -> hit_wall=1, pos=(0,0)
                IfStmt(
                    cond="IF_WALL",
                    then_branch=BlockStmt(
                        (
                            AtomicOp("PUSH"),     # stack=[14]
                            AtomicOp("ADD_1"),    # r0=15
                            AtomicOp("ADD_1"),    # r0=15 (clamped!)
                            AtomicOp("TURN_R"),   # dir=E
                            AtomicOp("FWD"),      # blocked by WALL(1,0) -> hit_wall=1
                            IfStmt(
                                cond="IF_WALL",
                                then_branch=BlockStmt((AtomicOp("POP"), AtomicOp("TURN_R"))),  # r0=14, dir=S
                                else_branch=AtomicOp("SUB_1"),
                            ),
                        )
                    ),
                    else_branch=AtomicOp("TURN_L"),
                ),
                RepeatStmt(count=3, body=AtomicOp("FWD")),  # (0,0)->(0,3) S
                AtomicOp("HALT"),
                AtomicOp("FWD"),  # must be ignored after HALT
                AtomicOp("SUB_1"),
            ),
        )
        ans, trace = solve_task(ep)
        self.assertEqual(ans, ("0", "3", "S", "14"))
        self.assertEqual(trace[-1]["op"], "HALT")

    def test_stack_underflow_and_overflow_deterministic_noop(self) -> None:
        ep = CodeEpisode(
            initial_state=GridState(pos=Coord(3, 3), direction=Direction.E, r0=5),
            program=(
                AtomicOp("POP"),  # underflow noop -> r0 stays 5
                RepeatStmt(count=3, body=AtomicOp("PUSH")),
                AtomicOp("PUSH"),
                AtomicOp("PUSH"),  # 5th push -> overflow noop (MAX_STACK_DEPTH=4)
                AtomicOp("ADD_1"),  # r0=6
                AtomicOp("POP"),   # pops 5
            ),
        )
        ans, trace = solve_task(ep)
        self.assertEqual(ans, ("3", "3", "E", "5"))
        events = [r.get("event") for r in trace if "event" in r]
        self.assertIn("stack_underflow_noop", events)
        self.assertIn("stack_overflow_noop", events)


class TestExecutorContractAndSurprise(unittest.TestCase):
    """Category 6: Return schema, all 4 error codes, surprise monotonicity, and rule mutations."""

    def test_contract_keys_and_all_four_error_codes(self) -> None:
        executor = GearLangExecutor()
        required_keys = {"ok", "error_code", "step_failed", "surprise", "trace"}

        # Code task with known wall at (2,2)
        code_prompt = (
            "[BOS] [TASK_CODE] [STATE] POS 2 3 N R0 2 [SEP] WALL 2 2 "
            "[QUERY] FWD IF_WALL TURN_R FWD ADD_1 [ANS]"
        )
        # 1. Exact gold -> ok=True, surprise=0.0
        r_ok = executor.evaluate(code_prompt, "3 3 E 3")
        self.assertEqual(set(r_ok.keys()), required_keys)
        self.assertTrue(r_ok["ok"])
        self.assertIsNone(r_ok["error_code"])
        self.assertIsNone(r_ok["step_failed"])
        self.assertEqual(r_ok["surprise"], 0.0)
        self.assertTrue(len(r_ok["trace"]) >= 4)

        # 2. WRONG_STATE (near vs far monotonicity)
        r_near = executor.evaluate(code_prompt, "3 3 E 4")
        r_far = executor.evaluate(code_prompt, "7 7 W 15")
        self.assertFalse(r_near["ok"])
        self.assertEqual(r_near["error_code"], "WRONG_STATE")
        self.assertLess(0.0, r_near["surprise"])
        self.assertLess(r_near["surprise"], r_far["surprise"])
        self.assertLessEqual(r_far["surprise"], 0.75)

        # 3. WALL_COLLISION (predicted position inside WALL(2,2))
        r_wall = executor.evaluate(code_prompt, "2 2 E 3")
        self.assertEqual(r_wall["error_code"], "WALL_COLLISION")
        self.assertGreaterEqual(r_wall["surprise"], 0.75)
        self.assertLess(r_wall["surprise"], 1.0)

        # 4. SYNTAX_ERR
        r_syn = executor.evaluate(code_prompt, "NOT_A_STATE")
        self.assertEqual(r_syn["error_code"], "SYNTAX_ERR")
        self.assertEqual(r_syn["surprise"], 1.0)

        # 5. LOGIC_CONTRADICTION
        logic_prompt = (
            "[BOS] [TASK_LOGIC] [STATE] T F F F F F F F "
            "[RULE] P0 IMP P1 [SEP] P1 IMP P2 [QUERY] P2 [ANS]"
        )
        r_l_ok = executor.evaluate(logic_prompt, "T")
        self.assertTrue(r_l_ok["ok"])
        r_l_bad = executor.evaluate(logic_prompt, "F")
        self.assertEqual(r_l_bad["error_code"], "LOGIC_CONTRADICTION")
        self.assertGreater(r_l_bad["surprise"], 0.5)
        self.assertLess(r_l_bad["surprise"], 1.0)

    def test_trace_and_program_modes_report_exact_step_failed(self) -> None:
        executor = GearLangExecutor()
        code_prompt = (
            "[BOS] [TASK_CODE] [STATE] POS 2 3 N R0 0 [SEP] WALL 2 2 "
            "[QUERY] FWD IF_WALL TURN_R FWD ADD_1 [ANS]"
        )
        # Oracle steps: 0:FWD(2,3,N,0) 1:TURN_R(2,3,E,0) 2:FWD(3,3,E,0) 3:ADD_1(3,3,E,1)
        good_trace = ["2 3 N 0", "2 3 E 0", "3 3 E 0", "3 3 E 1"]
        self.assertTrue(executor.evaluate(code_prompt, good_trace, mode="trace")["ok"])

        bad_step2 = ["2 3 N 0", "2 3 E 0", "2 3 E 0", "3 3 E 1"]
        res_bad = executor.evaluate(code_prompt, bad_step2, mode="trace")
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["step_failed"], 2)
        self.assertGreater(res_bad["surprise"], 0.0)

        # Program synthesis evaluation mode
        res_prog_ok = executor.evaluate(code_prompt, "TURN_R FWD ADD_1", mode="program")
        self.assertTrue(res_prog_ok["ok"])
        res_prog_bad = executor.evaluate(code_prompt, "FWD ADD_1", mode="program")
        self.assertFalse(res_prog_bad["ok"])
        self.assertEqual(res_prog_bad["step_failed"], 0)

    def test_rule_mutation_presets_diverge_cleanly(self) -> None:
        for preset, task_type in (
            ("swap_turns", "code_grid_stack"),
            ("swap_add_sub", "code_grid_stack"),
            ("swap_and_or", "logic_chain"),
        ):
            mut = RuleConfig.from_mutation(preset)  # type: ignore[arg-type]
            sample = generate_sample(
                task_type,  # type: ignore[arg-type]
                depth=6,
                seed=321,
                rule_variant=mut,
                require_variant_divergence=True,
            )
            std_res = evaluate_output(sample.prompt_text, sample.target_text, rules=STANDARD_RULES)
            mut_res = evaluate_output(sample.prompt_text, sample.target_text, rules=mut)
            self.assertTrue(mut_res["ok"])
            self.assertFalse(std_res["ok"])
            self.assertGreater(std_res["surprise"], 0.0)


class TestAntiShortcutAndPerformance(unittest.TestCase):
    """Category 7: Anti-shortcut proxy sanity gate & < 1ms pure-Python benchmark."""

    def test_anti_shortcut_proxies_fail_at_depth_12(self) -> None:
        ds = generate_dataset(
            "test_ood_depth",
            ("logic_chain",),
            (12,),
            num_samples=120,
            base_seed=9001,
        )
        # Proxy 1: always predict T
        acc_always_t = sum(1 for s in ds if s.target_text == "T") / len(ds)
        # Proxy 2: count NOT tokens mod 2
        acc_not_parity = (
            sum(
                1
                for s in ds
                if ("F" if s.prompt_text.split().count("NOT") % 2 == 1 else "T")
                == s.target_text
            )
            / len(ds)
        )
        # Proxy 3: read only last rule's target polarity (negated -> F else T)
        acc_last_rule = 0
        for s in ds:
            assert isinstance(s.episode, LogicEpisode)
            last = s.episode.clauses[-1]
            pred = "F" if (isinstance(last, AssignRule) and last.target.negated) else "T"
            if pred == s.target_text:
                acc_last_rule += 1
        acc_last_rule /= len(ds)

        self.assertLessEqual(acc_always_t, 0.55)
        self.assertLessEqual(acc_not_parity, 0.62)
        self.assertLessEqual(acc_last_rule, 0.62)

    def test_pure_python_executor_under_1ms(self) -> None:
        """Verify mean < 1.0ms and p95 < 1.0ms across 500 samples including depth 16..20."""
        executor = GearLangExecutor()
        depths = (3, 5, 10, 16, 20)
        samples = generate_dataset(
            "test_ood_depth",
            ("logic_chain", "logic_reductio", "code_grid_stack"),
            depths,
            num_samples=500,
            base_seed=4242,
        )

        # Warmup 50 evaluations
        for s in samples[:50]:
            res = executor.evaluate(s.prompt_text, s.target_text)
            self.assertTrue(res["ok"])

        # Measure full parse + oracle execution + scoring per sample
        timings_ms: list[float] = []
        for s in samples:
            t0 = time.perf_counter()
            res = executor.evaluate(s.prompt_text, s.target_text)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(res["ok"])
            timings_ms.append(dt_ms)

        timings_ms.sort()
        mean_ms = statistics.mean(timings_ms)
        p50_ms = timings_ms[len(timings_ms) // 2]
        p95_ms = timings_ms[int(0.95 * (len(timings_ms) - 1))]
        max_ms = timings_ms[-1]
        diag = (
            f"n={len(timings_ms)} mean={mean_ms:.4f}ms p50={p50_ms:.4f}ms "
            f"p95={p95_ms:.4f}ms max={max_ms:.4f}ms"
        )
        self.assertLess(mean_ms, 1.0, f"Mean latency >= 1ms: {diag}")
        self.assertLess(p95_ms, 1.0, f"p95 latency >= 1ms: {diag}")

    def test_visual_artifact_renderer_smoke(self) -> None:
        report = render_samples_report(depths=(3, 5, 10, 16, 20), seed=42)
        self.assertIn("schema_version: gearlang_v0.1", report)
        self.assertIn("vocab_size: 64/64", report)
        self.assertIn("GRID_8x8", report)
        self.assertIn("all_gold_ok: True", report)


if __name__ == "__main__":
    unittest.main()
