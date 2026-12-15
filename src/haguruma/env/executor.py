"""Deterministic pure-Python GearLang executor and Surprise signal oracle.

Implements Constitution INV-3 ("unforgiving reality wall"):
- Role A (Oracle): deterministically executes logic & grid/stack programs to produce
  exact ground-truth answers and step-by-step traces in well under 1 ms.
- Role B (Evaluator): scores model predictions (final_state / trace / program modes)
  without fabricating unobservable failure steps, returning the DESIGN_SPEC v0.1 contract:
    {"ok", "error_code", "step_failed", "surprise", "trace"}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence, TypedDict

from haguruma.env.gearlang import (
    AssertClause,
    AssignRule,
    AtomicOp,
    BlockStmt,
    CodeEpisode,
    CodeStmt,
    CodeTarget,
    Coord,
    DIR_DELTAS,
    DIR_TOKENS,
    Direction,
    Episode,
    GRID_SIZE,
    GearLangDecodeError,
    GearLangError,
    GearLangSyntaxError,
    GridState,
    IfStmt,
    L_OUT,
    LogicEpisode,
    MAX_EXEC_STEPS,
    MAX_REG_VAL,
    MAX_STACK_DEPTH,
    NUM_PROPOSITIONS,
    PROP_TOKENS,
    RepeatStmt,
    RuleConfig,
    STANDARD_RULES,
    TOKENIZER,
    TaskType,
    TruthValue,
    parse_tokens,
    serialize_target,
)

ErrorCode = Literal[
    "SYNTAX_ERR",
    "LOGIC_CONTRADICTION",
    "WALL_COLLISION",
    "WRONG_STATE",
]
EvalMode = Literal["final_state", "trace", "program"]


class ExecutionResult(TypedDict):
    """DESIGN_SPEC v0.1 executor return contract."""

    ok: bool
    error_code: ErrorCode | None
    step_failed: int | None
    surprise: float
    trace: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SurpriseConfig:
    """Monotonic, bounded surprise hierarchy parameters in [0.0, 1.0]."""

    syntax_err: float = 1.0
    wrong_state_floor: float = 0.10
    wrong_state_span: float = 0.65
    wall_collision_floor: float = 0.75
    wall_collision_span: float = 0.20
    logic_wrong_state: float = 0.50
    logic_contradiction: float = 0.85
    logic_contra_miss: float = 0.90
    w_pos: float = 0.50
    w_dir: float = 0.20
    w_reg: float = 0.30


DEFAULT_SURPRISE = SurpriseConfig()


@dataclass(frozen=True, slots=True)
class CompiledTask:
    """Cached parsed task + Role-A oracle execution result (fast reuse in M3 loops)."""

    task_type: TaskType
    episode: Episode
    rules: RuleConfig
    wall_mask: int
    expected_logic: TruthValue | None
    expected_code: CodeTarget | None
    expected_tokens: tuple[str, ...]
    oracle_trace: tuple[dict[str, Any], ...]
    actual_steps: int
    had_collision: bool
    had_contradiction: bool
    oracle_error: ErrorCode | None = None


# ---------------------------------------------------------------------------
# Internal Fast Bitmask Engines
# ---------------------------------------------------------------------------

def _walls_to_mask(walls: frozenset[Coord]) -> int:
    mask = 0
    for w in walls:
        mask |= 1 << ((w.y << 3) | w.x)
    return mask


def _apply_reg(val: int, rules: RuleConfig) -> int:
    if rules.reg_overflow_mode == "wrap":
        span = rules.reg_max - rules.reg_min + 1
        return rules.reg_min + ((val - rules.reg_min) % span)
    if val < rules.reg_min:
        return rules.reg_min
    if val > rules.reg_max:
        return rules.reg_max
    return val


def _run_logic_branch(
    init_bits: int,
    clauses: tuple[AssignRule | AssertClause, ...],
    rules: RuleConfig,
    *,
    record_trace: bool,
    branch_label: str | None = None,
) -> tuple[int, bool, int | None, int, list[dict[str, Any]]]:
    """Execute sequential 8-bit logic rules on bitmask `init_bits`.

    Returns:
        (final_bits, contradicted, fail_step, rule_steps, trace)
    """
    bits = init_bits
    trace: list[dict[str, Any]] = []
    rule_steps = 0
    contradicted = False
    fail_step: int | None = None

    swap_and_or = rules.swap_and_or
    invert_rhs = rules.invert_rule_rhs

    for idx, clause in enumerate(clauses):
        if isinstance(clause, AssignRule):
            l_val = bool((bits >> clause.left.var_idx) & 1)
            if clause.left.negated:
                l_val = not l_val

            op = clause.op
            if op == "ID" or clause.right is None:
                res = l_val
            else:
                r_val = bool((bits >> clause.right.var_idx) & 1)
                if clause.right.negated:
                    r_val = not r_val
                eff_op = op
                if swap_and_or:
                    eff_op = "OR" if op == "AND" else "AND"
                res = (l_val and r_val) if eff_op == "AND" else (l_val or r_val)

            if clause.target.negated:
                res = not res
            if invert_rhs:
                res = not res

            dst = clause.target.var_idx
            old_val = bool((bits >> dst) & 1)
            if res:
                bits |= 1 << dst
            else:
                bits &= ~(1 << dst)

            if record_trace:
                rec: dict[str, Any] = {
                    "step": rule_steps,
                    "kind": "assign",
                    "target": PROP_TOKENS[dst],
                    "before": "T" if old_val else "F",
                    "after": "T" if res else "F",
                    "state_bits": bits,
                }
                if branch_label is not None:
                    rec["branch"] = branch_label
                trace.append(rec)
            rule_steps += 1
        else:
            # Terminal / inline consistency assertion
            actual = bool((bits >> clause.var_idx) & 1)
            ok_assert = actual == clause.expected
            if record_trace:
                rec = {
                    "step": rule_steps,
                    "kind": "assert",
                    "var": PROP_TOKENS[clause.var_idx],
                    "expected": "T" if clause.expected else "F",
                    "actual": "T" if actual else "F",
                    "ok": ok_assert,
                    "state_bits": bits,
                }
                if branch_label is not None:
                    rec["branch"] = branch_label
                trace.append(rec)
            if not ok_assert:
                contradicted = True
                fail_step = rule_steps
                break

    return bits, contradicted, fail_step, rule_steps, trace


def _run_logic_episode(
    episode: LogicEpisode,
    rules: RuleConfig,
    *,
    record_trace: bool,
) -> tuple[TruthValue, list[dict[str, Any]], int, bool]:
    """Run standard chain or reductio (counterfactual hypothesis) logic episode."""
    unk_idx = -1
    base_bits = 0
    for i, tv in enumerate(episode.init_state):
        if tv == TruthValue.T:
            base_bits |= 1 << i
        elif tv == TruthValue.UNK:
            unk_idx = i

    if unk_idx < 0:
        final_bits, contradicted, _fail_step, rule_steps, trace = _run_logic_branch(
            base_bits, episode.clauses, rules, record_trace=record_trace
        )
        if contradicted:
            return TruthValue.CONTRA, trace, rule_steps, True
        ans = TruthValue.T if ((final_bits >> episode.query_var) & 1) else TruthValue.F
        return ans, trace, rule_steps, False

    # Reductio mode: evaluate both hypotheses for the single UNK variable
    t_bits = base_bits | (1 << unk_idx)
    f_bits = base_bits & ~(1 << unk_idx)

    t_final, t_contra, _t_fail, t_steps, t_trace = _run_logic_branch(
        t_bits,
        episode.clauses,
        rules,
        record_trace=record_trace,
        branch_label=f"{PROP_TOKENS[unk_idx]}=T",
    )
    f_final, f_contra, _f_fail, f_steps, f_trace = _run_logic_branch(
        f_bits,
        episode.clauses,
        rules,
        record_trace=record_trace,
        branch_label=f"{PROP_TOKENS[unk_idx]}=F",
    )

    combined_trace = (t_trace + f_trace) if record_trace else []
    steps = max(t_steps, f_steps)

    if t_contra and f_contra:
        return TruthValue.CONTRA, combined_trace, steps, True
    if t_contra and not f_contra:
        if episode.query_var == unk_idx:
            return TruthValue.F, combined_trace, steps, True
        ans = TruthValue.T if ((f_final >> episode.query_var) & 1) else TruthValue.F
        return ans, combined_trace, steps, True
    if f_contra and not t_contra:
        if episode.query_var == unk_idx:
            return TruthValue.T, combined_trace, steps, True
        ans = TruthValue.T if ((t_final >> episode.query_var) & 1) else TruthValue.F
        return ans, combined_trace, steps, True

    # Both hypotheses consistent: check whether query variable agrees across models
    t_q = bool((t_final >> episode.query_var) & 1)
    f_q = bool((f_final >> episode.query_var) & 1)
    if t_q == f_q:
        return (TruthValue.T if t_q else TruthValue.F), combined_trace, steps, False
    return TruthValue.UNK, combined_trace, steps, False


def _run_code_vm(
    init_state: GridState,
    wall_mask: int,
    program: tuple[CodeStmt, ...],
    rules: RuleConfig,
    *,
    max_steps: int,
    record_trace: bool,
) -> tuple[CodeTarget, list[dict[str, Any]], int, bool, ErrorCode | None, int | None]:
    """Pure-Python deterministic state machine for 8x8 grid + R0 + mini-stack."""
    x = init_state.pos.x
    y = init_state.pos.y
    d = int(init_state.direction)
    r0 = init_state.r0
    hit_wall = False
    stack: list[int] = []

    steps = 0
    had_collision = False
    halted = False
    overflow_error: ErrorCode | None = None
    overflow_step: int | None = None
    trace: list[dict[str, Any]] = []

    grid_n = rules.grid_size
    fwd_step = rules.fwd_step
    turn_l_delta = rules.turn_l_delta
    turn_r_delta = rules.turn_r_delta
    bounce_turn = rules.wall_bounce_turn
    reset_any = rules.hit_wall_reset_policy == "on_any_op"
    if_wall_inv = rules.if_wall_invert
    if_nz_inv = rules.if_nz_invert
    add_delta = rules.add_delta
    sub_delta = rules.sub_delta
    rep2 = rules.repeat_2_count
    rep3 = rules.repeat_3_count

    def exec_stmt(stmt: CodeStmt) -> None:
        nonlocal x, y, d, r0, hit_wall, steps, had_collision, halted
        nonlocal overflow_error, overflow_step

        if halted or overflow_error is not None:
            return

        if isinstance(stmt, AtomicOp):
            if steps >= max_steps:
                overflow_error = "WRONG_STATE"
                overflow_step = steps
                return
            op = stmt.op
            event: str | None = None
            px, py, pd, pr0 = x, y, d, r0

            if op == "HALT":
                halted = True
                if record_trace:
                    trace.append(
                        {
                            "step": steps,
                            "op": "HALT",
                            "pos": (x, y),
                            "dir": DIR_TOKENS[d],
                            "r0": r0,
                            "hit_wall": hit_wall,
                            "stack": tuple(stack),
                            "event": "halt",
                        }
                    )
                return

            if op == "FWD":
                dx, dy = DIR_DELTAS[d]
                nx = x + dx * fwd_step
                ny = y + dy * fwd_step
                blocked = (
                    nx < 0
                    or nx >= grid_n
                    or ny < 0
                    or ny >= grid_n
                    or bool(wall_mask & (1 << ((ny << 3) | nx)))
                )
                if blocked:
                    hit_wall = True
                    had_collision = True
                    if bounce_turn:
                        d = (d + bounce_turn) & 3
                    event = "wall_blocked"
                else:
                    x = nx
                    y = ny
                    hit_wall = False
            elif op == "TURN_L":
                d = (d + turn_l_delta) & 3
                if reset_any:
                    hit_wall = False
            elif op == "TURN_R":
                d = (d + turn_r_delta) & 3
                if reset_any:
                    hit_wall = False
            elif op == "ADD_1":
                r0 = _apply_reg(r0 + add_delta, rules)
                if reset_any:
                    hit_wall = False
            elif op == "SUB_1":
                r0 = _apply_reg(r0 + sub_delta, rules)
                if reset_any:
                    hit_wall = False
            elif op == "PUSH":
                if len(stack) < MAX_STACK_DEPTH:
                    stack.append(r0)
                else:
                    event = "stack_overflow_noop"
                if reset_any:
                    hit_wall = False
            elif op == "POP":
                if stack:
                    r0 = stack.pop()
                else:
                    event = "stack_underflow_noop"
                if reset_any:
                    hit_wall = False

            if record_trace:
                rec: dict[str, Any] = {
                    "step": steps,
                    "op": op,
                    "from_pos": (px, py),
                    "pos": (x, y),
                    "from_dir": DIR_TOKENS[pd],
                    "dir": DIR_TOKENS[d],
                    "from_r0": pr0,
                    "r0": r0,
                    "hit_wall": hit_wall,
                    "stack": tuple(stack),
                }
                if event is not None:
                    rec["event"] = event
                trace.append(rec)
            steps += 1
            return

        if isinstance(stmt, BlockStmt):
            for s in stmt.stmts:
                exec_stmt(s)
                if halted or overflow_error is not None:
                    return
            return

        if isinstance(stmt, IfStmt):
            if stmt.cond == "IF_WALL":
                cond_val = (not hit_wall) if if_wall_inv else hit_wall
            else:
                cond_val = (r0 == 0) if if_nz_inv else (r0 != 0)
            if cond_val:
                exec_stmt(stmt.then_branch)
            elif stmt.else_branch is not None:
                exec_stmt(stmt.else_branch)
            return

        if isinstance(stmt, RepeatStmt):
            iters = rep2 if stmt.count == 2 else rep3
            for _ in range(iters):
                exec_stmt(stmt.body)
                if halted or overflow_error is not None:
                    return
            return

    for stmt in program:
        exec_stmt(stmt)
        if halted or overflow_error is not None:
            break

    final_target = CodeTarget(pos=Coord(x, y), direction=Direction(d), r0=r0)
    return final_target, trace, steps, had_collision, overflow_error, overflow_step


# ---------------------------------------------------------------------------
# Public Executor Class & Facade Functions
# ---------------------------------------------------------------------------

class GearLangExecutor:
    """Role-A oracle and Role-B deterministic verifier / surprise scorer."""

    def __init__(
        self,
        rules: RuleConfig = STANDARD_RULES,
        surprise_cfg: SurpriseConfig = DEFAULT_SURPRISE,
        *,
        max_steps: int = MAX_EXEC_STEPS,
    ) -> None:
        self.rules = rules
        self.surprise_cfg = surprise_cfg
        self.max_steps = max_steps

    # --- Role A: Compile & Solve (Oracle) ---

    def _to_episode(
        self, problem: CompiledTask | Episode | Sequence[int] | Sequence[str] | str
    ) -> Episode:
        if isinstance(problem, CompiledTask):
            return problem.episode
        if isinstance(problem, (LogicEpisode, CodeEpisode)):
            return problem
        if isinstance(problem, str):
            return parse_tokens(problem, require_answer=False, accept_aliases=True)
        if problem and isinstance(problem[0], int):
            tokens = TOKENIZER.decode(problem, strip_pad=True)  # type: ignore[arg-type]
            return parse_tokens(tokens, require_answer=False)
        return parse_tokens(problem, require_answer=False, accept_aliases=True)  # type: ignore[arg-type]

    def compile_task(
        self,
        problem: Episode | Sequence[int] | Sequence[str] | str,
        *,
        rules: RuleConfig | None = None,
        record_trace: bool = True,
    ) -> CompiledTask:
        eff_rules = rules or self.rules
        ep = self._to_episode(problem)

        if isinstance(ep, LogicEpisode):
            ans, trace, steps, had_contra = _run_logic_episode(
                ep, eff_rules, record_trace=record_trace
            )
            return CompiledTask(
                task_type=TaskType.LOGIC,
                episode=ep,
                rules=eff_rules,
                wall_mask=0,
                expected_logic=ans,
                expected_code=None,
                expected_tokens=tuple(serialize_target(ans)),
                oracle_trace=tuple(trace),
                actual_steps=steps,
                had_collision=False,
                had_contradiction=had_contra,
                oracle_error=None,
            )

        wall_mask = _walls_to_mask(ep.initial_state.walls)
        target, trace, steps, had_coll, ov_err, _ov_step = _run_code_vm(
            ep.initial_state,
            wall_mask,
            ep.program,
            eff_rules,
            max_steps=self.max_steps,
            record_trace=record_trace,
        )
        return CompiledTask(
            task_type=TaskType.CODE,
            episode=ep,
            rules=eff_rules,
            wall_mask=wall_mask,
            expected_logic=None,
            expected_code=target,
            expected_tokens=tuple(serialize_target(target)),
            oracle_trace=tuple(trace),
            actual_steps=steps,
            had_collision=had_coll,
            had_contradiction=False,
            oracle_error=ov_err,
        )

    def solve(
        self,
        problem: CompiledTask | Episode | Sequence[int] | Sequence[str] | str,
        *,
        rules: RuleConfig | None = None,
        record_trace: bool = True,
    ) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
        task = (
            problem
            if isinstance(problem, CompiledTask) and (rules is None or rules == problem.rules)
            else self.compile_task(problem, rules=rules, record_trace=record_trace)
        )
        return task.expected_tokens, list(task.oracle_trace)

    # --- Role B: Verify Model Output & Compute Surprise ---

    def _parse_model_target(
        self,
        model_output: TruthValue | CodeTarget | Sequence[int] | Sequence[str] | str,
        task_type: TaskType,
    ) -> TruthValue | CodeTarget:
        if task_type == TaskType.LOGIC and isinstance(model_output, TruthValue):
            return model_output
        if task_type == TaskType.CODE and isinstance(model_output, CodeTarget):
            if not (0 <= model_output.pos.x < GRID_SIZE and 0 <= model_output.pos.y < GRID_SIZE):
                raise GearLangSyntaxError("Predicted coordinates out of grid bounds")
            if not (0 <= model_output.r0 <= MAX_REG_VAL):
                raise GearLangSyntaxError("Predicted R0 out of bounds")
            return model_output
        if isinstance(model_output, str):
            toks = model_output.strip().split()
            ids = TOKENIZER.encode(toks)
            return TOKENIZER.decode_target(ids, task_type)
        if not model_output:
            raise GearLangSyntaxError("Empty model output")
        first = model_output[0]
        if isinstance(first, int):
            return TOKENIZER.decode_target(model_output, task_type)  # type: ignore[arg-type]
        ids = TOKENIZER.encode(model_output)  # type: ignore[arg-type]
        return TOKENIZER.decode_target(ids, task_type)

    def _score_code_state(
        self,
        task: CompiledTask,
        pred: CodeTarget,
        *,
        step_failed: int | None = None,
        total_steps: int | None = None,
        force_wall_collision: bool = False,
    ) -> tuple[bool, ErrorCode | None, float]:
        exp = task.expected_code
        assert exp is not None
        if pred == exp and not force_wall_collision:
            return True, None, 0.0

        cfg = self.surprise_cfg
        d_pos = (abs(pred.pos.x - exp.pos.x) + abs(pred.pos.y - exp.pos.y)) / 14.0
        dir_diff = abs(int(pred.direction) - int(exp.direction))
        d_dir = min(dir_diff, 4 - dir_diff) / 2.0
        d_reg = abs(pred.r0 - exp.r0) / float(MAX_REG_VAL)
        e_state = cfg.w_pos * d_pos + cfg.w_dir * d_dir + cfg.w_reg * d_reg

        if step_failed is not None and total_steps and total_steps > 0:
            e_step = max(0.0, min(1.0, 1.0 - (step_failed / float(total_steps))))
            e_eff = 0.6 * e_state + 0.4 * e_step
        else:
            e_eff = e_state

        in_wall = bool(task.wall_mask & (1 << ((pred.pos.y << 3) | pred.pos.x)))
        if force_wall_collision or in_wall:
            s = cfg.wall_collision_floor + cfg.wall_collision_span * e_eff
            return False, "WALL_COLLISION", round(min(0.95, max(cfg.wall_collision_floor, s)), 6)

        s = cfg.wrong_state_floor + cfg.wrong_state_span * e_eff
        return False, "WRONG_STATE", round(min(0.75, max(cfg.wrong_state_floor, s)), 6)

    def _score_logic_answer(
        self,
        task: CompiledTask,
        pred: TruthValue,
        *,
        step_failed: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[bool, ErrorCode | None, float]:
        exp = task.expected_logic
        assert exp is not None
        if pred == exp:
            return True, None, 0.0

        cfg = self.surprise_cfg
        if exp == TruthValue.CONTRA:
            base = cfg.logic_contra_miss
            err: ErrorCode = "LOGIC_CONTRADICTION"
        elif (exp == TruthValue.T and pred == TruthValue.F) or (
            exp == TruthValue.F and pred == TruthValue.T
        ):
            base = cfg.logic_contradiction
            err = "LOGIC_CONTRADICTION"
        elif pred == TruthValue.CONTRA:
            base = cfg.logic_contradiction
            err = "LOGIC_CONTRADICTION"
        else:
            # UNK vs T/F mismatch (not a direct logical contradiction)
            base = cfg.logic_wrong_state
            err = "WRONG_STATE"

        if step_failed is not None and total_steps and total_steps > 0:
            e_step = max(0.0, min(1.0, 1.0 - (step_failed / float(total_steps))))
            base = min(0.95, max(0.15, base * (0.7 + 0.3 * e_step)))
        return False, err, round(base, 6)

    def evaluate(
        self,
        problem: CompiledTask | Episode | Sequence[int] | Sequence[str] | str,
        model_output: Any,
        *,
        mode: EvalMode = "final_state",
        rules: RuleConfig | None = None,
    ) -> ExecutionResult:
        """Evaluate model output against the deterministic reality wall (< 1ms)."""
        eff_rules = rules or self.rules
        try:
            if isinstance(problem, CompiledTask) and (
                rules is None or rules == problem.rules
            ):
                task = problem
            else:
                task = self.compile_task(problem, rules=eff_rules, record_trace=True)
        except GearLangError:
            return {
                "ok": False,
                "error_code": "SYNTAX_ERR",
                "step_failed": 0,
                "surprise": self.surprise_cfg.syntax_err,
                "trace": [],
            }

        if mode == "final_state":
            try:
                pred = self._parse_model_target(model_output, task.task_type)
            except (GearLangError, GearLangDecodeError, ValueError, TypeError):
                return {
                    "ok": False,
                    "error_code": "SYNTAX_ERR",
                    "step_failed": None,
                    "surprise": self.surprise_cfg.syntax_err,
                    "trace": list(task.oracle_trace),
                }

            if task.task_type == TaskType.LOGIC:
                assert isinstance(pred, TruthValue)
                ok, err, surprise = self._score_logic_answer(task, pred)
            else:
                assert isinstance(pred, CodeTarget)
                ok, err, surprise = self._score_code_state(task, pred)

            return {
                "ok": ok,
                "error_code": err,
                "step_failed": None,
                "surprise": surprise,
                "trace": list(task.oracle_trace),
            }

        if mode == "trace":
            return self._evaluate_trace_mode(task, model_output)

        if mode == "program":
            return self._evaluate_program_mode(task, model_output)

        raise ValueError(f"Unknown evaluation mode: {mode!r}")

    def _evaluate_trace_mode(
        self, task: CompiledTask, predicted_steps: Any
    ) -> ExecutionResult:
        """Verify predicted step-by-step trace against oracle trace with exact step_failed."""
        if not isinstance(predicted_steps, Sequence) or isinstance(predicted_steps, (str, bytes)):
            return {
                "ok": False,
                "error_code": "SYNTAX_ERR",
                "step_failed": 0,
                "surprise": self.surprise_cfg.syntax_err,
                "trace": list(task.oracle_trace),
            }

        oracle = task.oracle_trace
        total = max(len(oracle), 1)
        compared_trace: list[dict[str, Any]] = []

        if task.task_type == TaskType.CODE:
            for idx, exp_step in enumerate(oracle):
                if idx >= len(predicted_steps):
                    return {
                        "ok": False,
                        "error_code": "SYNTAX_ERR",
                        "step_failed": idx,
                        "surprise": self.surprise_cfg.syntax_err,
                        "trace": compared_trace,
                    }
                try:
                    pred_st = self._parse_model_target(predicted_steps[idx], TaskType.CODE)
                    assert isinstance(pred_st, CodeTarget)
                except (GearLangError, ValueError, TypeError):
                    return {
                        "ok": False,
                        "error_code": "SYNTAX_ERR",
                        "step_failed": idx,
                        "surprise": self.surprise_cfg.syntax_err,
                        "trace": compared_trace,
                    }

                exp_pos = exp_step["pos"]
                exp_dir = Direction.from_token(exp_step["dir"])
                exp_r0 = exp_step["r0"]
                step_match = (
                    pred_st.pos.x == exp_pos[0]
                    and pred_st.pos.y == exp_pos[1]
                    and pred_st.direction == exp_dir
                    and pred_st.r0 == exp_r0
                )
                compared_trace.append(
                    {
                        "step": idx,
                        "expected": (exp_pos[0], exp_pos[1], exp_step["dir"], exp_r0),
                        "predicted": (
                            pred_st.pos.x,
                            pred_st.pos.y,
                            DIR_TOKENS[int(pred_st.direction)],
                            pred_st.r0,
                        ),
                        "match": step_match,
                    }
                )
                if not step_match:
                    hit_wall_violation = bool(
                        task.wall_mask & (1 << ((pred_st.pos.y << 3) | pred_st.pos.x))
                    ) or (exp_step.get("event") == "wall_blocked")
                    _ok, err, surprise = self._score_code_state(
                        task,
                        pred_st,
                        step_failed=idx,
                        total_steps=total,
                        force_wall_collision=hit_wall_violation,
                    )
                    return {
                        "ok": False,
                        "error_code": err,
                        "step_failed": idx,
                        "surprise": surprise,
                        "trace": compared_trace,
                    }

            if len(predicted_steps) != len(oracle):
                return {
                    "ok": False,
                    "error_code": "SYNTAX_ERR",
                    "step_failed": len(oracle),
                    "surprise": self.surprise_cfg.syntax_err,
                    "trace": compared_trace,
                }
            return {
                "ok": True,
                "error_code": None,
                "step_failed": None,
                "surprise": 0.0,
                "trace": compared_trace,
            }

        # Logic trace mode: compare predicted truth values ("T"/"F") per assign step
        assign_steps = [s for s in oracle if s.get("kind") == "assign"]
        total_logic = max(len(assign_steps), 1)
        for idx, exp_step in enumerate(assign_steps):
            if idx >= len(predicted_steps):
                return {
                    "ok": False,
                    "error_code": "SYNTAX_ERR",
                    "step_failed": idx,
                    "surprise": self.surprise_cfg.syntax_err,
                    "trace": compared_trace,
                }
            try:
                pred_tv = self._parse_model_target(predicted_steps[idx], TaskType.LOGIC)
                assert isinstance(pred_tv, TruthValue)
            except (GearLangError, ValueError, TypeError):
                return {
                    "ok": False,
                    "error_code": "SYNTAX_ERR",
                    "step_failed": idx,
                    "surprise": self.surprise_cfg.syntax_err,
                    "trace": compared_trace,
                }
            exp_tv = TruthValue(exp_step["after"])
            match = pred_tv == exp_tv
            compared_trace.append(
                {
                    "step": idx,
                    "target": exp_step["target"],
                    "expected": exp_tv.value,
                    "predicted": pred_tv.value,
                    "match": match,
                }
            )
            if not match:
                e_step = 1.0 - (idx / float(total_logic))
                surprise = round(min(0.95, 0.35 + 0.50 * e_step), 6)
                return {
                    "ok": False,
                    "error_code": "LOGIC_CONTRADICTION",
                    "step_failed": idx,
                    "surprise": surprise,
                    "trace": compared_trace,
                }

        return {
            "ok": True,
            "error_code": None,
            "step_failed": None,
            "surprise": 0.0,
            "trace": compared_trace,
        }

    def _evaluate_program_mode(
        self, task: CompiledTask, model_program: Any
    ) -> ExecutionResult:
        """Execute a model-synthesized GearLang program from the task's initial state."""
        if task.task_type != TaskType.CODE or not isinstance(task.episode, CodeEpisode):
            return {
                "ok": False,
                "error_code": "SYNTAX_ERR",
                "step_failed": 0,
                "surprise": self.surprise_cfg.syntax_err,
                "trace": [],
            }

        try:
            if isinstance(model_program, str):
                prog_toks = model_program.strip().split()
            elif isinstance(model_program, Sequence) and model_program and isinstance(model_program[0], int):
                prog_toks = TOKENIZER.decode(model_program, strip_pad=True)
            elif isinstance(model_program, Sequence):
                prog_toks = list(model_program)
            else:
                raise GearLangSyntaxError("Invalid program input type")

            st = task.episode.initial_state
            wrapper = [
                "[BOS]",
                "[TASK_CODE]",
                "[STATE]",
                "POS",
                str(st.pos.x),
                str(st.pos.y),
                DIR_TOKENS[int(st.direction)],
                "R0",
                str(st.r0),
            ]
            if st.walls:
                wrapper.append("[SEP]")
                for w in sorted(st.walls, key=lambda c: (c.y, c.x)):
                    wrapper.extend(["WALL", str(w.x), str(w.y)])
            wrapper.append("[QUERY]")
            wrapper.extend(prog_toks)
            wrapper.append("[ANS]")
            parsed = parse_tokens(wrapper, require_answer=False)
            assert isinstance(parsed, CodeEpisode)
        except GearLangError:
            return {
                "ok": False,
                "error_code": "SYNTAX_ERR",
                "step_failed": 0,
                "surprise": self.surprise_cfg.syntax_err,
                "trace": [],
            }

        final_state, trace, steps, _had_coll, ov_err, ov_step = _run_code_vm(
            task.episode.initial_state,
            task.wall_mask,
            parsed.program,
            task.rules,
            max_steps=self.max_steps,
            record_trace=True,
        )

        if ov_err is not None:
            _ok, err, surprise = self._score_code_state(
                task, final_state, step_failed=ov_step, total_steps=max(steps, 1)
            )
            return {
                "ok": False,
                "error_code": err,
                "step_failed": ov_step,
                "surprise": surprise,
                "trace": trace,
            }

        ok, err, surprise = self._score_code_state(task, final_state)
        fail_step: int | None = None
        if not ok:
            # Identify the first collision or final step in the executed program trace
            fail_step = max(steps - 1, 0)
            for rec in trace:
                if rec.get("event") == "wall_blocked":
                    fail_step = int(rec["step"])
                    break
        return {
            "ok": ok,
            "error_code": err,
            "step_failed": fail_step,
            "surprise": surprise,
            "trace": trace,
        }


# ---------------------------------------------------------------------------
# Module-Level Facades
# ---------------------------------------------------------------------------

_DEFAULT_EXECUTOR = GearLangExecutor()


def solve_task(
    problem: CompiledTask | Episode | Sequence[int] | Sequence[str] | str,
    *,
    rules: RuleConfig = STANDARD_RULES,
    record_trace: bool = True,
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    """Deterministically solve a GearLang task and return (expected_tokens, trace)."""
    return _DEFAULT_EXECUTOR.solve(problem, rules=rules, record_trace=record_trace)


def evaluate_output(
    problem: CompiledTask | Episode | Sequence[int] | Sequence[str] | str,
    model_output: Any,
    *,
    mode: EvalMode = "final_state",
    rules: RuleConfig = STANDARD_RULES,
) -> ExecutionResult:
    """Evaluate a model output and return the DESIGN_SPEC v0.1 result dictionary."""
    return _DEFAULT_EXECUTOR.evaluate(problem, model_output, mode=mode, rules=rules)
