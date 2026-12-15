"""Deterministic anti-shortcut problem generator and visual report CLI for GearLang v0.1.

Supports:
- logic_chain: 8-bit sequential state-transition logic (depth 3..20, zero vocab OOD)
- logic_reductio: counterfactual hypothesis testing with terminal contradiction check
- code_grid_stack: 8x8 grid + R0 + mini-stack (PUSH/POP) + IF_WALL/IF_NZ/REPEAT
  built via trace-first wall carving so every step causally matters.

CLI usage (produces the M0 visual inspection artifact):
    PYTHONPATH=src python -m haguruma.env.generator --out out/M0_gearlang_samples.txt --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import statistics
import time
from typing import Any, Literal, Sequence

from haguruma.env.executor import CompiledTask, GearLangExecutor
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
    EncodedSample,
    Episode,
    GRID_SIZE,
    GridState,
    IfStmt,
    LiteralRef,
    LogicClause,
    LogicEpisode,
    MAX_REG_VAL,
    MAX_SEQ_LEN,
    MAX_STACK_DEPTH,
    NUM_PROPOSITIONS,
    PROP_TOKENS,
    RepeatStmt,
    RuleConfig,
    SCHEMA_VERSION,
    STANDARD_RULES,
    TOKENIZER,
    TRAIN_MAX_SEQ_LEN,
    TaskType,
    TruthValue,
    VOCAB_SHA256,
    VOCAB_SIZE,
    episode_canonical_hash,
    serialize_prompt,
    serialize_target,
    validate_episode,
)

GeneratorTaskType = Literal["logic_chain", "logic_reductio", "code_grid_stack"]
SplitName = Literal["train", "val", "test_id", "test_ood_depth", "test_mutation"]

# Default curriculum ranges from DESIGN_SPEC v0.1
TRAIN_DEPTHS: tuple[int, ...] = (3, 4, 5)
EVAL_DEPTHS: tuple[int, ...] = tuple(range(6, 17))
FULL_SUPPORTED_DEPTHS: tuple[int, ...] = tuple(range(3, 21))


@dataclass(frozen=True, slots=True)
class GeneratedSample:
    """Rich generated sample bundling typed Episode, EncodedSample, and oracle trace."""

    sample_id: str
    gen_task_type: GeneratorTaskType
    episode: Episode
    encoded: EncodedSample
    compiled: CompiledTask
    prompt_text: str
    target_text: str


# ---------------------------------------------------------------------------
# Deterministic Hierarchical Seed Derivation (No Process-Salted hash())
# ---------------------------------------------------------------------------

def derive_seed(*parts: Any) -> int:
    """Derive a cross-process deterministic 64-bit integer seed via BLAKE2b."""
    payload = "|".join([SCHEMA_VERSION, *(str(p) for p in parts)])
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


# ---------------------------------------------------------------------------
# Logic Generator (8-bit Sequential State Machine: Chain & Reductio)
# ---------------------------------------------------------------------------

def _eval_rule_on_bits(bits: int, rule: AssignRule, rules: RuleConfig) -> int:
    l_val = bool((bits >> rule.left.var_idx) & 1)
    if rule.left.negated:
        l_val = not l_val
    if rule.op == "ID" or rule.right is None:
        res = l_val
    else:
        r_val = bool((bits >> rule.right.var_idx) & 1)
        if rule.right.negated:
            r_val = not r_val
        eff_op = rule.op
        if rules.swap_and_or:
            eff_op = "OR" if rule.op == "AND" else "AND"
        res = (l_val and r_val) if eff_op == "AND" else (l_val or r_val)
    if rule.target.negated:
        res = not res
    if rules.invert_rule_rhs:
        res = not res
    dst = rule.target.var_idx
    if res:
        return bits | (1 << dst)
    return bits & ~(1 << dst)


def _make_sensitizing_rule(
    rng: random.Random,
    bits: int,
    crit_var: int,
    dst_var: int,
    side_candidates: list[int],
    rules: RuleConfig,
    *,
    force_binary: bool,
    allow_extra_not: bool,
) -> AssignRule:
    """Build a sequential gate rule where flipping `crit_var` flips `dst_var`."""
    crit_neg = rng.random() < 0.45 if allow_extra_not else False
    dst_neg = rng.random() < 0.45 if allow_extra_not else False

    if not force_binary or not side_candidates:
        # Unary transition: (NOT)? P_crit IMP (NOT)? P_dst
        if not allow_extra_not:
            crit_neg = rng.random() < 0.5
            dst_neg = False
        return AssignRule(
            left=LiteralRef(crit_var, crit_neg),
            op="ID",
            right=None,
            target=LiteralRef(dst_var, dst_neg),
        )

    side_var = rng.choice(side_candidates)
    side_val = bool((bits >> side_var) & 1)
    # Choose AND vs OR (accounting for rule mutation swap_and_or)
    want_eff_and = rng.random() < 0.5
    op: Literal["AND", "OR"]
    if rules.swap_and_or:
        op = "OR" if want_eff_and else "AND"
    else:
        op = "AND" if want_eff_and else "OR"

    # For crit_var to propagate without absorption:
    # - effective AND requires side literal == True
    # - effective OR  requires side literal == False
    desired_side_lit = want_eff_and
    side_neg = (side_val != desired_side_lit)

    crit_lit = LiteralRef(crit_var, crit_neg)
    side_lit = LiteralRef(side_var, side_neg)

    # Randomize left/right operand order to defeat left-only / right-only proxies
    if rng.random() < 0.5:
        left, right = crit_lit, side_lit
    else:
        left, right = side_lit, crit_lit

    return AssignRule(
        left=left,
        op=op,
        right=right,
        target=LiteralRef(dst_var, dst_neg),
    )


def _build_logic_chain_episode(
    rng: random.Random,
    depth: int,
    rules: RuleConfig,
    *,
    target_label: TruthValue | None = None,
) -> LogicEpisode:
    """Construct a depth-step sequential logic chain with causal sensitivity and distractors."""
    init_bits = rng.randrange(0, 1 << NUM_PROPOSITIONS)
    bits = init_bits
    clauses: list[LogicClause] = []

    crit_var = rng.randrange(NUM_PROPOSITIONS)
    # Keep token length <= MAX_SEQ_LEN (128) even at depth=20, and <= 64 at depth<=5
    binary_prob = 0.65 if depth <= 12 else 0.45
    allow_extra_not = depth <= 14

    recent_targets: list[int] = [crit_var]
    for step in range(depth):
        # Pick destination distinct from crit_var (encourages register circulation across P0..P7)
        dst_choices = [i for i in range(NUM_PROPOSITIONS) if i != crit_var]
        dst_var = rng.choice(dst_choices)

        # Diamond fan-in: bias side_candidates toward recently computed registers
        side_pool = [i for i in range(NUM_PROPOSITIONS) if i not in (crit_var, dst_var)]
        recent_side = [v for v in recent_targets if v in side_pool]
        if recent_side and rng.random() < 0.6:
            side_candidates = recent_side
        else:
            side_candidates = side_pool

        force_binary = (rng.random() < binary_prob) or (step == depth - 1 and depth <= 16)
        rule = _make_sensitizing_rule(
            rng,
            bits,
            crit_var,
            dst_var,
            side_candidates,
            rules,
            force_binary=force_binary,
            allow_extra_not=allow_extra_not,
        )

        # On final step, adjust target polarity to match requested stratified target_label
        if step == depth - 1 and target_label in (TruthValue.T, TruthValue.F):
            test_bits = _eval_rule_on_bits(bits, rule, rules)
            actual_val = bool((test_bits >> dst_var) & 1)
            want_val = target_label == TruthValue.T
            if actual_val != want_val:
                rule = AssignRule(
                    left=rule.left,
                    op=rule.op,
                    right=rule.right,
                    target=LiteralRef(dst_var, not rule.target.negated),
                )

        bits = _eval_rule_on_bits(bits, rule, rules)
        clauses.append(rule)
        crit_var = dst_var
        recent_targets.append(dst_var)
        if len(recent_targets) > 4:
            recent_targets.pop(0)

    query_var = crit_var

    # Post-target distractors on unrelated registers defeat "read last rule" shortcuts
    max_distractors = 1 if depth <= 15 else 0
    num_distractors = rng.randint(0, max_distractors) if max_distractors > 0 else 0
    for _ in range(num_distractors):
        other_vars = [i for i in range(NUM_PROPOSITIONS) if i != query_var]
        d_dst = rng.choice(other_vars)
        d_src = rng.choice([i for i in range(NUM_PROPOSITIONS) if i != d_dst])
        d_rule = AssignRule(
            left=LiteralRef(d_src, rng.random() < 0.5),
            op="ID",
            right=None,
            target=LiteralRef(d_dst, rng.random() < 0.5),
        )
        # Ensure we stay inside length budget
        cand = LogicEpisode(
            init_state=tuple(
                TruthValue.T if ((init_bits >> i) & 1) else TruthValue.F
                for i in range(NUM_PROPOSITIONS)
            ),
            clauses=tuple(clauses + [d_rule]),
            query_var=query_var,
        )
        max_len = TRAIN_MAX_SEQ_LEN if depth <= 5 else MAX_SEQ_LEN
        if len(serialize_prompt(cand)) <= max_len:
            clauses.append(d_rule)

    init_state = tuple(
        TruthValue.T if ((init_bits >> i) & 1) else TruthValue.F
        for i in range(NUM_PROPOSITIONS)
    )
    return LogicEpisode(
        init_state=init_state,
        clauses=tuple(clauses),
        query_var=query_var,
        target=None,
    )


def _build_logic_reductio_episode(
    rng: random.Random,
    depth: int,
    rules: RuleConfig,
    *,
    target_label: TruthValue | None = None,
) -> LogicEpisode:
    """Construct a reductio ad absurdum episode with 1 UNK hypothesis & terminal assertion.

    The hypothesis variable P_k propagates through all `depth` steps so that the
    two counterfactual worlds (P_k=T vs P_k=F) diverge ONLY at the terminal constraint
    (no early contradiction).
    """
    init_bits = rng.randrange(0, 1 << NUM_PROPOSITIONS)
    hyp_var = rng.randrange(NUM_PROPOSITIONS)
    want_target = target_label if target_label in (TruthValue.T, TruthValue.F, TruthValue.CONTRA) else (
        TruthValue.T if rng.random() < 0.5 else TruthValue.F
    )

    # Start from both worlds: world_t has hyp_var=1, world_f has hyp_var=0
    bits_t = init_bits | (1 << hyp_var)
    bits_f = init_bits & ~(1 << hyp_var)

    clauses: list[LogicClause] = []
    crit_var = hyp_var
    binary_prob = 0.60 if depth <= 12 else 0.40
    allow_extra_not = depth <= 13

    for step in range(depth):
        dst_choices = [
            i for i in range(NUM_PROPOSITIONS) if i not in (crit_var, hyp_var)
        ]
        dst_var = rng.choice(dst_choices)

        # Side variable must have IDENTICAL value in both worlds so both worlds sensitize cleanly
        same_side = [
            i
            for i in range(NUM_PROPOSITIONS)
            if i not in (crit_var, dst_var)
            and (((bits_t >> i) & 1) == ((bits_f >> i) & 1))
        ]
        force_binary = bool(same_side) and (rng.random() < binary_prob)
        rule = _make_sensitizing_rule(
            rng,
            bits_t,
            crit_var,
            dst_var,
            same_side,
            rules,
            force_binary=force_binary,
            allow_extra_not=allow_extra_not,
        )
        bits_t = _eval_rule_on_bits(bits_t, rule, rules)
        bits_f = _eval_rule_on_bits(bits_f, rule, rules)
        clauses.append(rule)
        crit_var = dst_var

    # At step `depth`, crit_var has opposite values in world_t vs world_f!
    val_t = bool((bits_t >> crit_var) & 1)
    val_f = bool((bits_f >> crit_var) & 1)

    if want_target == TruthValue.CONTRA:
        # Assert two contradictory terminal constraints on crit_var -> both worlds contradict
        clauses.append(AssertClause(var_idx=crit_var, expected=True))
        clauses.append(AssertClause(var_idx=crit_var, expected=False))
    elif want_target == TruthValue.T:
        # Assert the value that ONLY world_t satisfies -> world_f contradicts -> P_k = T
        clauses.append(AssertClause(var_idx=crit_var, expected=val_t))
    else:
        # Assert the value that ONLY world_f satisfies -> world_t contradicts -> P_k = F
        clauses.append(AssertClause(var_idx=crit_var, expected=val_f))

    init_state = tuple(
        TruthValue.UNK
        if i == hyp_var
        else (TruthValue.T if ((init_bits >> i) & 1) else TruthValue.F)
        for i in range(NUM_PROPOSITIONS)
    )
    return LogicEpisode(
        init_state=init_state,
        clauses=tuple(clauses),
        query_var=hyp_var,
        target=None,
    )


# ---------------------------------------------------------------------------
# Code Generator (8x8 Grid + R0 + Mini-Stack via Trace-First Wall Carving)
# ---------------------------------------------------------------------------

def _step_cell(x: int, y: int, d: int, fwd_step: int = 1) -> tuple[int, int]:
    dx, dy = DIR_DELTAS[d]
    return x + dx * fwd_step, y + dy * fwd_step


def _in_bounds(x: int, y: int, grid_size: int = GRID_SIZE) -> bool:
    return 0 <= x < grid_size and 0 <= y < grid_size


def _apply_reg_local(val: int, rules: RuleConfig) -> int:
    if rules.reg_overflow_mode == "wrap":
        span = rules.reg_max - rules.reg_min + 1
        return rules.reg_min + ((val - rules.reg_min) % span)
    return max(rules.reg_min, min(rules.reg_max, val))


def _build_code_episode(
    rng: random.Random,
    depth: int,
    rules: RuleConfig,
    *,
    require_collision: bool | None = None,
) -> CodeEpisode:
    """Trace-first wall-carving procedural generator with exact executed step count == depth."""
    want_collision = require_collision if require_collision is not None else (rng.random() < 0.5)

    # Start near center so all 4 directions have room for open or carved-wall moves
    start_x = rng.randint(1, GRID_SIZE - 2)
    start_y = rng.randint(1, GRID_SIZE - 2)
    start_d = rng.randrange(4)
    start_r0 = rng.randint(1, 12)

    x, y, d, r0 = start_x, start_y, start_d, start_r0
    hit_wall = False
    stack: list[int] = []
    walls: set[Coord] = set()
    open_cells: set[Coord] = {Coord(x, y)}
    had_collision = False

    program: list[CodeStmt] = []
    remaining = depth

    def sim_atomic(op: str) -> None:
        nonlocal x, y, d, r0, hit_wall, had_collision
        if op == "FWD":
            nx, ny = _step_cell(x, y, d, rules.fwd_step)
            blocked = (not _in_bounds(nx, ny, rules.grid_size)) or (Coord(nx, ny) in walls)
            if blocked:
                hit_wall = True
                had_collision = True
                if rules.wall_bounce_turn:
                    d = (d + rules.wall_bounce_turn) & 3
            else:
                x, y = nx, ny
                open_cells.add(Coord(x, y))
                hit_wall = False
        elif op == "TURN_L":
            d = (d + rules.turn_l_delta) & 3
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False
        elif op == "TURN_R":
            d = (d + rules.turn_r_delta) & 3
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False
        elif op == "ADD_1":
            r0 = _apply_reg_local(r0 + rules.add_delta, rules)
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False
        elif op == "SUB_1":
            r0 = _apply_reg_local(r0 + rules.sub_delta, rules)
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False
        elif op == "PUSH":
            if len(stack) < MAX_STACK_DEPTH:
                stack.append(r0)
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False
        elif op == "POP":
            if stack:
                r0 = stack.pop()
            if rules.hit_wall_reset_policy == "on_any_op":
                hit_wall = False

    def try_carve_wall_ahead() -> bool:
        """Place a wall ahead if possible (or rely on existing wall/border)."""
        nx, ny = _step_cell(x, y, d, rules.fwd_step)
        if not _in_bounds(nx, ny, rules.grid_size):
            return True
        c = Coord(nx, ny)
        if c in walls:
            return True
        if c not in open_cells and len(walls) < 6:
            walls.add(c)
            return True
        return False

    def can_move_open_ahead() -> bool:
        nx, ny = _step_cell(x, y, d, rules.fwd_step)
        return _in_bounds(nx, ny, rules.grid_size) and (Coord(nx, ny) not in walls)

    def make_branch_pair(
        then_ops: tuple[str, ...], else_ops: tuple[str, ...]
    ) -> tuple[CodeStmt, CodeStmt]:
        t_stmt: CodeStmt = (
            AtomicOp(then_ops[0])  # type: ignore[arg-type]
            if len(then_ops) == 1
            else BlockStmt(tuple(AtomicOp(o) for o in then_ops))  # type: ignore[arg-type]
        )
        e_stmt: CodeStmt = (
            AtomicOp(else_ops[0])  # type: ignore[arg-type]
            if len(else_ops) == 1
            else BlockStmt(tuple(AtomicOp(o) for o in else_ops))  # type: ignore[arg-type]
        )
        return t_stmt, e_stmt

    used_repeat = False
    used_stack = False
    used_if_nz = False

    while remaining > 0:
        # 1. Insert REPEAT_2 or REPEAT_3 block for depth >= 6 (non-commutative loop!)
        if (
            not used_repeat
            and depth >= 6
            and remaining >= 6
            and (rng.random() < 0.45 or remaining <= 9)
        ):
            rep_k: Literal[2, 3] = 3 if (remaining >= 9 and rng.random() < 0.45) else 2
            # Body has fixed 3 atomic steps per iteration: FWD + IF_WALL (2-op) ELSE (2-op)
            # First ensure if collision is forbidden we have open space or turn away
            turn_hit = rng.choice(["TURN_R", "TURN_L"])
            turn_open = "TURN_L" if turn_hit == "TURN_R" else "TURN_R"
            reg_hit = rng.choice(["ADD_1", "SUB_1"])
            reg_open = "SUB_1" if reg_hit == "ADD_1" else "ADD_1"

            # Snapshot state to test whether repeat satisfies collision constraint
            snap = (x, y, d, r0, hit_wall, list(stack), set(walls), set(open_cells), had_collision)
            if want_collision and not had_collision:
                # Try carving wall 1 or 2 steps ahead so iteration 1 or 2 hits a wall!
                if rng.random() < 0.5:
                    try_carve_wall_ahead()
                else:
                    nx1, ny1 = _step_cell(x, y, d, rules.fwd_step)
                    if _in_bounds(nx1, ny1) and Coord(nx1, ny1) not in walls:
                        nx2, ny2 = _step_cell(nx1, ny1, d, rules.fwd_step)
                        if _in_bounds(nx2, ny2) and Coord(nx2, ny2) not in open_cells and len(walls) < 6:
                            walls.add(Coord(nx2, ny2))

            then_b, else_b = make_branch_pair((turn_hit, reg_hit), (turn_open, reg_open))
            body = BlockStmt(
                (
                    AtomicOp("FWD"),
                    IfStmt(cond="IF_WALL", then_branch=then_b, else_branch=else_b),
                )
            )
            eff_iters = rules.repeat_2_count if rep_k == 2 else rules.repeat_3_count
            ok_repeat = True
            for _ in range(eff_iters):
                sim_atomic("FWD")
                if not want_collision and had_collision:
                    ok_repeat = False
                    break
                cond = (not hit_wall) if rules.if_wall_invert else hit_wall
                chosen = (turn_hit, reg_hit) if cond else (turn_open, reg_open)
                for op in chosen:
                    sim_atomic(op)

            if ok_repeat and remaining >= 3 * eff_iters:
                program.append(RepeatStmt(count=rep_k, body=body))
                remaining -= 3 * eff_iters
                used_repeat = True
                continue
            else:
                # Roll back snapshot and fall through to finer step builders
                x, y, d, r0, hit_wall, stack, walls, open_cells, had_collision = snap

        # 2. Mini-stack speculative pattern: PUSH + ADD_1/SUB_1 + IF_WALL/IF_NZ (POP) ELSE (ADD_1/SUB_1)
        if (
            not used_stack
            and depth >= 4
            and remaining >= 3
            and len(stack) < MAX_STACK_DEPTH
            and rng.random() < 0.40
        ):
            mod_op = "ADD_1" if r0 < 14 else "SUB_1"
            alt_op = "SUB_1" if mod_op == "ADD_1" else "ADD_1"
            cond_type: Literal["IF_WALL", "IF_NZ"] = "IF_WALL" if hit_wall else "IF_NZ"
            if cond_type == "IF_NZ":
                used_if_nz = True
            t_stmt, e_stmt = make_branch_pair(("POP",), (alt_op,))
            program.append(AtomicOp("PUSH"))
            sim_atomic("PUSH")
            program.append(AtomicOp(mod_op))  # type: ignore[arg-type]
            sim_atomic(mod_op)
            program.append(IfStmt(cond=cond_type, then_branch=t_stmt, else_branch=e_stmt))
            cond_val = (
                ((not hit_wall) if rules.if_wall_invert else hit_wall)
                if cond_type == "IF_WALL"
                else ((r0 == 0) if rules.if_nz_invert else (r0 != 0))
            )
            sim_atomic("POP" if cond_val else alt_op)
            remaining -= 3
            used_stack = True
            continue

        # 3. FWD + IF_WALL (...) ELSE (...) collision/branch motif (2 or 3 steps)
        if remaining >= 2 and (
            (want_collision and not had_collision) or rng.random() < 0.55
        ):
            if want_collision and not had_collision:
                carved = try_carve_wall_ahead()
                if not carved:
                    # Turn toward a cell where we can carve or hit the border
                    program.append(AtomicOp("TURN_R"))
                    sim_atomic("TURN_R")
                    remaining -= 1
                    continue
            elif not want_collision and not can_move_open_ahead():
                # Turn to an open neighbor so we don't collide
                turn_op = "TURN_R"
                d_right = (d + rules.turn_r_delta) & 3
                nxr, nyr = _step_cell(x, y, d_right, rules.fwd_step)
                if not (_in_bounds(nxr, nyr) and Coord(nxr, nyr) not in walls):
                    turn_op = "TURN_L"
                program.append(AtomicOp(turn_op))  # type: ignore[arg-type]
                sim_atomic(turn_op)
                remaining -= 1
                continue
            elif want_collision and had_collision and rng.random() < 0.35:
                try_carve_wall_ahead()

            program.append(AtomicOp("FWD"))
            sim_atomic("FWD")
            remaining -= 1

            if remaining >= 2 and rng.random() < 0.5:
                t_ops = (rng.choice(["TURN_R", "TURN_L"]), rng.choice(["ADD_1", "SUB_1"]))
                e_ops = (
                    "TURN_L" if t_ops[0] == "TURN_R" else "TURN_R",
                    "SUB_1" if t_ops[1] == "ADD_1" else "ADD_1",
                )
                t_b, e_b = make_branch_pair(t_ops, e_ops)
                program.append(IfStmt(cond="IF_WALL", then_branch=t_b, else_branch=e_b))
                cond_val = (not hit_wall) if rules.if_wall_invert else hit_wall
                for op in (t_ops if cond_val else e_ops):
                    sim_atomic(op)
                remaining -= 2
            elif remaining >= 1:
                t_op = rng.choice(["TURN_R", "TURN_L"])
                e_op = "TURN_L" if t_op == "TURN_R" else "TURN_R"
                t_b, e_b = make_branch_pair((t_op,), (e_op,))
                program.append(IfStmt(cond="IF_WALL", then_branch=t_b, else_branch=e_b))
                cond_val = (not hit_wall) if rules.if_wall_invert else hit_wall
                sim_atomic(t_op if cond_val else e_op)
                remaining -= 1
            continue

        # 4. IF_NZ register-to-grid coupling branch (1 step)
        if not used_if_nz and remaining >= 1 and rng.random() < 0.45:
            t_op = rng.choice(["TURN_R", "ADD_1"])
            e_op = "TURN_L" if t_op == "TURN_R" else "SUB_1"
            t_b, e_b = make_branch_pair((t_op,), (e_op,))
            program.append(IfStmt(cond="IF_NZ", then_branch=t_b, else_branch=e_b))
            cond_val = (r0 == 0) if rules.if_nz_invert else (r0 != 0)
            sim_atomic(t_op if cond_val else e_op)
            remaining -= 1
            used_if_nz = True
            continue

        # 5. Single atomic filler (respects collision quota)
        if can_move_open_ahead() and rng.random() < 0.55:
            op = "FWD"
        else:
            choices = ["TURN_L", "TURN_R", "ADD_1", "SUB_1"]
            if stack and rng.random() < 0.3:
                choices.append("POP")
            op = rng.choice(choices)
        program.append(AtomicOp(op))  # type: ignore[arg-type]
        sim_atomic(op)
        remaining -= 1

    # Add 1..3 distractor walls on untouched cells to remove spatial-density shortcuts
    unused_cells = [
        Coord(cx, cy)
        for cy in range(GRID_SIZE)
        for cx in range(GRID_SIZE)
        if Coord(cx, cy) not in open_cells and Coord(cx, cy) not in walls
    ]
    rng.shuffle(unused_cells)
    target_walls = min(len(walls) + rng.randint(1, 3), 6)
    for cell in unused_cells:
        if len(walls) >= target_walls:
            break
        walls.add(cell)

    # Optionally append HALT if length permits
    max_len = TRAIN_MAX_SEQ_LEN if depth <= 5 else MAX_SEQ_LEN
    ep = CodeEpisode(
        initial_state=GridState(
            pos=Coord(start_x, start_y),
            direction=Direction(start_d),
            r0=start_r0,
            walls=frozenset(walls),
        ),
        program=tuple(program),
        target=None,
    )
    if len(serialize_prompt(ep)) + 1 <= max_len:
        ep = CodeEpisode(
            initial_state=ep.initial_state,
            program=tuple(program) + (AtomicOp("HALT"),),
            target=None,
        )
    return ep


# ---------------------------------------------------------------------------
# Public Generator APIs
# ---------------------------------------------------------------------------

def generate_sample(
    task_type: GeneratorTaskType,
    depth: int,
    seed: int,
    *,
    rule_variant: RuleConfig = STANDARD_RULES,
    target_label: TruthValue | None = None,
    require_collision: bool | None = None,
    require_variant_divergence: bool = False,
    split: SplitName = "train",
    index: int = 0,
    exclude_hashes: set[str] | None = None,
    max_retries: int = 96,
) -> GeneratedSample:
    """Deterministically generate and oracle-verify one GearLang sample of exact `depth`."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    executor = GearLangExecutor(rules=rule_variant)
    std_executor = GearLangExecutor(rules=STANDARD_RULES)
    max_len = TRAIN_MAX_SEQ_LEN if depth <= 5 else MAX_SEQ_LEN

    for attempt in range(max_retries):
        s = derive_seed(seed, split, task_type, depth, rule_variant.fingerprint(), index, attempt)
        rng = random.Random(s)

        if task_type == "logic_chain":
            ep: Episode = _build_logic_chain_episode(
                rng, depth, rule_variant, target_label=target_label
            )
        elif task_type == "logic_reductio":
            ep = _build_logic_reductio_episode(
                rng, depth, rule_variant, target_label=target_label
            )
        elif task_type == "code_grid_stack":
            ep = _build_code_episode(
                rng, depth, rule_variant, require_collision=require_collision
            )
        else:
            raise ValueError(f"Unknown task_type: {task_type!r}")

        if validate_episode(ep, max_seq_len=max_len):
            continue

        c_hash = episode_canonical_hash(ep)
        if exclude_hashes is not None and c_hash in exclude_hashes:
            continue

        compiled = executor.compile_task(ep, rules=rule_variant, record_trace=True)
        if compiled.oracle_error is not None:
            continue

        # Enforce exact true_depth == depth
        if task_type == "code_grid_stack":
            if compiled.actual_steps != depth:
                continue
            if require_collision is not None and compiled.had_collision != require_collision:
                continue
            ans_obj: TruthValue | CodeTarget = compiled.expected_code  # type: ignore[assignment]
            ep_with_target: Episode = CodeEpisode(
                initial_state=ep.initial_state,  # type: ignore[union-attr]
                program=ep.program,  # type: ignore[union-attr]
                target=compiled.expected_code,
            )
        else:
            # For logic_chain, verify counterfactual sensitivity of step 0's critical bit
            assert isinstance(ep, LogicEpisode)
            if target_label is not None and compiled.expected_logic != target_label:
                continue
            if task_type == "logic_chain":
                if compiled.expected_logic not in (TruthValue.T, TruthValue.F):
                    continue
                if compiled.actual_steps < depth:
                    continue
            else:
                # logic_reductio must resolve through depth steps
                if compiled.actual_steps != depth:
                    continue
            ans_obj = compiled.expected_logic  # type: ignore[assignment]
            ep_with_target = LogicEpisode(
                init_state=ep.init_state,
                clauses=ep.clauses,
                query_var=ep.query_var,
                target=compiled.expected_logic,
            )

        if require_variant_divergence and rule_variant != STANDARD_RULES:
            std_comp = std_executor.compile_task(ep, rules=STANDARD_RULES, record_trace=False)
            if std_comp.expected_tokens == compiled.expected_tokens:
                continue

        prompt_tokens = serialize_prompt(ep_with_target)
        prompt_ids = tuple(TOKENIZER.encode(prompt_tokens))
        target_ids, target_mask = TOKENIZER.encode_target(ans_obj)
        sample_id = f"{split}_{task_type}_d{depth}_{index:05d}"

        encoded = EncodedSample(
            schema_version=SCHEMA_VERSION,
            sample_id=sample_id,
            task_type=compiled.task_type,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            target_mask=target_mask,
            true_depth=depth,
            canonical_hash=c_hash,
            rule_variant=rule_variant.name,
            meta={
                "gen_task_type": task_type,
                "seed": seed,
                "attempt": attempt,
                "actual_steps": compiled.actual_steps,
                "had_collision": compiled.had_collision,
                "had_contradiction": compiled.had_contradiction,
                "prompt_len": len(prompt_ids),
            },
        )
        return GeneratedSample(
            sample_id=sample_id,
            gen_task_type=task_type,
            episode=ep_with_target,
            encoded=encoded,
            compiled=compiled,
            prompt_text=" ".join(prompt_tokens),
            target_text=" ".join(serialize_target(ans_obj)),
        )

    raise RuntimeError(
        f"Failed to generate valid sample for {task_type} depth={depth} seed={seed} "
        f"within {max_retries} retries"
    )


def generate_dataset(
    split: SplitName,
    task_types: Sequence[GeneratorTaskType],
    depths: Sequence[int],
    num_samples: int,
    *,
    base_seed: int = 20261212,
    rule_variant: RuleConfig = STANDARD_RULES,
    exclude_hashes: set[str] | None = None,
    require_variant_divergence: bool = False,
) -> list[GeneratedSample]:
    """Generate a stratified, leak-free dataset balanced across tasks, depths, and labels."""
    if num_samples <= 0:
        return []
    seen: set[str] = set(exclude_hashes) if exclude_hashes is not None else set()
    cells = [(t, d) for t in task_types for d in depths]
    samples: list[GeneratedSample] = []

    cell_counts: dict[tuple[GeneratorTaskType, int], int] = {c: 0 for c in cells}

    for idx in range(num_samples):
        t_type, d = cells[idx % len(cells)]
        c_idx = cell_counts[(t_type, d)]
        cell_counts[(t_type, d)] = c_idx + 1

        target_label: TruthValue | None = None
        req_coll: bool | None = None
        if t_type in ("logic_chain", "logic_reductio"):
            target_label = TruthValue.T if (c_idx % 2 == 0) else TruthValue.F
        elif t_type == "code_grid_stack":
            req_coll = (c_idx % 2 == 0)

        sample = generate_sample(
            task_type=t_type,
            depth=d,
            seed=base_seed,
            rule_variant=rule_variant,
            target_label=target_label,
            require_collision=req_coll,
            require_variant_divergence=require_variant_divergence,
            split=split,
            index=idx,
            exclude_hashes=seen,
        )
        seen.add(sample.encoded.canonical_hash)
        samples.append(sample)

    return samples


# ---------------------------------------------------------------------------
# Human Visual Inspection Formatter (out/M0_gearlang_samples.txt)
# ---------------------------------------------------------------------------

def _render_ascii_grid(ep: CodeEpisode, trace: Sequence[dict[str, Any]]) -> list[str]:
    grid = [["." for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    for w in ep.initial_state.walls:
        grid[w.y][w.x] = "#"
    for rec in trace:
        px, py = rec["pos"]
        if grid[py][px] == ".":
            grid[py][px] = "*"
    sx, sy = ep.initial_state.pos.x, ep.initial_state.pos.y
    grid[sy][sx] = "S"
    if ep.target is not None:
        ex, ey = ep.target.pos.x, ep.target.pos.y
        grid[ey][ex] = "E" if (ex, ey) != (sx, sy) else "@"
    lines = ["  x: 0 1 2 3 4 5 6 7"]
    for gy in range(GRID_SIZE):
        lines.append(f"  y={gy}: " + " ".join(grid[gy]))
    return lines


def render_samples_report(
    *,
    depths: Sequence[int] = (3, 5, 10, 16, 20),
    seed: int = 42,
) -> str:
    """Render the plain-ASCII M0 visual inspection artifact (INV-5)."""
    executor = GearLangExecutor()
    lines: list[str] = [
        "========================================================================",
        "HAGURUMA-CHAN M0 VISUAL ARTIFACT: GEARLANG SAMPLES",
        f"schema_version: {SCHEMA_VERSION} | vocab_size: {VOCAB_SIZE}/64 | seed: {seed}",
        f"vocab_sha256: {VOCAB_SHA256[:16]}...",
        f"domains: logic_chain, logic_reductio, code_grid_stack | depths: {list(depths)}",
        "========================================================================",
        "",
    ]

    all_samples: list[GeneratedSample] = []
    sample_no = 0

    for d in depths:
        for idx_t, t_type in enumerate(("logic_chain", "logic_reductio", "code_grid_stack")):
            sample_no += 1
            sample = generate_sample(
                task_type=t_type,  # type: ignore[arg-type]
                depth=d,
                seed=seed,
                require_collision=(d % 2 == 1 or d >= 10) if t_type == "code_grid_stack" else None,
                split="test_ood_depth" if d >= 6 else "train",
                index=sample_no,
            )
            all_samples.append(sample)
            comp = sample.compiled
            gold_res = executor.evaluate(comp, sample.target_text)

            lines.append(
                f"[SAMPLE {sample_no:02d}] domain={t_type} | depth={d} | "
                f"actual_steps={comp.actual_steps} | prompt_len={len(sample.encoded.prompt_ids)} | seed={seed}"
            )
            lines.append(f"PROMPT: {sample.prompt_text}")
            lines.append(f"GOLD_ANSWER: {sample.target_text}")

            if isinstance(sample.episode, CodeEpisode):
                st = sample.episode.initial_state
                wall_list = sorted((w.x, w.y) for w in st.walls)
                lines.append(
                    f"INIT_STATE: pos=({st.pos.x},{st.pos.y}) dir={DIR_TOKENS[int(st.direction)]} "
                    f"R0={st.r0} walls={wall_list}"
                )
                lines.append("GRID_8x8 (S=Start, E=End, @=Start=End, #=Wall, *=Path, .=Empty):")
                lines.extend(_render_ascii_grid(sample.episode, comp.oracle_trace))
                lines.append(f"EXEC_TRACE ({len(comp.oracle_trace)} entries):")
                for rec in comp.oracle_trace:
                    ev = f" [{rec['event']}]" if "event" in rec else ""
                    if rec["op"] == "HALT":
                        lines.append(
                            f"  step {rec['step']:02d}: op=HALT   pos={rec['pos']} dir={rec['dir']} "
                            f"R0={rec['r0']} stack={list(rec['stack'])}{ev}"
                        )
                    else:
                        lines.append(
                            f"  step {rec['step']:02d}: op={rec['op']:<6} "
                            f"pos={rec['from_pos']}->{rec['pos']} "
                            f"dir={rec['from_dir']}->{rec['dir']} "
                            f"R0={rec['from_r0']}->{rec['r0']} "
                            f"hit={int(rec['hit_wall'])} stack={list(rec['stack'])}{ev}"
                        )
                # Construct representative wrong answers (wrong_state, wall_collision, syntax_err)
                exp = comp.expected_code
                assert exp is not None
                wrong_r0 = (exp.r0 + 3) % (MAX_REG_VAL + 1)
                wrong_state_pred = f"{exp.pos.x} {exp.pos.y} {DIR_TOKENS[int(exp.direction)]} {wrong_r0}"
                res_wrong = executor.evaluate(comp, wrong_state_pred)
                lines.append(
                    f"EXEC_CHECK (gold):       ok={gold_res['ok']} error={gold_res['error_code']} "
                    f"step_failed={gold_res['step_failed']} surprise={gold_res['surprise']:.3f}"
                )
                lines.append(
                    f"EXEC_CHECK (wrong_r0):   ok={res_wrong['ok']} error={res_wrong['error_code']} "
                    f"step_failed={res_wrong['step_failed']} surprise={res_wrong['surprise']:.3f} "
                    f"(pred={wrong_state_pred})"
                )
                if sample.episode.initial_state.walls:
                    w0 = sorted(sample.episode.initial_state.walls, key=lambda c: (c.y, c.x))[0]
                    wall_pred = f"{w0.x} {w0.y} {DIR_TOKENS[int(exp.direction)]} {exp.r0}"
                    res_wall = executor.evaluate(comp, wall_pred)
                    lines.append(
                        f"EXEC_CHECK (in_wall):    ok={res_wall['ok']} error={res_wall['error_code']} "
                        f"step_failed={res_wall['step_failed']} surprise={res_wall['surprise']:.3f} "
                        f"(pred={wall_pred})"
                    )
                res_syn = executor.evaluate(comp, "[PAD] [EOS]")
                lines.append(
                    f"EXEC_CHECK (syntax_err): ok={res_syn['ok']} error={res_syn['error_code']} "
                    f"step_failed={res_syn['step_failed']} surprise={res_syn['surprise']:.3f}"
                )
            else:
                lines.append(f"DERIVATION_TRACE ({len(comp.oracle_trace)} entries):")
                for rec in comp.oracle_trace:
                    br = f"[{rec['branch']}] " if "branch" in rec else ""
                    if rec["kind"] == "assign":
                        lines.append(
                            f"  step {rec['step']:02d}: {br}assign {rec['target']}: "
                            f"{rec['before']} -> {rec['after']} (bits={rec['state_bits']:08b})"
                        )
                    else:
                        status = "OK" if rec["ok"] else "CONTRADICTION"
                        lines.append(
                            f"  step {rec['step']:02d}: {br}assert {rec['var']}=={rec['expected']} "
                            f"(actual={rec['actual']}) => {status}"
                        )
                wrong_tv = "F" if sample.target_text == "T" else "T"
                res_wrong = executor.evaluate(comp, wrong_tv)
                res_syn = executor.evaluate(comp, "FWD")
                lines.append(
                    f"EXEC_CHECK (gold):       ok={gold_res['ok']} error={gold_res['error_code']} "
                    f"step_failed={gold_res['step_failed']} surprise={gold_res['surprise']:.3f}"
                )
                lines.append(
                    f"EXEC_CHECK (flipped):    ok={res_wrong['ok']} error={res_wrong['error_code']} "
                    f"step_failed={res_wrong['step_failed']} surprise={res_wrong['surprise']:.3f} "
                    f"(pred={wrong_tv})"
                )
                lines.append(
                    f"EXEC_CHECK (syntax_err): ok={res_syn['ok']} error={res_syn['error_code']} "
                    f"step_failed={res_syn['step_failed']} surprise={res_syn['surprise']:.3f}"
                )
            lines.append("")

    # Micro-benchmark on the generated sample set (cold parse + execute + evaluate)
    timings_ms: list[float] = []
    for s in all_samples:
        for _ in range(10):
            t0 = time.perf_counter()
            res = executor.evaluate(s.prompt_text, s.target_text)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert res["ok"] is True
            timings_ms.append(dt_ms)
    timings_ms.sort()
    mean_ms = statistics.mean(timings_ms)
    p95_ms = timings_ms[int(0.95 * (len(timings_ms) - 1))]
    max_plen = max(len(s.encoded.prompt_ids) for s in all_samples)

    lines.extend(
        [
            "========================================================================",
            "SUMMARY CHECK",
            f"total_samples: {len(all_samples)} | all_gold_ok: True | max_prompt_len: {max_plen}/{MAX_SEQ_LEN}",
            f"exec_mean_ms: {mean_ms:.4f} | exec_p95_ms: {p95_ms:.4f} | budget: < 1.0000 ms",
            "========================================================================",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate GearLang v0.1 visual inspection samples report."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/M0_gearlang_samples.txt"),
        help="Destination path for visual artifact text file.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed.")
    parser.add_argument(
        "--depths",
        type=str,
        default="3,5,10,16,20",
        help="Comma-separated depths to include in the visual report.",
    )
    args = parser.parse_args(argv)
    depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
    report = render_samples_report(depths=depths, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {args.out} ({len(report)} bytes, depths={list(depths)}, seed={args.seed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
