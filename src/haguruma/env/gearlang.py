"""GearLang v0.1 language specification, vocabulary, AST, parser, and schema contract.

Single source of truth for the Haguruma-chan Stage 1 terrarium (M0-M4).
Pure Python standard library only (INV-1: CPU-first, zero heavy dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import hashlib
from typing import Any, Final, Literal, Mapping, Sequence


# ---------------------------------------------------------------------------
# Schema & Vocabulary Constants (drift_checks contract)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[str] = "gearlang_v0.1"
VOCAB_SIZE: Final[int] = 64
GRID_SIZE: Final[int] = 8
MAX_REG_VAL: Final[int] = 15
NUM_PROPOSITIONS: Final[int] = 8
L_OUT: Final[int] = 4
MAX_SEQ_LEN: Final[int] = 128
TRAIN_MAX_SEQ_LEN: Final[int] = 64
MAX_STACK_DEPTH: Final[int] = 4
MAX_CONTROL_DEPTH: Final[int] = 4
MAX_EXEC_STEPS: Final[int] = 128

# Exact 64-token vocabulary table (IDs 0..63).
# - 0..9:   Common structure tokens (10)
# - 10..11: Block parentheses (2)
# - 12..19: Proposition registers P0..P7 (8)
# - 20..23: Truth / Logic result tokens (4)
# - 24..27: Logic operators (4)
# - 28..34: Grid state tags & clockwise directions (7)
# - 35..47: Procedural, control-flow, and mini-stack ops (13)
# - 48..63: Shared integer literals 0..15 (16; 0..7 double as grid coordinates)
ID_TO_TOKEN: Final[tuple[str, ...]] = (
    # 0..9
    "[PAD]",
    "[BOS]",
    "[EOS]",
    "[SEP]",
    "[TASK_LOGIC]",
    "[TASK_CODE]",
    "[RULE]",
    "[STATE]",
    "[QUERY]",
    "[ANS]",
    # 10..11
    "(",
    ")",
    # 12..19
    "P0",
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "P6",
    "P7",
    # 20..23
    "T",
    "F",
    "CONTRA",
    "UNK",
    # 24..27
    "NOT",
    "AND",
    "OR",
    "IMP",
    # 28..34
    "POS",
    "WALL",
    "R0",
    "N",
    "E",
    "S",
    "W",
    # 35..47
    "FWD",
    "TURN_L",
    "TURN_R",
    "IF_WALL",
    "ELSE",
    "IF_NZ",
    "ADD_1",
    "SUB_1",
    "REPEAT_2",
    "REPEAT_3",
    "PUSH",
    "POP",
    "HALT",
    # 48..63
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
)

assert len(ID_TO_TOKEN) == VOCAB_SIZE, f"Expected {VOCAB_SIZE} tokens, got {len(ID_TO_TOKEN)}"
assert len(set(ID_TO_TOKEN)) == VOCAB_SIZE, "Duplicate token detected in ID_TO_TOKEN"

TOKEN_TO_ID: Final[dict[str, int]] = {tok: idx for idx, tok in enumerate(ID_TO_TOKEN)}
VOCAB_SHA256: Final[str] = hashlib.sha256("\n".join(ID_TO_TOKEN).encode("utf-8")).hexdigest()

# Direct token ID constants for hot-path execution
PAD_ID: Final[int] = TOKEN_TO_ID["[PAD]"]
BOS_ID: Final[int] = TOKEN_TO_ID["[BOS]"]
EOS_ID: Final[int] = TOKEN_TO_ID["[EOS]"]
SEP_ID: Final[int] = TOKEN_TO_ID["[SEP]"]
TASK_LOGIC_ID: Final[int] = TOKEN_TO_ID["[TASK_LOGIC]"]
TASK_CODE_ID: Final[int] = TOKEN_TO_ID["[TASK_CODE]"]
RULE_ID: Final[int] = TOKEN_TO_ID["[RULE]"]
STATE_ID: Final[int] = TOKEN_TO_ID["[STATE]"]
QUERY_ID: Final[int] = TOKEN_TO_ID["[QUERY]"]
ANS_ID: Final[int] = TOKEN_TO_ID["[ANS]"]

LPAREN_ID: Final[int] = TOKEN_TO_ID["("]
RPAREN_ID: Final[int] = TOKEN_TO_ID[")"]

PROP_START_ID: Final[int] = TOKEN_TO_ID["P0"]
DIR_START_ID: Final[int] = TOKEN_TO_ID["N"]
INT_START_ID: Final[int] = TOKEN_TO_ID["0"]

LOGIC_ANS_IDS: Final[frozenset[int]] = frozenset(
    (TOKEN_TO_ID["T"], TOKEN_TO_ID["F"], TOKEN_TO_ID["CONTRA"], TOKEN_TO_ID["UNK"])
)
COORD_IDS: Final[frozenset[int]] = frozenset(range(INT_START_ID, INT_START_ID + GRID_SIZE))
DIR_IDS: Final[frozenset[int]] = frozenset(range(DIR_START_ID, DIR_START_ID + 4))
REG_IDS: Final[frozenset[int]] = frozenset(range(INT_START_ID, INT_START_ID + MAX_REG_VAL + 1))

ATOMIC_OPS: Final[frozenset[str]] = frozenset(
    ("FWD", "TURN_L", "TURN_R", "ADD_1", "SUB_1", "PUSH", "POP", "HALT")
)
PROP_TOKENS: Final[tuple[str, ...]] = tuple(f"P{i}" for i in range(NUM_PROPOSITIONS))
DIR_TOKENS: Final[tuple[str, ...]] = ("N", "E", "S", "W")
DIR_DELTAS: Final[tuple[tuple[int, int], ...]] = (
    (0, -1),  # N (top-left origin, matches DESIGN_SPEC example)
    (1, 0),   # E
    (0, 1),   # S
    (-1, 0),  # W
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GearLangError(Exception):
    """Base exception for GearLang errors."""


class GearLangTokenError(GearLangError):
    """Raised on unknown tokens or out-of-range token IDs."""


class GearLangSyntaxError(GearLangError):
    """Raised when a token stream violates GearLang grammar."""


class GearLangValidationError(GearLangError):
    """Raised when an episode violates semantic/domain bounds."""


class GearLangDecodeError(GearLangError):
    """Raised when target IDs cannot be decoded into a valid domain answer."""


# ---------------------------------------------------------------------------
# Enums & Semantic Rule Configuration (M3/M4 Rule Mutation Hook)
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    LOGIC = "LOGIC"
    CODE = "CODE"


class Direction(IntEnum):
    N = 0
    E = 1
    S = 2
    W = 3

    def turn_right(self) -> "Direction":
        return Direction((int(self) + 1) & 3)

    def turn_left(self) -> "Direction":
        return Direction((int(self) - 1) & 3)

    def delta(self) -> tuple[int, int]:
        return DIR_DELTAS[int(self)]

    @classmethod
    def from_token(cls, token: str) -> "Direction":
        if token == "N":
            return cls.N
        if token == "E":
            return cls.E
        if token == "S":
            return cls.S
        if token == "W":
            return cls.W
        raise GearLangSyntaxError(f"Invalid direction token: {token!r}")


class TruthValue(str, Enum):
    T = "T"
    F = "F"
    CONTRA = "CONTRA"
    UNK = "UNK"

    @classmethod
    def from_token(cls, token: str) -> "TruthValue":
        try:
            return cls(token)
        except ValueError as exc:
            raise GearLangSyntaxError(f"Invalid truth token: {token!r}") from exc


@dataclass(frozen=True, slots=True)
class RuleConfig:
    """Immutable semantic rule table for standard execution (M0-M2) and mutations (M3-M4)."""

    name: str = "standard"
    # Grid / procedural semantics
    grid_size: int = GRID_SIZE
    fwd_step: int = 1
    turn_l_delta: int = -1
    turn_r_delta: int = 1
    if_wall_invert: bool = False
    if_nz_invert: bool = False
    hit_wall_reset_policy: Literal["on_fwd", "on_any_op"] = "on_fwd"
    wall_bounce_turn: int = 0
    add_delta: int = 1
    sub_delta: int = -1
    reg_min: int = 0
    reg_max: int = MAX_REG_VAL
    reg_overflow_mode: Literal["clamp", "wrap"] = "clamp"
    repeat_2_count: int = 2
    repeat_3_count: int = 3
    # Logic semantics
    swap_and_or: bool = False
    invert_rule_rhs: bool = False

    def fingerprint(self) -> str:
        payload = (
            f"{self.name}|{self.grid_size}|{self.fwd_step}|{self.turn_l_delta}|"
            f"{self.turn_r_delta}|{self.if_wall_invert}|{self.if_nz_invert}|"
            f"{self.hit_wall_reset_policy}|{self.wall_bounce_turn}|"
            f"{self.add_delta}|{self.sub_delta}|{self.reg_min}|{self.reg_max}|"
            f"{self.reg_overflow_mode}|{self.repeat_2_count}|{self.repeat_3_count}|"
            f"{self.swap_and_or}|{self.invert_rule_rhs}"
        )
        return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()

    @classmethod
    def from_mutation(
        cls,
        preset: Literal[
            "standard",
            "swap_turns",
            "invert_if_wall",
            "swap_add_sub",
            "wrap_reg",
            "swap_and_or",
            "invert_rule_rhs",
        ],
    ) -> "RuleConfig":
        if preset == "standard":
            return STANDARD_RULES
        if preset == "swap_turns":
            return cls(name="swap_turns", turn_l_delta=1, turn_r_delta=-1)
        if preset == "invert_if_wall":
            return cls(name="invert_if_wall", if_wall_invert=True)
        if preset == "swap_add_sub":
            return cls(name="swap_add_sub", add_delta=-1, sub_delta=1)
        if preset == "wrap_reg":
            return cls(name="wrap_reg", reg_overflow_mode="wrap")
        if preset == "swap_and_or":
            return cls(name="swap_and_or", swap_and_or=True)
        if preset == "invert_rule_rhs":
            return cls(name="invert_rule_rhs", invert_rule_rhs=True)
        raise ValueError(f"Unknown rule mutation preset: {preset!r}")


STANDARD_RULES: Final[RuleConfig] = RuleConfig()


# ---------------------------------------------------------------------------
# Typed Immutable AST (Logic & Code unified under Episode)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LiteralRef:
    """Proposition literal P_i or NOT P_i."""

    var_idx: int  # 0..7
    negated: bool = False


@dataclass(frozen=True, slots=True)
class AssignRule:
    """Sequential state update rule: lhs IMP rhs (e.g. P0 AND NOT P1 IMP P2)."""

    left: LiteralRef
    op: Literal["ID", "AND", "OR"]
    right: LiteralRef | None
    target: LiteralRef


@dataclass(frozen=True, slots=True)
class AssertClause:
    """Terminal consistency constraint: P_i T | P_i F (used in reductio & contradiction)."""

    var_idx: int  # 0..7
    expected: bool


LogicClause = AssignRule | AssertClause


@dataclass(frozen=True, slots=True)
class LogicEpisode:
    """8-bit sequential state-transition logic problem (chain & reductio)."""

    init_state: tuple[TruthValue, ...]  # Length 8; entries in {T, F, UNK} (at most 1 UNK)
    clauses: tuple[LogicClause, ...]
    query_var: int  # 0..7
    target: TruthValue | None = None


@dataclass(frozen=True, slots=True)
class Coord:
    x: int  # 0..7
    y: int  # 0..7


@dataclass(frozen=True, slots=True)
class GridState:
    pos: Coord
    direction: Direction
    r0: int = 0
    walls: frozenset[Coord] = frozenset()


@dataclass(frozen=True, slots=True)
class AtomicOp:
    op: Literal["FWD", "TURN_L", "TURN_R", "ADD_1", "SUB_1", "PUSH", "POP", "HALT"]


@dataclass(frozen=True, slots=True)
class BlockStmt:
    stmts: tuple["CodeStmt", ...]


@dataclass(frozen=True, slots=True)
class IfStmt:
    cond: Literal["IF_WALL", "IF_NZ"]
    then_branch: "CodeStmt"
    else_branch: "CodeStmt | None" = None


@dataclass(frozen=True, slots=True)
class RepeatStmt:
    count: Literal[2, 3]
    body: "CodeStmt"


CodeStmt = AtomicOp | BlockStmt | IfStmt | RepeatStmt


@dataclass(frozen=True, slots=True)
class CodeTarget:
    pos: Coord
    direction: Direction
    r0: int


@dataclass(frozen=True, slots=True)
class CodeEpisode:
    initial_state: GridState
    program: tuple[CodeStmt, ...]
    target: CodeTarget | None = None


Episode = LogicEpisode | CodeEpisode


@dataclass(frozen=True, slots=True)
class EncodedSample:
    """Downstream training / evaluation sample envelope (M0-M4 contract)."""

    schema_version: str
    sample_id: str
    task_type: TaskType
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, int, int, int]
    target_mask: tuple[bool, bool, bool, bool]
    true_depth: int
    canonical_hash: str
    rule_variant: str = "standard"
    meta: Mapping[str, Any] = ()  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Serialization (Canonical Token Stream)
# ---------------------------------------------------------------------------

def _serialize_literal(lit: LiteralRef, out: list[str]) -> None:
    if lit.negated:
        out.append("NOT")
    out.append(PROP_TOKENS[lit.var_idx])


def _serialize_code_stmt(stmt: CodeStmt, out: list[str], *, wrap_compound: bool = False) -> None:
    if isinstance(stmt, AtomicOp):
        out.append(stmt.op)
    elif isinstance(stmt, BlockStmt):
        out.append("(")
        for s in stmt.stmts:
            _serialize_code_stmt(s, out)
        out.append(")")
    elif isinstance(stmt, IfStmt):
        if wrap_compound:
            out.append("(")
        out.append(stmt.cond)
        _serialize_code_stmt(stmt.then_branch, out, wrap_compound=isinstance(stmt.then_branch, IfStmt))
        if stmt.else_branch is not None:
            out.append("ELSE")
            _serialize_code_stmt(stmt.else_branch, out, wrap_compound=isinstance(stmt.else_branch, IfStmt))
        if wrap_compound:
            out.append(")")
    elif isinstance(stmt, RepeatStmt):
        out.append("REPEAT_2" if stmt.count == 2 else "REPEAT_3")
        _serialize_code_stmt(stmt.body, out, wrap_compound=isinstance(stmt.body, (IfStmt, RepeatStmt)))
    else:
        raise TypeError(f"Unsupported CodeStmt: {type(stmt)!r}")


def serialize_prompt(episode: Episode) -> list[str]:
    """Serialize an Episode into its canonical prompt token list: [BOS] ... [ANS]."""
    out: list[str] = ["[BOS]"]
    if isinstance(episode, LogicEpisode):
        out.append("[TASK_LOGIC]")
        out.append("[STATE]")
        for val in episode.init_state:
            out.append(val.value)
        out.append("[RULE]")
        for idx, clause in enumerate(episode.clauses):
            if idx > 0:
                out.append("[SEP]")
            if isinstance(clause, AssertClause):
                out.append(PROP_TOKENS[clause.var_idx])
                out.append("T" if clause.expected else "F")
            else:
                _serialize_literal(clause.left, out)
                if clause.op != "ID" and clause.right is not None:
                    out.append(clause.op)
                    _serialize_literal(clause.right, out)
                out.append("IMP")
                _serialize_literal(clause.target, out)
        out.append("[QUERY]")
        out.append(PROP_TOKENS[episode.query_var])
        out.append("[ANS]")
        return out

    if isinstance(episode, CodeEpisode):
        st = episode.initial_state
        out.extend(
            [
                "[TASK_CODE]",
                "[STATE]",
                "POS",
                str(st.pos.x),
                str(st.pos.y),
                DIR_TOKENS[int(st.direction)],
                "R0",
                str(st.r0),
            ]
        )
        if st.walls:
            out.append("[SEP]")
            for w in sorted(st.walls, key=lambda c: (c.y, c.x)):
                out.extend(["WALL", str(w.x), str(w.y)])
        out.append("[QUERY]")
        for stmt in episode.program:
            _serialize_code_stmt(stmt, out)
        out.append("[ANS]")
        return out

    raise TypeError(f"Unsupported Episode type: {type(episode)!r}")


def serialize_target(target: TruthValue | CodeTarget) -> list[str]:
    """Serialize a canonical answer target (unpadded)."""
    if isinstance(target, TruthValue):
        return [target.value]
    if isinstance(target, CodeTarget):
        return [
            str(target.pos.x),
            str(target.pos.y),
            DIR_TOKENS[int(target.direction)],
            str(target.r0),
        ]
    raise TypeError(f"Unsupported target type: {type(target)!r}")


def serialize_episode(episode: Episode) -> list[str]:
    """Serialize full episode including answer and [EOS] if target is present."""
    tokens = serialize_prompt(episode)
    if episode.target is not None:
        tokens.extend(serialize_target(episode.target))
        tokens.append("[EOS]")
    return tokens


# ---------------------------------------------------------------------------
# Recursive-Descent Parser (Strict LL(2))
# ---------------------------------------------------------------------------

def _normalize_input_tokens(
    tokens_or_text: Sequence[str] | str,
    *,
    accept_aliases: bool = False,
    strip_pad: bool = True,
) -> list[str]:
    if isinstance(tokens_or_text, str):
        raw = tokens_or_text.strip().split()
    else:
        raw = list(tokens_or_text)
    if not accept_aliases:
        return [t for t in raw if t != "[PAD]"] if strip_pad else raw

    out: list[str] = []
    for tok in raw:
        if strip_pad and tok == "[PAD]":
            continue
        if tok == ";":
            out.append("[SEP]")
        elif tok.startswith("WALL_") and tok.count("_") == 2:
            _, xs, ys = tok.split("_")
            out.extend(["WALL", xs, ys])
        else:
            out.append(tok)
    return out


class _Parser:
    __slots__ = ("tokens", "pos", "n")

    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.n = len(tokens)

    def peek(self, offset: int = 0) -> str | None:
        idx = self.pos + offset
        if 0 <= idx < self.n:
            return self.tokens[idx]
        return None

    def consume(self, expected: str | None = None) -> str:
        if self.pos >= self.n:
            raise GearLangSyntaxError(
                f"Unexpected end of token stream (expected {expected!r})"
            )
        tok = self.tokens[self.pos]
        if expected is not None and tok != expected:
            raise GearLangSyntaxError(
                f"Expected token {expected!r} at pos {self.pos}, got {tok!r}"
            )
        self.pos += 1
        return tok

    def parse_prop_var(self) -> int:
        tok = self.consume()
        if len(tok) == 2 and tok[0] == "P" and "0" <= tok[1] <= "7":
            return ord(tok[1]) - ord("0")
        raise GearLangSyntaxError(f"Expected proposition P0..P7, got {tok!r}")

    def parse_coord(self) -> int:
        tok = self.consume()
        if len(tok) == 1 and "0" <= tok <= "7":
            return ord(tok) - ord("0")
        raise GearLangSyntaxError(f"Expected grid coordinate 0..7, got {tok!r}")

    def parse_int16(self) -> int:
        tok = self.consume()
        tid = TOKEN_TO_ID.get(tok)
        if tid is not None and INT_START_ID <= tid < INT_START_ID + 16:
            return tid - INT_START_ID
        raise GearLangSyntaxError(f"Expected integer 0..15, got {tok!r}")

    def parse_literal(self) -> LiteralRef:
        neg = False
        if self.peek() == "NOT":
            self.consume("NOT")
            neg = True
        return LiteralRef(var_idx=self.parse_prop_var(), negated=neg)

    def parse_logic_episode(self, *, require_answer: bool) -> LogicEpisode:
        self.consume("[STATE]")
        init_vals: list[TruthValue] = []
        unk_count = 0
        for _ in range(NUM_PROPOSITIONS):
            tok = self.consume()
            tv = TruthValue.from_token(tok)
            if tv == TruthValue.CONTRA:
                raise GearLangSyntaxError("CONTRA is not allowed in [STATE]")
            if tv == TruthValue.UNK:
                unk_count += 1
            init_vals.append(tv)
        if unk_count > 1:
            raise GearLangSyntaxError(f"At most 1 UNK allowed in [STATE], got {unk_count}")

        self.consume("[RULE]")
        clauses: list[LogicClause] = []
        while self.peek() not in (None, "[QUERY]"):
            if clauses:
                self.consume("[SEP]")
            tok0 = self.peek(0)
            tok1 = self.peek(1)
            if tok0 in PROP_TOKENS and tok1 in ("T", "F"):
                v_idx = self.parse_prop_var()
                val_tok = self.consume()
                clauses.append(AssertClause(var_idx=v_idx, expected=(val_tok == "T")))
            else:
                left = self.parse_literal()
                op: Literal["ID", "AND", "OR"] = "ID"
                right: LiteralRef | None = None
                if self.peek() in ("AND", "OR"):
                    op = self.consume()  # type: ignore[assignment]
                    right = self.parse_literal()
                self.consume("IMP")
                target_lit = self.parse_literal()
                clauses.append(AssignRule(left=left, op=op, right=right, target=target_lit))
        if not clauses:
            raise GearLangSyntaxError("Logic episode must contain at least one rule clause")

        self.consume("[QUERY]")
        query_var = self.parse_prop_var()
        self.consume("[ANS]")

        target: TruthValue | None = None
        if self.peek() is not None and self.peek() != "[EOS]":
            target = TruthValue.from_token(self.consume())
        elif require_answer:
            raise GearLangSyntaxError("Missing required answer token after [ANS]")

        if self.peek() == "[EOS]":
            self.consume("[EOS]")
        if self.pos != self.n:
            raise GearLangSyntaxError(f"Trailing tokens starting at {self.peek()!r}")

        return LogicEpisode(
            init_state=tuple(init_vals),
            clauses=tuple(clauses),
            query_var=query_var,
            target=target,
        )

    def parse_code_stmt(self, depth: int = 0) -> CodeStmt:
        if depth > MAX_CONTROL_DEPTH + 1:
            raise GearLangSyntaxError("Control nesting depth exceeded")
        tok = self.peek()
        if tok is None:
            raise GearLangSyntaxError("Unexpected end of program while parsing statement")
        if tok in ATOMIC_OPS:
            self.consume()
            return AtomicOp(op=tok)  # type: ignore[arg-type]
        if tok == "(":
            self.consume("(")
            stmts: list[CodeStmt] = []
            while self.peek() not in (None, ")"):
                stmts.append(self.parse_code_stmt(depth + 1))
            if not stmts:
                raise GearLangSyntaxError("Empty block '()' is not allowed")
            self.consume(")")
            return BlockStmt(stmts=tuple(stmts))
        if tok in ("IF_WALL", "IF_NZ"):
            cond = self.consume()
            then_b = self.parse_code_stmt(depth + 1)
            else_b: CodeStmt | None = None
            if self.peek() == "ELSE":
                self.consume("ELSE")
                else_b = self.parse_code_stmt(depth + 1)
            return IfStmt(cond=cond, then_branch=then_b, else_branch=else_b)  # type: ignore[arg-type]
        if tok in ("REPEAT_2", "REPEAT_3"):
            rep_tok = self.consume()
            body = self.parse_code_stmt(depth + 1)
            return RepeatStmt(count=2 if rep_tok == "REPEAT_2" else 3, body=body)
        raise GearLangSyntaxError(f"Unexpected token in code statement: {tok!r}")

    def parse_code_episode(self, *, require_answer: bool) -> CodeEpisode:
        self.consume("[STATE]")
        self.consume("POS")
        px = self.parse_coord()
        py = self.parse_coord()
        direction = Direction.from_token(self.consume())
        self.consume("R0")
        r0 = self.parse_int16()

        walls: set[Coord] = set()
        if self.peek() == "[SEP]":
            self.consume("[SEP]")
            if self.peek() != "WALL":
                raise GearLangSyntaxError("Expected WALL after [SEP] in [STATE]")
            while self.peek() == "WALL":
                self.consume("WALL")
                wx = self.parse_coord()
                wy = self.parse_coord()
                walls.add(Coord(wx, wy))

        self.consume("[QUERY]")
        program: list[CodeStmt] = []
        while self.peek() not in (None, "[ANS]"):
            program.append(self.parse_code_stmt(0))
        if not program:
            raise GearLangSyntaxError("Code episode must contain at least one statement")
        self.consume("[ANS]")

        target: CodeTarget | None = None
        if self.peek() is not None and self.peek() != "[EOS]":
            tx = self.parse_coord()
            ty = self.parse_coord()
            tdir = Direction.from_token(self.consume())
            tr0 = self.parse_int16()
            target = CodeTarget(pos=Coord(tx, ty), direction=tdir, r0=tr0)
        elif require_answer:
            raise GearLangSyntaxError("Missing required answer tokens after [ANS]")

        if self.peek() == "[EOS]":
            self.consume("[EOS]")
        if self.pos != self.n:
            raise GearLangSyntaxError(f"Trailing tokens starting at {self.peek()!r}")

        return CodeEpisode(
            initial_state=GridState(
                pos=Coord(px, py),
                direction=direction,
                r0=r0,
                walls=frozenset(walls),
            ),
            program=tuple(program),
            target=target,
        )


def parse_tokens(
    tokens_or_text: Sequence[str] | str,
    *,
    require_answer: bool = False,
    accept_aliases: bool = False,
) -> Episode:
    """Parse a canonical GearLang token sequence (or whitespace text) into a typed Episode."""
    tokens = _normalize_input_tokens(tokens_or_text, accept_aliases=accept_aliases)
    if not tokens:
        raise GearLangSyntaxError("Empty token sequence")
    for tok in tokens:
        if tok not in TOKEN_TO_ID:
            raise GearLangTokenError(f"Unknown GearLang token: {tok!r}")

    parser = _Parser(tokens)
    if parser.peek() == "[BOS]":
        parser.consume("[BOS]")

    task_tok = parser.consume()
    if task_tok == "[TASK_LOGIC]":
        return parser.parse_logic_episode(require_answer=require_answer)
    if task_tok == "[TASK_CODE]":
        return parser.parse_code_episode(require_answer=require_answer)
    raise GearLangSyntaxError(
        f"Expected [TASK_LOGIC] or [TASK_CODE], got {task_tok!r}"
    )


# ---------------------------------------------------------------------------
# Validation & Canonical Hash
# ---------------------------------------------------------------------------

def _control_depth(stmt: CodeStmt) -> int:
    if isinstance(stmt, AtomicOp):
        return 0
    if isinstance(stmt, BlockStmt):
        return max((_control_depth(s) for s in stmt.stmts), default=0)
    if isinstance(stmt, IfStmt):
        d = _control_depth(stmt.then_branch)
        if stmt.else_branch is not None:
            d = max(d, _control_depth(stmt.else_branch))
        return 1 + d
    if isinstance(stmt, RepeatStmt):
        return 1 + _control_depth(stmt.body)
    return 0


def validate_episode(episode: Episode, *, max_seq_len: int = MAX_SEQ_LEN) -> list[str]:
    """Validate structural and semantic invariants; returns list of error messages (empty = valid)."""
    errors: list[str] = []
    if isinstance(episode, LogicEpisode):
        if len(episode.init_state) != NUM_PROPOSITIONS:
            errors.append(f"init_state must have length {NUM_PROPOSITIONS}")
        if sum(1 for v in episode.init_state if v == TruthValue.UNK) > 1:
            errors.append("init_state allows at most 1 UNK")
        if any(v == TruthValue.CONTRA for v in episode.init_state):
            errors.append("CONTRA not allowed in init_state")
        if not (0 <= episode.query_var < NUM_PROPOSITIONS):
            errors.append(f"query_var out of range: {episode.query_var}")
        if not episode.clauses:
            errors.append("clauses must not be empty")
    elif isinstance(episode, CodeEpisode):
        st = episode.initial_state
        if not (0 <= st.pos.x < GRID_SIZE and 0 <= st.pos.y < GRID_SIZE):
            errors.append(f"initial pos out of grid: {st.pos}")
        if not (0 <= st.r0 <= MAX_REG_VAL):
            errors.append(f"initial r0 out of range: {st.r0}")
        for w in st.walls:
            if not (0 <= w.x < GRID_SIZE and 0 <= w.y < GRID_SIZE):
                errors.append(f"wall out of grid: {w}")
        if st.pos in st.walls:
            errors.append(f"initial pos collides with wall: {st.pos}")
        if not episode.program:
            errors.append("program must not be empty")
        max_d = max((_control_depth(s) for s in episode.program), default=0)
        if max_d > MAX_CONTROL_DEPTH:
            errors.append(f"control depth {max_d} exceeds {MAX_CONTROL_DEPTH}")
        if episode.target is not None:
            if not (0 <= episode.target.pos.x < GRID_SIZE and 0 <= episode.target.pos.y < GRID_SIZE):
                errors.append(f"target pos out of grid: {episode.target.pos}")
            if not (0 <= episode.target.r0 <= MAX_REG_VAL):
                errors.append(f"target r0 out of range: {episode.target.r0}")
    else:
        errors.append(f"Unknown episode type: {type(episode)!r}")
        return errors

    prompt_tokens = serialize_prompt(episode)
    if len(prompt_tokens) > max_seq_len:
        errors.append(f"prompt length {len(prompt_tokens)} exceeds max_seq_len {max_seq_len}")
    return errors


def episode_canonical_hash(episode: Episode) -> str:
    """Compute a deterministic BLAKE2b hash of the canonical prompt (for split leak prevention)."""
    text = " ".join(serialize_prompt(episode))
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def schema_manifest() -> dict[str, Any]:
    """Return schema metadata used by drift_checks and visual artifact headers."""
    return {
        "schema_version": SCHEMA_VERSION,
        "vocab_size": VOCAB_SIZE,
        "vocab_sha256": VOCAB_SHA256,
        "grid_size": GRID_SIZE,
        "max_reg_val": MAX_REG_VAL,
        "num_propositions": NUM_PROPOSITIONS,
        "l_out": L_OUT,
        "max_seq_len": MAX_SEQ_LEN,
        "max_stack_depth": MAX_STACK_DEPTH,
        "max_control_depth": MAX_CONTROL_DEPTH,
        "max_exec_steps": MAX_EXEC_STEPS,
    }


# ---------------------------------------------------------------------------
# Tokenizer (M0-M4 Fixed-Slot I/O Contract)
# ---------------------------------------------------------------------------

class GearLangTokenizer:
    """Bidirectional deterministic tokenizer for the 64-token GearLang vocabulary."""

    schema_version: str = SCHEMA_VERSION
    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    def encode(
        self,
        tokens_or_text: Sequence[str] | str,
        *,
        max_len: int | None = None,
        pad: bool = False,
        accept_aliases: bool = False,
    ) -> list[int]:
        tokens = _normalize_input_tokens(
            tokens_or_text, accept_aliases=accept_aliases, strip_pad=False
        )
        ids: list[int] = []
        for tok in tokens:
            tid = TOKEN_TO_ID.get(tok)
            if tid is None:
                raise GearLangTokenError(f"Unknown token: {tok!r}")
            ids.append(tid)
        if max_len is not None:
            if len(ids) > max_len:
                raise GearLangValidationError(
                    f"Encoded length {len(ids)} exceeds max_len {max_len}"
                )
            if pad and len(ids) < max_len:
                ids.extend([PAD_ID] * (max_len - len(ids)))
        return ids

    def decode(self, ids: Sequence[int], *, strip_pad: bool = True) -> list[str]:
        out: list[str] = []
        for tid in ids:
            if not (0 <= tid < VOCAB_SIZE):
                raise GearLangTokenError(f"Token ID out of range [0..{VOCAB_SIZE - 1}]: {tid}")
            if strip_pad and tid == PAD_ID:
                continue
            out.append(ID_TO_TOKEN[tid])
        return out

    def encode_prompt(
        self,
        episode: Episode,
        *,
        max_len: int | None = None,
        pad: bool = False,
    ) -> list[int]:
        return self.encode(serialize_prompt(episode), max_len=max_len, pad=pad)

    def encode_target(
        self, target: TruthValue | CodeTarget
    ) -> tuple[tuple[int, int, int, int], tuple[bool, bool, bool, bool]]:
        """Encode answer into fixed L_OUT=4 tensor slot format + validity mask."""
        if isinstance(target, TruthValue):
            return (
                (TOKEN_TO_ID[target.value], PAD_ID, PAD_ID, PAD_ID),
                (True, False, False, False),
            )
        if isinstance(target, CodeTarget):
            return (
                (
                    INT_START_ID + target.pos.x,
                    INT_START_ID + target.pos.y,
                    DIR_START_ID + int(target.direction),
                    INT_START_ID + target.r0,
                ),
                (True, True, True, True),
            )
        raise TypeError(f"Unsupported target type: {type(target)!r}")

    def decode_target(
        self, ids: Sequence[int], task_type: TaskType
    ) -> TruthValue | CodeTarget:
        """Decode fixed-slot or unpadded target IDs into a typed answer."""
        if not ids:
            raise GearLangDecodeError("Empty target ID sequence")
        if task_type == TaskType.LOGIC:
            first = ids[0]
            if first not in LOGIC_ANS_IDS:
                raise GearLangDecodeError(f"Invalid logic target token ID: {first}")
            for extra in ids[1:]:
                if extra not in (PAD_ID, EOS_ID):
                    raise GearLangDecodeError(
                        f"Unexpected trailing token ID in logic target: {extra}"
                    )
            return TruthValue(ID_TO_TOKEN[first])

        if task_type == TaskType.CODE:
            stripped = [tid for tid in ids if tid not in (PAD_ID, EOS_ID)]
            if len(stripped) != L_OUT:
                raise GearLangDecodeError(
                    f"Code target requires {L_OUT} tokens [x, y, dir, r0], got {len(stripped)}"
                )
            x_id, y_id, d_id, r_id = stripped
            if x_id not in COORD_IDS or y_id not in COORD_IDS:
                raise GearLangDecodeError(f"Invalid coord token IDs: {(x_id, y_id)}")
            if d_id not in DIR_IDS:
                raise GearLangDecodeError(f"Invalid direction token ID: {d_id}")
            if r_id not in REG_IDS:
                raise GearLangDecodeError(f"Invalid register token ID: {r_id}")
            return CodeTarget(
                pos=Coord(x_id - INT_START_ID, y_id - INT_START_ID),
                direction=Direction(d_id - DIR_START_ID),
                r0=r_id - INT_START_ID,
            )

        raise GearLangDecodeError(f"Unknown task_type: {task_type!r}")

    @staticmethod
    def slot_valid_ids(task_type: TaskType) -> tuple[frozenset[int], ...]:
        if task_type == TaskType.LOGIC:
            pad_only = frozenset((PAD_ID,))
            return (LOGIC_ANS_IDS, pad_only, pad_only, pad_only)
        return (COORD_IDS, COORD_IDS, DIR_IDS, REG_IDS)


TOKENIZER: Final[GearLangTokenizer] = GearLangTokenizer()
