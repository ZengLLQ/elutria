"""IEC 61131-3 Structured Text Compiler, Ladder Logic Evaluator & Deterministic OB1 PLC.

Provides a complete pure-Python industrial Programmable Logic Controller (PLC) stack
engineered for hygienic biopharmaceutical skids:
  - Lexer and recursive-descent AST compiler for **IEC 61131-3 Structured Text (ST)**
    supporting ``VAR``/``VAR_INPUT``/``VAR_OUTPUT`` declarations, arithmetic/logical
    expressions, ``IF/ELSIF/ELSE``, ``CASE``, ``FOR``, ``WHILE``, and standard function
    block invocations.
  - Standard IEC 61131-3 function blocks: ``TON`` (on-delay timer), ``TOF`` (off-delay
    timer), ``TP`` (pulse timer), ``CTU``/``CTD`` counters, ``SR``/``RS`` bistable safety
    latches, ``R_TRIG``/``F_TRIG`` edge detectors, and anti-windup discrete ``PID``.
  - **Ladder Logic (LD)** rung network evaluator (NO/NC contacts, parallel OR branches,
    standard/SET/RESET coils) with pure 7-bit ASCII rung diagram rendering.
  - Deterministic fixed-period ``OB1`` cyclic execution runtime with watchdog budget
    supervision and scan-cycle telemetry logging.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Lexer & Tokens
# ---------------------------------------------------------------------------


class TokenKind(str, Enum):
    """Lexical token kinds for IEC 61131-3 Structured Text."""

    KEYWORD = "KEYWORD"
    IDENT = "IDENT"
    NUMBER = "NUMBER"
    BOOL = "BOOL"
    ASSIGN = "ASSIGN"  # :=
    OP = "OP"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    SEMI = "SEMI"
    COLON = "COLON"
    COMMA = "COMMA"
    DOT = "DOT"
    EOF = "EOF"


ST_KEYWORDS = {
    "PROGRAM",
    "END_PROGRAM",
    "VAR",
    "VAR_INPUT",
    "VAR_OUTPUT",
    "END_VAR",
    "IF",
    "THEN",
    "ELSIF",
    "ELSE",
    "END_IF",
    "CASE",
    "OF",
    "END_CASE",
    "FOR",
    "TO",
    "BY",
    "DO",
    "END_FOR",
    "WHILE",
    "END_WHILE",
    "AND",
    "OR",
    "XOR",
    "NOT",
    "MOD",
    "BOOL",
    "INT",
    "REAL",
    "TON",
    "TOF",
    "TP",
    "CTU",
    "CTD",
    "SR",
    "RS",
    "R_TRIG",
    "F_TRIG",
    "PID",
}


@dataclass(frozen=True)
class Token:
    """Single lexical token with source line number."""

    kind: TokenKind
    value: str
    line: int


class STSyntaxError(SyntaxError):
    """Raised when IEC 61131-3 Structured Text source fails lexing or parsing."""


_TOKEN_SPEC = [
    ("COMMENT_BLK", r"\(\*[\s\S]*?\*\)"),
    ("COMMENT_LINE", r"//[^\n]*"),
    ("NEWLINE", r"\n"),
    ("WS", r"[ \t\r]+"),
    ("ASSIGN", r":="),
    ("OP2", r"<=|>=|<>|\*\*"),
    ("NUMBER", r"\d+\.\d+|\d+"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP1", r"[+\-*/=<>]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("SEMI", r";"),
    ("COLON", r":"),
    ("COMMA", r","),
    ("DOT", r"\."),
]
_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))


def tokenize_st(source: str) -> List[Token]:
    """Tokenize IEC 61131-3 Structured Text source into a flat token stream."""
    tokens: List[Token] = []
    line = 1
    pos = 0
    length = len(source)

    while pos < length:
        match = _MASTER_RE.match(source, pos)
        if not match:
            snippet = source[pos : pos + 16].replace("\n", "\\n")
            raise STSyntaxError(f"Line {line}: unexpected character sequence near '{snippet}'")
        kind_raw = match.lastgroup
        lexeme = match.group()
        pos = match.end()

        if kind_raw == "NEWLINE":
            line += 1
            continue
        if kind_raw in ("WS", "COMMENT_LINE"):
            continue
        if kind_raw == "COMMENT_BLK":
            line += lexeme.count("\n")
            continue
        if kind_raw == "ASSIGN":
            tokens.append(Token(TokenKind.ASSIGN, lexeme, line))
        elif kind_raw in ("OP2", "OP1"):
            tokens.append(Token(TokenKind.OP, lexeme, line))
        elif kind_raw == "NUMBER":
            tokens.append(Token(TokenKind.NUMBER, lexeme, line))
        elif kind_raw == "IDENT":
            upper = lexeme.upper()
            if upper in ("TRUE", "FALSE"):
                tokens.append(Token(TokenKind.BOOL, upper, line))
            elif upper in ST_KEYWORDS:
                tokens.append(Token(TokenKind.KEYWORD, upper, line))
            else:
                tokens.append(Token(TokenKind.IDENT, lexeme, line))
        elif kind_raw == "LPAREN":
            tokens.append(Token(TokenKind.LPAREN, lexeme, line))
        elif kind_raw == "RPAREN":
            tokens.append(Token(TokenKind.RPAREN, lexeme, line))
        elif kind_raw == "SEMI":
            tokens.append(Token(TokenKind.SEMI, lexeme, line))
        elif kind_raw == "COLON":
            tokens.append(Token(TokenKind.COLON, lexeme, line))
        elif kind_raw == "COMMA":
            tokens.append(Token(TokenKind.COMMA, lexeme, line))
        elif kind_raw == "DOT":
            tokens.append(Token(TokenKind.DOT, lexeme, line))

    tokens.append(Token(TokenKind.EOF, "", line))
    return tokens


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VarDecl:
    """Variable or Function Block declaration in a VAR / VAR_INPUT / VAR_OUTPUT section."""

    name: str
    var_type: str
    section: str  # VAR, VAR_INPUT, VAR_OUTPUT
    initial_value: Optional[Any] = None


@dataclass(frozen=True)
class Expr:
    """Base marker class for AST expression nodes."""


@dataclass(frozen=True)
class LiteralExpr(Expr):
    value: Union[bool, int, float]


@dataclass(frozen=True)
class VarExpr(Expr):
    name: str


@dataclass(frozen=True)
class FieldExpr(Expr):
    target: str
    field_name: str


@dataclass(frozen=True)
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Stmt:
    """Base marker class for AST statement nodes."""


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: str
    expr: Expr


@dataclass(frozen=True)
class IfStmt(Stmt):
    branches: List[Tuple[Expr, List[Stmt]]]
    else_body: List[Stmt]


@dataclass(frozen=True)
class CaseStmt(Stmt):
    selector: Expr
    cases: List[Tuple[List[int], List[Stmt]]]
    else_body: List[Stmt]


@dataclass(frozen=True)
class ForStmt(Stmt):
    var_name: str
    start_expr: Expr
    end_expr: Expr
    step_expr: Optional[Expr]
    body: List[Stmt]


@dataclass(frozen=True)
class WhileStmt(Stmt):
    cond: Expr
    body: List[Stmt]


@dataclass(frozen=True)
class FBCallStmt(Stmt):
    instance_name: str
    args: List[Tuple[str, Expr]]


@dataclass(frozen=True)
class ProgramAST:
    """Compiled IEC 61131-3 Structured Text program unit."""

    name: str
    declarations: List[VarDecl]
    statements: List[Stmt]


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class STParser:
    """Recursive-descent parser compiling IEC 61131-3 tokens into a ``ProgramAST``."""

    def __init__(self, tokens: Sequence[Token]) -> None:
        self._tokens = list(tokens)
        self._pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = min(self._pos + offset, len(self._tokens) - 1)
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, kind: TokenKind, value: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind.value}({value})" if value else kind.value
            raise STSyntaxError(
                f"Line {tok.line}: expected {expected}, found {tok.kind.value}('{tok.value}')"
            )
        return self._advance()

    def _match_kw(self, kw: str) -> bool:
        tok = self._peek()
        if tok.kind == TokenKind.KEYWORD and tok.value == kw:
            self._advance()
            return True
        return False

    def parse_program(self) -> ProgramAST:
        """Parse a full ``PROGRAM <name> ... END_PROGRAM`` block."""
        self._expect(TokenKind.KEYWORD, "PROGRAM")
        name_tok = self._expect(TokenKind.IDENT)
        decls: List[VarDecl] = []

        while self._peek().kind == TokenKind.KEYWORD and self._peek().value in (
            "VAR",
            "VAR_INPUT",
            "VAR_OUTPUT",
        ):
            section = self._advance().value
            while not self._match_kw("END_VAR"):
                var_name = self._expect(TokenKind.IDENT).value
                self._expect(TokenKind.COLON)
                type_tok = self._advance()
                if type_tok.kind not in (TokenKind.KEYWORD, TokenKind.IDENT):
                    raise STSyntaxError(f"Line {type_tok.line}: invalid type '{type_tok.value}'")
                init_val: Optional[Any] = None
                if self._peek().kind == TokenKind.ASSIGN:
                    self._advance()
                    init_expr = self._parse_expr()
                    if isinstance(init_expr, LiteralExpr):
                        init_val = init_expr.value
                    elif isinstance(init_expr, UnaryExpr) and isinstance(
                        init_expr.operand, LiteralExpr
                    ):
                        raw = init_expr.operand.value
                        if init_expr.op == "-" and isinstance(raw, (int, float)):
                            init_val = -raw
                        elif init_expr.op == "NOT":
                            init_val = not bool(raw)
                        else:
                            init_val = raw
                self._expect(TokenKind.SEMI)
                decls.append(
                    VarDecl(
                        name=var_name,
                        var_type=type_tok.value.upper(),
                        section=section,
                        initial_value=init_val,
                    )
                )

        stmts = self._parse_stmt_list({"END_PROGRAM"})
        self._expect(TokenKind.KEYWORD, "END_PROGRAM")
        return ProgramAST(name=name_tok.value, declarations=decls, statements=stmts)

    def _parse_stmt_list(self, terminators: set[str]) -> List[Stmt]:
        stmts: List[Stmt] = []
        while self._peek().kind != TokenKind.EOF:
            tok = self._peek()
            if tok.kind == TokenKind.KEYWORD and tok.value in terminators:
                break
            stmts.append(self._parse_stmt())
        return stmts

    def _parse_stmt(self) -> Stmt:
        tok = self._peek()
        if tok.kind == TokenKind.KEYWORD:
            if tok.value == "IF":
                return self._parse_if()
            if tok.value == "CASE":
                return self._parse_case()
            if tok.value == "FOR":
                return self._parse_for()
            if tok.value == "WHILE":
                return self._parse_while()
        if tok.kind == TokenKind.IDENT:
            ident = self._advance().value
            if self._peek().kind == TokenKind.ASSIGN:
                self._advance()
                expr = self._parse_expr()
                self._expect(TokenKind.SEMI)
                return AssignStmt(target=ident, expr=expr)
            if self._peek().kind == TokenKind.LPAREN:
                return self._parse_fb_call(ident)
        raise STSyntaxError(f"Line {tok.line}: unexpected statement token '{tok.value}'")

    def _parse_fb_call(self, instance_name: str) -> FBCallStmt:
        self._expect(TokenKind.LPAREN)
        args: List[Tuple[str, Expr]] = []
        if self._peek().kind != TokenKind.RPAREN:
            while True:
                param_name = self._expect(TokenKind.IDENT).value
                self._expect(TokenKind.ASSIGN)
                param_expr = self._parse_expr()
                args.append((param_name, param_expr))
                if self._peek().kind == TokenKind.COMMA:
                    self._advance()
                else:
                    break
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.SEMI)
        return FBCallStmt(instance_name=instance_name, args=args)

    def _parse_if(self) -> IfStmt:
        self._expect(TokenKind.KEYWORD, "IF")
        cond = self._parse_expr()
        self._expect(TokenKind.KEYWORD, "THEN")
        body = self._parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
        branches: List[Tuple[Expr, List[Stmt]]] = [(cond, body)]
        while self._match_kw("ELSIF"):
            e_cond = self._parse_expr()
            self._expect(TokenKind.KEYWORD, "THEN")
            e_body = self._parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
            branches.append((e_cond, e_body))
        else_body: List[Stmt] = []
        if self._match_kw("ELSE"):
            else_body = self._parse_stmt_list({"END_IF"})
        self._expect(TokenKind.KEYWORD, "END_IF")
        self._expect(TokenKind.SEMI)
        return IfStmt(branches=branches, else_body=else_body)

    def _parse_case(self) -> CaseStmt:
        self._expect(TokenKind.KEYWORD, "CASE")
        selector = self._parse_expr()
        self._expect(TokenKind.KEYWORD, "OF")
        cases: List[Tuple[List[int], List[Stmt]]] = []
        else_body: List[Stmt] = []
        while self._peek().kind != TokenKind.EOF:
            if self._match_kw("ELSE"):
                else_body = self._parse_stmt_list({"END_CASE"})
                break
            if self._peek().kind == TokenKind.KEYWORD and self._peek().value == "END_CASE":
                break
            labels: List[int] = []
            while True:
                num_tok = self._expect(TokenKind.NUMBER)
                labels.append(int(float(num_tok.value)))
                if self._peek().kind == TokenKind.COMMA:
                    self._advance()
                else:
                    break
            self._expect(TokenKind.COLON)
            case_stmts: List[Stmt] = []
            while self._peek().kind not in (TokenKind.EOF, TokenKind.NUMBER) and not (
                self._peek().kind == TokenKind.KEYWORD
                and self._peek().value in ("ELSE", "END_CASE")
            ):
                case_stmts.append(self._parse_stmt())
            cases.append((labels, case_stmts))
        self._expect(TokenKind.KEYWORD, "END_CASE")
        self._expect(TokenKind.SEMI)
        return CaseStmt(selector=selector, cases=cases, else_body=else_body)

    def _parse_for(self) -> ForStmt:
        self._expect(TokenKind.KEYWORD, "FOR")
        var_name = self._expect(TokenKind.IDENT).value
        self._expect(TokenKind.ASSIGN)
        start_expr = self._parse_expr()
        self._expect(TokenKind.KEYWORD, "TO")
        end_expr = self._parse_expr()
        step_expr: Optional[Expr] = None
        if self._match_kw("BY"):
            step_expr = self._parse_expr()
        self._expect(TokenKind.KEYWORD, "DO")
        body = self._parse_stmt_list({"END_FOR"})
        self._expect(TokenKind.KEYWORD, "END_FOR")
        self._expect(TokenKind.SEMI)
        return ForStmt(
            var_name=var_name,
            start_expr=start_expr,
            end_expr=end_expr,
            step_expr=step_expr,
            body=body,
        )

    def _parse_while(self) -> WhileStmt:
        self._expect(TokenKind.KEYWORD, "WHILE")
        cond = self._parse_expr()
        self._expect(TokenKind.KEYWORD, "DO")
        body = self._parse_stmt_list({"END_WHILE"})
        self._expect(TokenKind.KEYWORD, "END_WHILE")
        self._expect(TokenKind.SEMI)
        return WhileStmt(cond=cond, body=body)

    # Expression precedence: OR -> XOR -> AND -> CMP -> ADD -> MUL -> UNARY -> PRIMARY
    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        node = self._parse_xor()
        while self._match_kw("OR"):
            node = BinaryExpr("OR", node, self._parse_xor())
        return node

    def _parse_xor(self) -> Expr:
        node = self._parse_and()
        while self._match_kw("XOR"):
            node = BinaryExpr("XOR", node, self._parse_and())
        return node

    def _parse_and(self) -> Expr:
        node = self._parse_cmp()
        while self._match_kw("AND"):
            node = BinaryExpr("AND", node, self._parse_cmp())
        return node

    def _parse_cmp(self) -> Expr:
        node = self._parse_add()
        while self._peek().kind == TokenKind.OP and self._peek().value in (
            "=",
            "<>",
            "<",
            "<=",
            ">",
            ">=",
        ):
            op = self._advance().value
            node = BinaryExpr(op, node, self._parse_add())
        return node

    def _parse_add(self) -> Expr:
        node = self._parse_mul()
        while self._peek().kind == TokenKind.OP and self._peek().value in ("+", "-"):
            op = self._advance().value
            node = BinaryExpr(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> Expr:
        node = self._parse_unary()
        while (self._peek().kind == TokenKind.OP and self._peek().value in ("*", "/")) or (
            self._peek().kind == TokenKind.KEYWORD and self._peek().value == "MOD"
        ):
            op = self._advance().value
            node = BinaryExpr(op, node, self._parse_unary())
        return node

    def _parse_unary(self) -> Expr:
        if self._match_kw("NOT"):
            return UnaryExpr("NOT", self._parse_unary())
        if self._peek().kind == TokenKind.OP and self._peek().value in ("+", "-"):
            op = self._advance().value
            return UnaryExpr(op, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == TokenKind.NUMBER:
            self._advance()
            val: Union[int, float] = float(tok.value) if "." in tok.value else int(tok.value)
            return LiteralExpr(val)
        if tok.kind == TokenKind.BOOL:
            self._advance()
            return LiteralExpr(tok.value == "TRUE")
        if tok.kind == TokenKind.IDENT:
            name = self._advance().value
            if self._peek().kind == TokenKind.DOT:
                self._advance()
                field_name = self._expect(TokenKind.IDENT).value
                return FieldExpr(target=name, field_name=field_name)
            return VarExpr(name)
        if tok.kind == TokenKind.LPAREN:
            self._advance()
            inner = self._parse_expr()
            self._expect(TokenKind.RPAREN)
            return inner
        raise STSyntaxError(f"Line {tok.line}: unexpected expression token '{tok.value}'")


def compile_st_program(source: str) -> ProgramAST:
    """Compile IEC 61131-3 Structured Text source code into a validated ``ProgramAST``."""
    tokens = tokenize_st(source)
    parser = STParser(tokens)
    return parser.parse_program()


# ---------------------------------------------------------------------------
# Standard IEC 61131-3 Function Blocks
# ---------------------------------------------------------------------------


@dataclass
class TimerBlock:
    """IEC 61131-3 TON (on-delay), TOF (off-delay), or TP (pulse) timer block."""

    mode: str  # "TON", "TOF", "TP"
    q: bool = False
    et: float = 0.0
    _prev_in: bool = False
    _pulse_active: bool = False

    def step(self, dt_s: float, args: Dict[str, Any]) -> None:
        """Execute one scan step of the timer block."""
        inp = bool(args.get("IN", False))
        pt = max(float(args.get("PT", 0.0)), 0.0)
        if self.mode == "TON":
            if inp:
                self.et = min(pt, self.et + dt_s)
                self.q = self.et >= pt
            else:
                self.et = 0.0
                self.q = False
        elif self.mode == "TOF":
            if inp:
                self.q = True
                self.et = 0.0
            else:
                if self.q:
                    self.et = min(pt, self.et + dt_s)
                    if self.et >= pt:
                        self.q = False
        elif self.mode == "TP":
            rising = inp and not self._prev_in
            if rising and not self._pulse_active:
                self._pulse_active = True
                self.et = 0.0
                self.q = True
            if self._pulse_active:
                self.et += dt_s
                if self.et >= pt:
                    self.et = pt
                    self.q = False
                    self._pulse_active = False
            else:
                self.et = 0.0
                self.q = False
        self._prev_in = inp


@dataclass
class CounterBlock:
    """IEC 61131-3 CTU (count-up) or CTD (count-down) industrial counter."""

    mode: str  # "CTU", "CTD"
    q: bool = False
    cv: int = 0
    _prev_clk: bool = False

    def step(self, dt_s: float, args: Dict[str, Any]) -> None:
        """Execute one scan step of the counter block."""
        _ = dt_s
        pv = int(args.get("PV", 1))
        if self.mode == "CTU":
            cu = bool(args.get("CU", False))
            r = bool(args.get("R", False))
            if r:
                self.cv = 0
            elif cu and not self._prev_clk:
                self.cv += 1
            self.q = self.cv >= pv
            self._prev_clk = cu
        else:
            cd = bool(args.get("CD", False))
            ld = bool(args.get("LD", False))
            if ld:
                self.cv = pv
            elif cd and not self._prev_clk:
                self.cv -= 1
            self.q = self.cv <= 0
            self._prev_clk = cd


@dataclass
class BistableLatch:
    """IEC 61131-3 SR (set-dominant) or RS (reset-dominant) safety latch."""

    mode: str  # "SR", "RS"
    q: bool = False

    def step(self, dt_s: float, args: Dict[str, Any]) -> None:
        """Update bistable output Q1/Q."""
        _ = dt_s
        s = bool(args.get("S1", args.get("S", False)))
        r = bool(args.get("R1", args.get("R", False)))
        if self.mode == "SR":
            self.q = s or (self.q and not r)
        else:
            self.q = (not r) and (s or self.q)


@dataclass
class EdgeDetector:
    """IEC 61131-3 R_TRIG (rising) or F_TRIG (falling) edge detector."""

    mode: str  # "R_TRIG", "F_TRIG"
    q: bool = False
    _prev: bool = False

    def step(self, dt_s: float, args: Dict[str, Any]) -> None:
        """Detect single-scan signal transition."""
        _ = dt_s
        clk = bool(args.get("CLK", False))
        if self.mode == "R_TRIG":
            self.q = clk and not self._prev
        else:
            self.q = (not clk) and self._prev
        self._prev = clk


@dataclass
class DiscretePIDBlock:
    """Industrial anti-windup discrete PID controller with derivative-on-measurement."""

    out: float = 0.0
    error: float = 0.0
    _integral: float = 0.0
    _prev_pv: Optional[float] = None

    def step(self, dt_s: float, args: Dict[str, Any]) -> None:
        """Compute bounded PID control output with clamping anti-windup."""
        sp = float(args.get("SP", 0.0))
        pv = float(args.get("PV", 0.0))
        kp = float(args.get("KP", 1.0))
        ki = float(args.get("KI", 0.0))
        kd = float(args.get("KD", 0.0))
        out_min = float(args.get("OUT_MIN", 0.0))
        out_max = float(args.get("OUT_MAX", 100.0))
        enable = bool(args.get("EN", True))

        if not enable:
            self.out = out_min
            self._integral = 0.0
            self._prev_pv = pv
            self.error = 0.0
            return

        err = sp - pv
        self.error = err
        p_term = kp * err
        d_term = 0.0
        if self._prev_pv is not None and dt_s > 0.0:
            d_term = -kd * (pv - self._prev_pv) / dt_s
        self._prev_pv = pv

        cand_int = self._integral + ki * err * dt_s
        raw_out = p_term + cand_int + d_term
        clamped = max(out_min, min(out_max, raw_out))
        # Conditional integration anti-windup: freeze integral if saturated in error direction
        if (raw_out == clamped) or (clamped == out_max and err < 0.0) or (
            clamped == out_min and err > 0.0
        ):
            self._integral = cand_int
        self.out = max(out_min, min(out_max, p_term + self._integral + d_term))


# ---------------------------------------------------------------------------
# Deterministic OB1 Scan-Cycle Runtime
# ---------------------------------------------------------------------------


@dataclass
class ScanTelemetry:
    """Execution telemetry from a single OB1 PLC scan cycle."""

    scan_index: int
    sim_time_s: float
    wall_time_ms: float
    watchdog_ok: bool
    outputs: Dict[str, Any]


class PLCController:
    """Deterministic cyclic ``OB1`` runtime executing a compiled IEC 61131-3 ST program."""

    def __init__(
        self,
        ast: ProgramAST,
        scan_period_s: float = 0.1,
        watchdog_ms: float = 50.0,
    ) -> None:
        self.ast = ast
        self.scan_period_s = scan_period_s
        self.watchdog_ms = watchdog_ms
        self.vars: Dict[str, Any] = {}
        self.blocks: Dict[str, Any] = {}
        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.scan_count: int = 0
        self.sim_time_s: float = 0.0
        self._init_memory()

    def _init_memory(self) -> None:
        self.vars.clear()
        self.blocks.clear()
        self.input_names.clear()
        self.output_names.clear()
        for decl in self.ast.declarations:
            vt = decl.var_type
            if vt in ("TON", "TOF", "TP"):
                self.blocks[decl.name] = TimerBlock(mode=vt)
            elif vt in ("CTU", "CTD"):
                self.blocks[decl.name] = CounterBlock(mode=vt)
            elif vt in ("SR", "RS"):
                self.blocks[decl.name] = BistableLatch(mode=vt)
            elif vt in ("R_TRIG", "F_TRIG"):
                self.blocks[decl.name] = EdgeDetector(mode=vt)
            elif vt == "PID":
                self.blocks[decl.name] = DiscretePIDBlock()
            else:
                if decl.initial_value is not None:
                    val: Any = decl.initial_value
                elif vt == "BOOL":
                    val = False
                elif vt == "INT":
                    val = 0
                else:
                    val = 0.0
                self.vars[decl.name] = val
                if decl.section == "VAR_INPUT":
                    self.input_names.append(decl.name)
                elif decl.section == "VAR_OUTPUT":
                    self.output_names.append(decl.name)

    def reset(self) -> None:
        """Reset all PLC registers, timers, counters, and latches to cold-boot state."""
        self.scan_count = 0
        self.sim_time_s = 0.0
        self._init_memory()

    def scan(self, inputs: Optional[Dict[str, Any]] = None) -> ScanTelemetry:
        """Execute one deterministic OB1 scan cycle: Read Inputs -> Execute -> Commit Outputs."""
        t0 = time.perf_counter()
        if inputs:
            for k, v in inputs.items():
                self.vars[k] = v

        self._exec_block(self.ast.statements)
        self.scan_count += 1
        self.sim_time_s += self.scan_period_s

        wall_ms = (time.perf_counter() - t0) * 1000.0
        outputs = {name: self.vars[name] for name in self.output_names if name in self.vars}
        return ScanTelemetry(
            scan_index=self.scan_count,
            sim_time_s=self.sim_time_s,
            wall_time_ms=wall_ms,
            watchdog_ok=(wall_ms <= self.watchdog_ms),
            outputs=outputs,
        )

    def _exec_block(self, stmts: Sequence[Stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                self.vars[stmt.target] = self._eval_expr(stmt.expr)
            elif isinstance(stmt, IfStmt):
                executed = False
                for cond, body in stmt.branches:
                    if bool(self._eval_expr(cond)):
                        self._exec_block(body)
                        executed = True
                        break
                if not executed and stmt.else_body:
                    self._exec_block(stmt.else_body)
            elif isinstance(stmt, CaseStmt):
                sel = int(self._eval_expr(stmt.selector))
                matched = False
                for labels, body in stmt.cases:
                    if sel in labels:
                        self._exec_block(body)
                        matched = True
                        break
                if not matched and stmt.else_body:
                    self._exec_block(stmt.else_body)
            elif isinstance(stmt, ForStmt):
                start = int(self._eval_expr(stmt.start_expr))
                end = int(self._eval_expr(stmt.end_expr))
                step = int(self._eval_expr(stmt.step_expr)) if stmt.step_expr else 1
                if step == 0:
                    raise RuntimeError("FOR loop BY step cannot be zero")
                idx = start
                guard = 0
                while (idx <= end if step > 0 else idx >= end) and guard < 10000:
                    self.vars[stmt.var_name] = idx
                    self._exec_block(stmt.body)
                    idx += step
                    guard += 1
            elif isinstance(stmt, WhileStmt):
                guard = 0
                while bool(self._eval_expr(stmt.cond)) and guard < 10000:
                    self._exec_block(stmt.body)
                    guard += 1
            elif isinstance(stmt, FBCallStmt):
                blk = self.blocks.get(stmt.instance_name)
                if blk is None:
                    raise KeyError(f"Unknown function block instance '{stmt.instance_name}'")
                eval_args = {k: self._eval_expr(v) for k, v in stmt.args}
                blk.step(self.scan_period_s, eval_args)

    def _eval_expr(self, expr: Expr) -> Any:
        if isinstance(expr, LiteralExpr):
            return expr.value
        if isinstance(expr, VarExpr):
            if expr.name not in self.vars:
                raise KeyError(f"Undeclared PLC variable '{expr.name}'")
            return self.vars[expr.name]
        if isinstance(expr, FieldExpr):
            blk = self.blocks.get(expr.target)
            if blk is None:
                raise KeyError(f"Unknown function block '{expr.target}'")
            attr = expr.field_name.lower()
            if attr == "q1":
                attr = "q"
            if not hasattr(blk, attr):
                raise AttributeError(
                    f"Function block '{expr.target}' has no field '{expr.field_name}'"
                )
            return getattr(blk, attr)
        if isinstance(expr, UnaryExpr):
            val = self._eval_expr(expr.operand)
            if expr.op == "NOT":
                return not bool(val)
            if expr.op == "-":
                return -val
            return +val
        if isinstance(expr, BinaryExpr):
            if expr.op == "AND":
                return bool(self._eval_expr(expr.left)) and bool(self._eval_expr(expr.right))
            if expr.op == "OR":
                return bool(self._eval_expr(expr.left)) or bool(self._eval_expr(expr.right))
            if expr.op == "XOR":
                return bool(self._eval_expr(expr.left)) ^ bool(self._eval_expr(expr.right))
            lv = self._eval_expr(expr.left)
            rv = self._eval_expr(expr.right)
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
            if expr.op == "/":
                return lv / rv if rv != 0 else 0.0
            if expr.op == "MOD":
                return lv % rv if rv != 0 else 0
            if expr.op == "=":
                return lv == rv
            if expr.op == "<>":
                return lv != rv
            if expr.op == "<":
                return lv < rv
            if expr.op == "<=":
                return lv <= rv
            if expr.op == ">":
                return lv > rv
            if expr.op == ">=":
                return lv >= rv
        raise ValueError(f"Unsupported AST expression node: {expr}")


# ---------------------------------------------------------------------------
# Ladder Logic (LD) Rung Network Evaluator
# ---------------------------------------------------------------------------


class CoilType(str, Enum):
    """IEC 61131-3 Ladder Logic output coil behavior."""

    NORMAL = "NORMAL"
    SET = "SET"
    RESET = "RESET"


@dataclass(frozen=True)
class LadderContact:
    """Normally-Open (NO) or Normally-Closed (NC) ladder input contact."""

    tag: str
    normally_closed: bool = False


@dataclass(frozen=True)
class LadderRung:
    """Single Ladder Logic rung with parallel OR branches of series AND contacts."""

    rung_id: str
    description: str
    branches: Tuple[Tuple[LadderContact, ...], ...]
    coil_tag: str
    coil_type: CoilType = CoilType.NORMAL


class LadderNetwork:
    """Evaluates an ordered IEC 61131-3 Ladder Logic rung diagram deterministically."""

    def __init__(self, rungs: Sequence[LadderRung]) -> None:
        self.rungs = list(rungs)

    def evaluate(self, memory: Dict[str, bool]) -> Dict[str, bool]:
        """Evaluate every rung left-to-right, top-to-bottom, mutating and returning memory."""
        state = dict(memory)
        for rung in self.rungs:
            rung_energized = False
            for branch in rung.branches:
                branch_on = True
                for contact in branch:
                    val = bool(state.get(contact.tag, False))
                    if contact.normally_closed:
                        val = not val
                    if not val:
                        branch_on = False
                        break
                if branch_on:
                    rung_energized = True
                    break

            if rung.coil_type == CoilType.NORMAL:
                state[rung.coil_tag] = rung_energized
            elif rung.coil_type == CoilType.SET and rung_energized:
                state[rung.coil_tag] = True
            elif rung.coil_type == CoilType.RESET and rung_energized:
                state[rung.coil_tag] = False
        return state

    def render_ascii(self, memory: Optional[Dict[str, bool]] = None) -> str:
        """Render the complete Ladder Logic network in strict 7-bit ASCII."""
        lines: List[str] = ["LADDER LOGIC SAFETY INTERLOCK DIAGRAM (IEC 61131-3 LD)"]
        lines.append("=" * 74)
        mem = memory or {}
        for rung in self.rungs:
            coil_sym = (
                "(S)"
                if rung.coil_type == CoilType.SET
                else ("(R)" if rung.coil_type == CoilType.RESET else "( )")
            )
            coil_val = "1" if mem.get(rung.coil_tag, False) else "0"
            lines.append(f"-- {rung.rung_id}: {rung.description}")
            for b_idx, branch in enumerate(rung.branches):
                prefix = "|-" if b_idx == 0 else "+-"
                parts = []
                for c in branch:
                    sym = f"[/{c.tag}]" if c.normally_closed else f"[{c.tag}]"
                    parts.append(sym)
                chain = "--".join(parts)
                if b_idx == 0:
                    lines.append(f"{prefix}-{chain}---{coil_sym} {rung.coil_tag}={coil_val}--|")
                else:
                    lines.append(f"{prefix}-{chain}---+")
        lines.append("=" * 74)
        return "\n".join(lines)
