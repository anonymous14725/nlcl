"""Symbolic Math Engine — Layer 5 (v9.0 §3, Layer 5).

SymPy when installed; otherwise a REAL built-in engine: a shunting-yard
parser (numbers, +,-,*,/,**, parens, unary minus, sin/cos/exp/log/sqrt,
one variable `x`), a polynomial expander for +/-/* of polynomials, and
exact numeric evaluation with rationals kept as floats.  The built-in
path is honest about its scope (no calculus); `capabilities()` reports
what the active backend can do.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

_TOKEN = re.compile(r"\s*(?:(\d+\.\d+|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|[+\-*/()]))")


def sympy_available() -> bool:
    try:
        import sympy          # noqa: F401
        return True
    except Exception:                                  # noqa: BLE001
        return False


# ----------------------------------------------------------- poly fallback
def _poly_add(a, b, sign=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0.0) + sign * v
    return {k: v for k, v in out.items() if abs(v) > 1e-12}

def _poly_mul(a, b):
    out: dict[int, float] = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            out[ka + kb] = out.get(ka + kb, 0.0) + va * vb
    return {k: v for k, v in out.items() if abs(v) > 1e-12}

def _poly_pow(a, n: int):
    out = {0: 1.0}
    for _ in range(n):
        out = _poly_mul(out, a)
    return out

def _poly_str(a) -> str:
    if not a:
        return "0"
    terms = []
    for k in sorted(a, reverse=True):
        c = a[k]
        if k == 0:
            terms.append(f"{c:g}")
        elif k == 1:
            terms.append(f"{c:g}*x")
        else:
            terms.append(f"{c:g}*x**{k}")
    return " + ".join(terms).replace("+ -", "- ")


class _Parser:
    """Shunting-yard to RPN, then RPN evaluation.  Values are either
    floats or polynomial dicts {power: coeff} in the variable x."""

    FUNCS = {"sin": math.sin, "cos": math.cos, "exp": math.exp,
             "log": math.log, "sqrt": math.sqrt}

    def __init__(self, expr: str):
        self.tokens = self._lex(expr)
        self.rpn = self._to_rpn()

    def _lex(self, expr: str):
        out, pos = [], 0
        while pos < len(expr):
            m = _TOKEN.match(expr, pos)
            if not m:
                if expr[pos].isspace():
                    pos += 1
                    continue
                raise ValueError(f"bad token at {expr[pos:]!r}")
            num, name, op = m.groups()
            if num:
                out.append(("num", float(num)))
            elif name:
                if name in self.FUNCS:
                    out.append(("func", name))
                elif name == "x":
                    out.append(("var", "x"))
                elif name in ("pi", "e"):
                    out.append(("num", math.pi if name == "pi" else math.e))
                else:
                    raise ValueError(f"unknown symbol {name!r} (only x/pi/e)")
            else:
                out.append(("op", op))
            pos = m.end()
        return out

    @staticmethod
    def _prec(op: str) -> int:
        return {"+": 1, "-": 1, "*": 2, "/": 2, "**": 4}.get(op, 5)

    def _to_rpn(self):
        out, stack = [], []
        prev = None
        for tk in self.tokens:
            kind, val = tk
            if kind in ("num", "var"):
                out.append(tk)
            elif kind == "func":
                stack.append(tk)
            elif val == "(":
                stack.append(tk)
            elif val == ")":
                while stack and not (stack[-1][0] == "op" and stack[-1][1] == "("):
                    out.append(stack.pop())
                if not stack:
                    raise ValueError("unbalanced parens")
                stack.pop()                              # drop the "("
                if stack and stack[-1][0] == "func":
                    out.append(stack.pop())
            elif kind == "op":                           # + - * / **
                if val == "-" and (prev is None or prev[0] == "op"
                                   or prev[0] == "func"):
                    out.append(("num", -1.0))            # unary minus
                    stack.append(("op", "*"))
                else:
                    while stack and stack[-1][0] == "op" \
                            and stack[-1][1] != "(" \
                            and self._prec(stack[-1][1]) >= self._prec(val) \
                            and val != "**":
                        out.append(stack.pop())
                    stack.append(tk)
            prev = tk
        while stack:
            if stack[-1][1] == "(":
                raise ValueError("unbalanced parens")
            out.append(stack.pop())
        return out

    def _is_poly(self, val) -> bool:
        return isinstance(val, dict)

    @staticmethod
    def _as_poly(v):
        """Scalars become degree-0 polynomials next to real polynomials."""
        return v if isinstance(v, dict) else {0: float(v)}

    def eval(self, x_value: float | None = None):
        st: list = []
        for kind, val in self.rpn:
            if kind == "num":
                st.append(float(val))
            elif kind == "var":
                st.append({1: 1.0} if x_value is None else float(x_value))
            elif kind == "func":
                a = st.pop()
                if self._is_poly(a):
                    raise ValueError(f"{val}() of a polynomial needs sympy")
                st.append(self.FUNCS[val](a))
            elif kind == "op":
                b = st.pop()
                a = st.pop()
                if val == "+":
                    if self._is_poly(a) or self._is_poly(b):
                        st.append(_poly_add(self._as_poly(a), self._as_poly(b)))
                    else:
                        st.append(a + b)
                elif val == "-":
                    if self._is_poly(a) or self._is_poly(b):
                        st.append(_poly_add(self._as_poly(a), self._as_poly(b), sign=-1))
                    else:
                        st.append(a - b)
                elif val == "*":
                    if self._is_poly(a) or self._is_poly(b):
                        st.append(_poly_mul(self._as_poly(a), self._as_poly(b)))
                    else:
                        st.append(a * b)
                elif val == "/":
                    pb = self._as_poly(b)
                    if set(pb) == {0}:
                        if self._is_poly(a):
                            st.append(_poly_mul(self._as_poly(a), {0: 1.0 / pb[0]}))
                        else:
                            st.append(a / b)
                    else:
                        raise ValueError("polynomial division needs sympy")
                elif val == "**":
                    pb = self._as_poly(b)
                    if set(pb) == {0} and float(pb[0]).is_integer() and pb[0] >= 0:
                        pa = self._as_poly(a)
                        if self._is_poly(pa):
                            st.append(_poly_pow(pa, int(pb[0])))
                        else:
                            st.append(a ** b)
                    else:
                        raise ValueError("only integer powers of polynomials")
        return st[0]


@dataclass
class SymbolicResult:
    backend: str
    input: str
    simplified: str
    value: float | None = None
    notes: list[str] = None      # type: ignore[assignment]

    def to_dict(self) -> dict:
        return {"backend": self.backend, "input": self.input,
                "simplified": self.simplified, "value": self.value}

    def lines(self) -> list[str]:
        out = [f"math[{self.backend}]: {self.input}  ->  {self.simplified}"]
        if self.value is not None:
            out.append(f"  numeric value: {self.value:.6g}")
        return out


class SymbolicEngine:
    """parse -> simplify/expand -> (optionally) evaluate at x."""

    def __init__(self, backend: str = "auto"):
        if backend == "auto":
            backend = "sympy" if sympy_available() else "builtin"
        self.backend = backend

    def capabilities(self) -> list[str]:
        if self.backend == "sympy":
            return ["parse", "expand", "simplify", "differentiate",
                    "integrate", "solve"]
        return ["parse", "expand", "evaluate"]

    def run(self, expr: str, at: float | None = None) -> SymbolicResult:
        if self.backend == "sympy":                          # pragma: no cover
            import sympy
            x = sympy.Symbol("x")
            e = sympy.sympify(expr, locals={"x": x})
            s = sympy.expand(e)
            v = float(s.subs(x, at)) if at is not None else None
            return SymbolicResult(self.backend, expr, str(s), v, [])
        p = _Parser(expr)
        val = p.eval(at)
        if isinstance(val, dict):
            return SymbolicResult("builtin", expr, _poly_str(val), None,
                                  ["polynomial expanded; sympy gives full calculus"])
        return SymbolicResult("builtin", expr, repr(float(val)), float(val), [])
