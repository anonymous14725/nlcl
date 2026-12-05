"""minipl - a small APL-subset array kernel for NLCL's SOLVE action.

This is the "array layer" of the solver: natural-language math questions are
compiled to APL notation (see nlcl/solver.py) and evaluated here.

Subset (kept deliberately small):
    scalars and vectors        3 5 8          (space juxtaposition)
    monadic verbs              ⍳ (iota)  ⍴ (shape)  - + * ⌈ ⌊
    dyadic verbs               + - × ÷ * ⌈ ⌊ |   (a|b = b mod a, APL order)
    dyadic ⍴                   reshape:  2 3⍴⍳6  ->  2x3 matrix
    reductions                 +/ ×/ ...        (right-to-left fold, first axis)

Evaluation is APL-style: no operator precedence, right to left.  A dyadic
verb's left argument is the single array immediately to its left, its right
argument is everything to its right - so  2×3+4  is  2×(3+4) = 14.  (When the
solver compiles plain English arithmetic it inserts parentheses so that the
English left-to-right meaning is preserved; see solver.py.)

Scalar extension: a scalar extends over any shape; equal shapes combine
elementwise.  1-based like classic APL (IO<-1).

Only the Python standard library, like the rest of the NLCL core.
"""
from __future__ import annotations

import itertools
import math
import re

# ---------------------------------------------------------------- values
# A value is a python scalar (int/float) or a nested, non-ragged list.


def shape(v) -> list:
    if not isinstance(v, list):
        return []
    if not v:
        return [0]
    return [len(v)] + shape(v[0])


def _check(v) -> None:
    if isinstance(v, list) and v:
        s = shape(v[0])
        for x in v[1:]:
            if shape(x) != s:
                raise ValueError(f"ragged array in {render(v)}")
        for x in v:
            _check(x)


def _flat(v):
    if not isinstance(v, list):
        yield v
        return
    for x in v:
        yield from _flat(x)


def reshape(dims, fill):
    if not isinstance(dims, list) or not dims or any(not isinstance(d, int) or d < 0 for d in dims):
        raise ValueError("⍴ (reshape) wants a vector of non-negative integers on the left")
    items = list(_flat(fill))
    if not items and all(d > 0 for d in dims):
        raise ValueError("reshape: empty fill")
    it = itertools.cycle(items)

    def build(d):
        if not d:
            return next(it)
        if len(d) == 1:
            return [next(it) for _ in range(d[0])]
        return [build(d[1:]) for _ in range(d[0])]

    return build(list(dims))


def iota(n):
    if isinstance(n, list) or not isinstance(n, int) or n < 0:
        raise ValueError("⍳ wants a non-negative integer")
    return list(range(1, n + 1))


# ---------------------------------------------------------------- verbs
DY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "×": lambda a, b: a * b,
    "÷": lambda a, b: a / b,
    "*": lambda a, b: a ** b,
    "⌈": lambda a, b: max(a, b),
    "⌊": lambda a, b: min(a, b),
    "|": lambda a, b: b % a,          # X|Y = Y residue X (APL order)
    "⍴": lambda a, b: reshape(a, b),  # L⍴R fills R into shape L
}

MON = {
    "⍳": iota,
    "⍴": shape,
    "-": lambda x: -x,
    "+": lambda x: x,
    "*": math.exp,
    "⌈": math.ceil,
    "⌊": math.floor,
}


def dyad(op, a, b):
    if op == "⍴":                               # reshape: left is a shape vector
        return reshape(a, b)
    la, lb = isinstance(a, list), isinstance(b, list)
    if not la and not lb:
        return DY[op](a, b)
    if not lb:                                   # scalar right, broadcast
        return [dyad(op, x, b) for x in a]
    if not la:                                   # scalar left, broadcast
        return [dyad(op, a, y) for y in b]
    if shape(a) == shape(b):
        return [dyad(op, x, y) for x, y in zip(a, b)]
    raise ValueError(f"shape mismatch {shape(a)} vs {shape(b)}")


def monad(op, v):
    if op == "⍴":                                # shape is never elementwise
        return shape(v)
    if isinstance(v, list):
        return [monad(op, x) for x in v]
    return MON[op](v)


def reduce_(op, v):
    if not isinstance(v, list):
        return v
    if not v:
        raise ValueError("reduction of an empty array")
    acc = v[-1]
    for x in reversed(v[:-1]):
        acc = dyad(op, x, acc)                   # right-to-left fold
    return acc


# ---------------------------------------------------------------- lexer
_LEX = re.compile(r"\d+(?:\.\d+)?|[⍳⍴+\-×÷*⌈⌊|/()]|\S")


def lex(src: str) -> list:
    out = []
    for m in _LEX.finditer(src):
        t = m.group(0)
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            out.append(("num", float(t) if "." in t else int(t)))
        elif t in "⍳⍴+-×÷*⌈⌊|/()":
            out.append(("sym", t))
        else:
            raise ValueError(f"unexpected character {t!r}")
    return out


# ---------------------------------------------------------------- parser
class _P:
    """expr   := operand [ dyad expr ]        (right-assoc, no precedence)
       operand := number+ | ( expr ) | monad expr | verb / expr
    """

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def expr(self):
        left = self.operand()
        kind, s = self.peek()
        if kind == "sym" and s in DY:
            self.i += 1
            return dyad(s, left, self.expr())     # right arg = whole rest
        return left

    def operand(self):
        kind, s = self.peek()
        if kind == "num":                          # juxtaposition -> vector
            vals = [s]
            self.i += 1
            while self.peek()[0] == "num":
                vals.append(self.peek()[1])
                self.i += 1
            return vals[0] if len(vals) == 1 else vals
        if kind != "sym":
            raise ValueError(f"expected an operand, got {s!r}")
        if s == "(":
            self.i += 1
            v = self.expr()
            if self.peek() != ("sym", ")"):
                raise ValueError("missing )")
            self.i += 1
            return v
        # reduction: a dyadic verb glyph followed by /
        if s in DY and self.i + 1 < len(self.t) and self.t[self.i + 1] == ("sym", "/"):
            self.i += 2
            return reduce_(s, self.expr())
        if s in MON:
            self.i += 1
            return monad(s, self.expr())
        raise ValueError(f"unexpected token {s!r}")


# ---------------------------------------------------------------- api
def evaluate(src: str):
    """Evaluate a string of APL-subset notation.  Raises ValueError on bad input."""
    toks = lex(src)
    if not toks:
        raise ValueError("empty expression")
    p = _P(toks)
    v = p.expr()
    if p.i != len(toks):
        raise ValueError("trailing tokens")
    _check(v)
    return v


def _fmt(x) -> str:
    if isinstance(x, float) and x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return f"{x:g}" if isinstance(x, float) else str(x)


def render(v) -> str:
    if isinstance(v, list):
        if all(not isinstance(x, list) for x in v):
            return " ".join(_fmt(x) for x in v)
        return "\n".join(render(row) for row in v)
    return _fmt(v)


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    cases = [
        ("⍳5", [1, 2, 3, 4, 5]),
        ("10+1 2 3", [11, 12, 13]),
        ("2×⍳4", [2, 4, 6, 8]),
        ("2×3+4", 14),
        ("+/(⍳10)*2", 385),
        ("×/3 4 5", 60),
        ("(+/3 5 8)÷⍴3 5 8", [16 / 3]),
        ("2 3⍴⍳6", [[1, 2, 3], [4, 5, 6]]),
        ("+/2 3⍴⍳6", [5, 7, 9]),
        ("7|19", 5),
        ("⌈2.5 1.2", [3, 2]),
    ]
    ok = 0
    for src, want in cases:
        got = evaluate(src)
        assert got == want, f"{src}: got {got!r}, want {want!r}"
        ok += 1
    print(f"minipl: {ok}/{len(cases)} kernel checks passed")
