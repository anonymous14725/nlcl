"""solver - the SOLVE action: questions, equations and logic facts.

Three routes, one action:
  array  Op(SOLVE, kind="array",  text="+/(⍳10)*2")   -> nlcl/minipl.py
  logic  Op(SOLVE, kind="logic",  text="between(-100,100,X), X+3 =:= 10")
         -> the project's own embedded Prolog engine (nlcl/prolog.py)
  fact   Op(SOLVE, kind="fact",   text="age(ali,41)")  asserted into the
         solver's Prolog database, persisting for the session (the same
         persistent-state idea as the interpreter's SystemState).

Adaptive vocabulary (":teach <word> means <notation>"): a taught word maps
to APL notation with a vector parameter ("v").  Every definition is dry-run
on a probe vector BEFORE it is accepted - the same validate-before-accept
rule the rest of NLCL's adaptive vocabulary follows - so a broken notation
is rejected, nothing is learned.

Division of labour between the two engines:
  unknowns / relations / search  -> Prolog   (unification, backtracking)
  structure / bulk arithmetic   -> APL      (rank polymorphism, reductions)
  mixed                         -> Prolog retrieves facts, APL computes on them
"""
from __future__ import annotations

import re

from . import minipl
from .prolog import Prolog

# ------------------------------------------------------------------ frames


def _nums(txt: str) -> str:
    return " ".join(re.split(r"[ ,]+", txt.strip()))


def _avg(v: str) -> str:
    return f"(+/{v})÷⍴{v}"


ARRAY_FRAMES = [
    (re.compile(r"the sum of the first (\d+) squares"),
     lambda m: f"+/(⍳{m.group(1)})*2"),
    (re.compile(r"the sum of the first (\d+) numbers"),
     lambda m: f"+/⍳{m.group(1)}"),
    (re.compile(r"the average of ((?:\d+[ ,]+)+\d+)"),
     lambda m: _avg(_nums(m.group(1)))),
    (re.compile(r"the sum of ((?:\d+[ ,]+)+\d+)"),
     lambda m: f"+/{_nums(m.group(1))}"),
    (re.compile(r"the product of ((?:\d+[ ,]+)+\d+)"),
     lambda m: f"×/{_nums(m.group(1))}"),
    (re.compile(r"(\d+) \w+ each (?:have|has) (\d+) \w+(?: and each \w+ (?:has|have|holds?) (\d+) \w+)?"
                r"[ ,]+how many \w+ (?:in total|altogether|are there)\b"),
     lambda m: "×/" + " ".join(g for g in m.groups() if g)),
]

# Plain English arithmetic -> APL notation.  Parentheses keep the English
# left-to-right meaning alive inside APL's right-to-left evaluation:
# "12 times 8 plus 4" -> ((12×8)+4) = 100, whereas 12×8+4 would be 12×(8+4).
_ARITH_WORDS = {"multiplied by": "×", "divided by": "÷", "to the power of": "*",
                "plus": "+", "and": "+", "minus": "-", "less": "-",
                "times": "×", "over": "÷"}
_ARITH_RX = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(_ARITH_WORDS, key=len, reverse=True)) + r")\b")

EQ_RX = re.compile(r"if ([a-z]\w*) (plus|minus|times) (-?\d+) equals (-?\d+), "
                   r"what is ([a-z]\w*)")
AGE_RX = re.compile(r"^([a-z]\w+) is (-?\d+) years? old$")
OLDER_RX = re.compile(r"^([a-z]\w+) is older than ([a-z]\w+)$")
OLDEST_RX = re.compile(r"^who (?:is|was) the oldest\b")
AVGAGE_RX = re.compile(r"^the average age of ((?:[a-z]\w*[ ,]+)+[a-z]\w*)")
HOWMUCH_RX = re.compile(r"^(?:how much|what) is (.+)$")

# taught notation words ("average means (+/v)÷⍴v"); shared so the parser
# (which has no session) sees what the runtime taught.  Single vector
# parameter "v" in this prototype.
#
# The persistent baseline comes from the APL detection keys (nlcl/kb/apl_keys.tsv,
# loaded and dry-run validated by nlcl/agent.py): "sum" -> +/v, "average" -> (+/v)÷⍴v, ...
# Words taught at runtime with ':teach' add to it for the session.
TAUGHT: dict[str, str] = {}


def _load_apl_keys() -> None:
    """Merge the validated APL detection keys into the taught vocabulary (once per process)."""
    try:
        from .agent import load_apl_keys
        for w, notation in load_apl_keys().items():
            TAUGHT.setdefault(w, notation)
    except Exception:                                              # noqa: BLE001 - the solver works without the agent too
        pass


_load_apl_keys()


def _is_question(low: str) -> bool:
    return bool(re.match(r"^(what|how|who|which|where|when|why)\b", low))


def _frame_match(rx, low):
    """Fire a non-anchored frame only when the sentence is a question (wh
    start, or the frame itself asks "how many") or the frame covers most of
    it - so an ordinary command like 'create an object with the sum of 3 4 5'
    is never hijacked."""
    m = rx.search(low)
    if not m:
        return None
    if _is_question(low) or "how many" in low or "how much" in low \
            or len(m.group(0)) >= 0.6 * len(low):
        return m
    return None


def question_op(text: str):
    """Try to read a whole sentence as a SOLVE op.  Returns Op or None.

    Only fires on clear question/math shapes (wh-questions, exact fact
    sentences, "X is older than Y"); anything else returns None so the
    ordinary command parser stays in charge.
    """
    from .ir import Op
    low = text.lower().strip().rstrip(".!?")

    for rx, build in ARRAY_FRAMES:
        m = _frame_match(rx, low)
        if m:
            return Op("SOLVE", kind="array", text=build(m))

    if TAUGHT:
        m = _frame_match(re.compile(rf"\bthe ({'|'.join(re.escape(w) for w in TAUGHT)}) of ((?:\d+[ ,]+)+\d+)\b"), low)
        if m:
            tpl = TAUGHT[m.group(1)]
            return Op("SOLVE", kind="array",
                      text=re.sub(r"\bv\b", _nums(m.group(2)), tpl))

    m = EQ_RX.search(low)
    if m and m.group(1) == m.group(5):
        var, op, k, n = m.group(1), m.group(2), m.group(3), m.group(4)
        plop = {"plus": "+", "minus": "-", "times": "*"}[op]
        v = var.upper()                     # Prolog variables start upper-case
        return Op("SOLVE", kind="logic",
                  text=f"between(-100,100,{v}), {v}{plop}{k} =:= {n}")

    m = AGE_RX.match(low)
    if m:
        return Op("SOLVE", kind="fact", text=f"age({m.group(1)},{m.group(2)})")

    m = OLDER_RX.match(low)
    if m:
        return Op("SOLVE", kind="fact", text=f"older({m.group(1)},{m.group(2)})")

    if OLDEST_RX.match(low):
        return Op("SOLVE", kind="logic", text="oldest(P)")

    m = AVGAGE_RX.match(low)
    if m:
        names = [w for w in re.split(r"[ ,]+", m.group(1).strip()) if w != "and"]
        return Op("SOLVE", kind="array", text="", props={"ages_of": names})

    m = HOWMUCH_RX.match(low)
    if m:
        body = _arithmetic_to_apl(m.group(1))
        if body:
            return Op("SOLVE", kind="array", text=body)
    return None


def _arithmetic_to_apl(body: str) -> str | None:
    """'12 times 8 plus 4' -> '((12×8)+4)'.  Returns None if the shape is
    not strict number/op/number/.../number."""
    tokens = _ARITH_RX.split(body)
    if len(tokens) < 3 or len(tokens) % 2 == 0:
        return None
    nums = []
    for t in tokens[0::2]:
        t = t.strip().rstrip(",")
        if not re.fullmatch(r"\d+(?:\.\d+)?", t):
            return None
        nums.append(t)
    acc = nums[0]
    for opw, n in zip(tokens[1::2], nums[1:]):
        acc = f"({acc}{_ARITH_WORDS[opw.strip()]}{n})"
    return acc


# ------------------------------------------------------------------ solver
class Solver:
    """Holds the logic facts (a Prolog database) and executes SOLVE ops."""

    def __init__(self):
        self.p = Prolog()
        # age/2 and older/2 facts are asserted from English sentences; the
        # rules below derive everything else (transitivity, "the oldest").
        self.p.consult_text(
            "tolder(A, B) :- older(A, B).\n"
            "tolder(A, B) :- older(A, C), tolder(C, B).\n"
            "oldest(P) :- person(P), \\+ tolder(Q, P).\n")

    # ---- execution of a SOLVE op; returns lines for the user
    def execute(self, op) -> list[str]:
        kind = op.kind or "array"
        if kind == "fact":
            self._assert_person_fact(op.text)
            return [f"  fact: {op.text}.   [persists for logic queries]"]
        if kind == "logic":
            return self._logic(op.text)
        if kind == "array":
            return self._array(op)
        return [f"? unknown solve kind {kind!r}"]

    def _array(self, op) -> list[str]:
        notation = op.text
        out: list[str] = []
        if op.props.get("ages_of"):          # mixed route: Prolog first
            ages, missing = [], []
            for n in op.props["ages_of"]:
                r = self.p.query(f"age({n},A)")
                if r:
                    ages.append(r[0]["A"])
                else:
                    missing.append(n)
            if missing:
                return [f"? unknown age for: {' '.join(missing)} - state the ages first "
                        "(e.g. 'ali is 41 years old')"]
            v = " ".join(str(a) for a in ages)
            out.append(f"  logic: age facts -> {v}   (Prolog query)")
            notation = _avg(v)
        try:
            val = minipl.evaluate(notation)
        except ValueError as e:
            return out + [f"? {e}"]
        out.append(f"  understood as: SOLVE(array, {notation})")
        out.append(f"  = {minipl.render(val)}")
        return out

    def _logic(self, goal: str) -> list[str]:
        if ":-" in goal:                      # a rule: assert it, don't query it
            self.p.consult_text(goal + ".")
            return [f"  rule: {goal}"]
        try:
            answers = self.p.query(goal)
        except Exception as e:
            return [f"? {e}"]
        if not answers:
            return [f"  understood as: SOLVE(logic, {goal})", "  no solution found"]
        out = [f"  understood as: SOLVE(logic, {goal})"]
        seen = set()
        for a in answers[:5]:
            key = tuple(sorted(a.items()))
            if key in seen:
                continue
            seen.add(key)
            out.append("  " + "  ".join(f"{k} = {v}" for k, v in a.items()) if a else "  true")
        return out

    def _assert_person_fact(self, fact: str):
        """Assert age/older facts and keep person/1 consistent (no duplicates)."""
        m = re.fullmatch(r"age\(([a-z]\w*),\s*(-?\d+)\)", fact) \
            or re.fullmatch(r"older\(([a-z]\w*),\s*([a-z]\w*)\)", fact)
        if not m:
            return
        names = [g for g in m.groups() if re.fullmatch(r"[a-z]\w*", g)]
        have = {t[0] for t in self.p.facts("person", 1)}
        for n in names:
            if n not in have:
                self.p.assertz(f"person({n})")
        self.p.assertz(fact)

    # ---- adaptive vocabulary: ":teach <word> means <notation>"
    def teach(self, word: str, notation: str) -> list[str]:
        """Dry-run the notation on a probe vector before accepting it."""
        if not re.fullmatch(r"[a-z]\w*", (word or "").strip()):
            return ["? usage: :teach <word> means <notation with vector parameter v>"]
        notation = notation.strip().rstrip(".")
        params = sorted(set(re.findall(r"\b([a-z])\b", notation)))
        sub = notation
        for p in params:
            sub = re.sub(rf"\b{p}\b", "⍳5", sub)
        try:
            val = minipl.evaluate(sub)
        except (ValueError, ZeroDivisionError) as e:
            return [f"? rejected '{word}': the notation does not evaluate ({e}) - nothing was learned"]
        TAUGHT[word.strip()] = notation
        return [f"  learned: '{word}' means {notation}"
                + (f"   (parameter: {' '.join(params)})" if params else "")
                + f"   [dry run on v=⍳5 gave {minipl.render(val)}]"]
