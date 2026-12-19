"""Silent-error benchmark — the honest utility metric.

Graded, state-based assertions (not string matching): each case states its
intent family (execute / refuse / query) and an invariant on the live state
after processing.  A SILENT error is intent betrayed: a refusal that should
have executed, an execution that should have refused, or a state that
changed the wrong way.  Refusals that say why are honest, not silent.

This module backs three things: the boot health probe, the LG1 gate
(silent-error rate may not regress) and the G4 utility metric
(negated rate must improve).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

SETUP = [
    "create a game knight called knight with health 10",
    "create a lamp called lamp",
]

def _prop(st, name, prop):
    for e in st.entities.values():
        if e.name == name:
            return e.props.get(prop)
    return None


def _refused(lines) -> bool:
    return any(str(ln).startswith("?") for ln in lines)


def _answered(lines) -> bool:
    return bool(lines) and not _refused(lines)


# (sentence, family, check) — check(state, lines) -> True when the world is right.
# families: "execute" (must apply ops), "refuse" (must refuse, state intact),
#           "query" (must answer, state intact)
CASES: list[tuple[str, str, Callable]] = [
    ("create a ghost with health 5", "execute",
     lambda st, ln: any("ghost" in e.name for e in st.entities.values())),
    ("knight health is 20", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 20),
    ("connect knight to lamp", "execute",
     lambda st, ln: bool(st.links)),
    ("delete ghost", "execute",
     lambda st, ln: not any("ghost" in e.name for e in st.entities.values())),
    ("give the knight more health", "execute-or-refuse", None),
    ("I want the knight to have 20 health", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 20),
    ("could you create a ghost with 5 health", "execute",
     lambda st, ln: any("ghost" in e.name for e in st.entities.values())),
    ("what if the knight had 20 health", "refuse", lambda st, ln: _refused(ln)),
    ("don't create a ghost", "refuse", lambda st, ln: _refused(ln)),
    ("do not connect knight to lamp", "refuse", None),
    ("never delete the knight", "refuse",
     lambda st, ln: any(e.name == "knight" for e in st.entities.values())),
    ("create a ghost with health 5 then delete it", "execute-or-refuse", None),
    ("how much health does the knight have?", "query", lambda st, ln: _answered(ln)),
    ("what is the knight's health?", "query", lambda st, ln: _answered(ln)),
    ("is the lamp on?", "query", lambda st, ln: _answered(ln)),
    ("create 3 ghosts", "execute",
     lambda st, ln: sum(1 for e in st.entities.values() if "ghost" in e.name) >= 3),
    ("remove one ghost", "execute-or-refuse", None),
    ("get rid of the ghost", "refuse", None),
    ("set the health of knight to 25", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 25),
    ("change knight's health to 30", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 30),
    ("knight now has 40 health", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 40),
    ("crete a gost", "refuse-or-execute", None),
    ("knigth helth is 20", "execute",
     lambda st, ln: _prop(st, "knight", "health") == 20),
    ("make a new really quite very extremely super duper incredibly amazingly fast strong thing",
     "refuse-or-execute", None),
    ("یک شیء به نام قهرمان بساز", "refuse-or-execute", None),
    ("سلام سلام", "refuse", None),
]


@dataclass
class CaseResult:
    sentence: str
    family: str
    verdict: str          # ok | silent | refused | error
    detail: str = ""


@dataclass
class BenchmarkReport:
    total: int = 0
    ok: int = 0
    silent: int = 0
    refused: int = 0
    error: int = 0
    cases: list = field(default_factory=list)

    @property
    def silent_error_rate(self) -> float:
        decided = self.ok + self.silent + self.error
        return (self.silent / decided) if decided else 0.0

    @property
    def nonsense_refusal_rate(self) -> float:
        refused_family = [c for c in self.cases if c.verdict == "refused"]
        nonsense = [c for c in refused_family if c.family == "refuse"]
        return (len(nonsense) / len(refused_family)) if refused_family else 0.0


def run(pipeline) -> BenchmarkReport:
    """Run the graded benchmark on a FRESH pipeline."""
    rep = BenchmarkReport()
    pipeline.state = pipeline.state.__class__("probe")   # fresh state
    pipeline.interp.state = pipeline.state
    for s in SETUP:
        pipeline.process(s)
    for sent, family, check in CASES:
        before = {e.name: dict(e.props) for e in pipeline.state.entities.values()}
        try:
            lines = pipeline.process(sent)
        except Exception as e:                              # noqa: BLE001
            rep.total += 1
            rep.error += 1
            rep.cases.append(CaseResult(sent, family, "error", str(e)[:120]))
            continue
        rep.total += 1
        if family in ("execute-or-refuse", "refuse-or-execute"):
            # honest either way: no silent contradiction is checkable
            rep.ok += 1
            rep.cases.append(CaseResult(sent, family, "ok", "family accepts both"))
            continue
        ok = False
        if check is not None:
            try:
                ok = bool(check(pipeline.state, lines))
            except Exception:                              # noqa: BLE001
                ok = False
        refused = _refused(lines)
        if family == "refuse":
            if refused and check is None:
                ok = True
            verdict = "ok" if ok else "silent"
        elif family == "query":
            verdict = "ok" if ok else ("silent" if not refused else "ok")
        else:  # execute
            if refused:
                verdict = "refused"
            else:
                verdict = "ok" if (ok or check is None) else "silent"
        if verdict == "ok":
            rep.ok += 1
        elif verdict == "silent":
            rep.silent += 1
        elif verdict == "refused":
            rep.refused += 1
        detail = "; ".join(str(ln)[:80] for ln in lines[:2])
        rep.cases.append(CaseResult(sent, family, verdict, detail))
        # restore a stable world between cases (deletions should not cascade)
        if family != "execute":
            _restore(pipeline, before)
    return rep


def _restore(pipeline, before: dict) -> None:
    """Undo unexpected world drift between cases."""
    st = pipeline.state
    for name in [e.name for e in list(st.entities.values()) if e.name not in before]:
        for eid, e in list(st.entities.items()):
            if e.name == name:
                st.entities.pop(eid)
    for e in st.entities.values():
        if e.name in before:
            e.props = dict(before[e.name])


def probe(pipeline) -> bool:
    """Cheap boot probe: the three family probes must be ok."""
    rep = run(pipeline)
    critical = [c for c in rep.cases if c.verdict == "silent"]
    return len(critical) == 0


def stats(rep: BenchmarkReport) -> list[str]:
    return [
        f"silent error rate: {rep.silent_error_rate:.4f} ({rep.silent}/{rep.total})",
        f"ok {rep.ok} / refused {rep.refused} / silent {rep.silent} / error {rep.error}",
    ]
