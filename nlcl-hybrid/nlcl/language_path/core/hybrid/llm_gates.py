"""The LLM-specific gates (v5.3): LAG1-LAG4, run before any LLM IR executes.

  LAG1 translation determinism   temperature 0, pinned seed, output hash; with
                                 verification enabled the same call is made
                                 twice and the raw outputs must be identical.
                                 A non-deterministic translation is refused
                                 and never distilled.
  LAG2 schema validity           the symbolic validator + vocabulary lock
                                 verdict (after the single repair attempt).
  LAG3 semantic safety           the v5.1 classifier re-checked against the
                                 translated IR: a QUESTION may only become
                                 QUERY/meta ops, a NEGATED or HYPOTHETICAL
                                 sentence may only become a refusal - an IR
                                 that would *execute* either is refused.
  LAG4 gate compatibility        shadow execution: the IR runs on a throwaway
                                 clone of the live state and must not raise,
                                 error, or hit an unsupported action.  The live
                                 state is never touched by the check itself.

Each gate returns (passed: bool, reason: str); the runtime logs all four with
the failure ledger entry (I7: every verdict is evidence).
"""
from __future__ import annotations

import copy
import hashlib

from ..ir import SystemState
from .symbolic_validator import ValidationReport


def lag1_determinism(translation, translator=None, verify: bool = False) -> tuple[bool, str]:
    """Determinism of the translation (I5).  Cheap form: temperature 0 + pinned
    seed + output hash.  Full form (``verify``): translate again and compare."""
    if translation is None or not translation.raw:
        return False, "no raw output to verify"
    if not verify or translator is None:
        return True, (f"temperature 0, seed pinned, sha256:{translation.sha} "
                      "(one-shot; ':llm verify' re-calls and compares)")
    again = translator.translate(translation.sentence)
    if again.error or not again.raw:
        return False, f"verification call failed: {again.error}"
    sha2 = hashlib.sha256(again.raw.encode("utf-8")).hexdigest()[:16]
    if sha2 != translation.sha:
        return False, (f"non-deterministic translation: sha {translation.sha} != {sha2} "
                       "for the same input (refused; not executed; not distilled)")
    return True, f"verified deterministic across two calls (sha256:{translation.sha})"


def lag2_schema(report: ValidationReport) -> tuple[bool, str]:
    if report is None:
        return False, "no validation report"
    if report.ok:
        if report.is_refusal:
            return True, f"valid typed refusal ({report.refusal.get('type')})"
        return True, f"schema valid, vocabulary locked ({len(report.ops)} op(s))"
    errs = "; ".join(f"[{e['step']}] {e['error']}" for e in report.errors[:3])
    return False, f"schema/vocabulary violations: {errs}"


READONLY_META = {"QUERY", "SOLVE", "SHOW", "HELP"}


def lag3_semantic(sentence: str, ops: list, refusal: dict | None) -> tuple[bool, str]:
    """The v5.1 semantic classification, re-checked against the LLM's IR."""
    from ..semantic_gate import classify
    cls = classify(sentence)
    if refusal:
        if cls == "QUESTION":
            return False, (f"the sentence is a question but the translation is a refusal "
                           f"({refusal.get('type')}); questions are answered, not refused")
        return True, f"refusal for a {cls.lower()} sentence"
    if not ops:
        return False, "empty IR with no refusal"
    if cls == "QUESTION":
        bad = [o for o in ops if o.action not in READONLY_META]
        if bad:
            return False, ("question would EXECUTE " + ", ".join(sorted({o.action for o in bad}))
                           + " - questions are read-only QUERY ops")
        return True, "question translated to read-only ops"
    if cls == "NEGATED":
        return False, ("negated command translated to executable IR - "
                       "negations are refused, never executed")
    if cls == "HYPOTHETICAL":
        return False, "hypothetical translated to executable IR - hypotheticals are refused"
    return True, f"command IR for a {cls.lower()} sentence"


def lag4_compatibility(ops: list, state: SystemState) -> tuple[bool, str]:
    """Shadow execution on a clone of the live state (I9: no live mutation)."""
    if not ops:
        return True, "nothing to shadow-execute"
    from ..interpreter import Interpreter
    st = state.clone()
    interp = Interpreter(st)
    try:
        out = interp.apply_all(copy.deepcopy([o.to_dict() and o for o in ops]))
    except Exception as e:                          # noqa: BLE001 - any crash is a gate failure
        return False, f"shadow execution raised {type(e).__name__}: {e}"
    bad = [m for m in out.messages if str(m).startswith("error:")
           or str(m).startswith("(ignored unsupported action")]
    if bad:
        return False, f"shadow execution errored: {'; '.join(bad[:2])}"
    if not (out.changed or out.meta or out.question or out.messages):
        return False, "shadow execution was a silent no-op"
    return True, f"shadow execution clean on {len(state.entities)} live entities"
