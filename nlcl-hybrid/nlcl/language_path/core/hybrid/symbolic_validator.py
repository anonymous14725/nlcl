"""The Symbolic Validator (v5.3): LLM output is validated, never trusted.

Four ordered stages, each producing structured diagnostics for the bounded
repair loop:

  1. json          the reply is a JSON object with ops[] and/or a typed refusal
  2. operation     every op constructs through ``Op.from_dict`` (known action,
                   arity, typed props, valid behaviour expressions)
  3. vocabulary    the Vocabulary Lock: kinds, domains, properties, protocols
  4. reference     every referenced entity exists in the live state or is
                   created earlier in the same IR

Stage failures are repairable (one attempt).  A refusal is *valid* output: the
translator honestly saying "I cannot express this with the locked vocabulary"
or "this is negated / hypothetical" — refusals pass validation unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..ir import Op, SystemState
from .vocabulary_lock import VocabularyLock


@dataclass
class ValidationReport:
    ok: bool = True
    is_refusal: bool = False
    refusal: dict | None = None
    ops: list[Op] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    stage: str = ""

    def diagnostics(self) -> list[dict]:
        return self.errors


def validate(translation, lock: VocabularyLock, state: SystemState) -> ValidationReport:
    """Validate a translator reply (LLMTranslation-like: .data / .error / .ops)."""
    rep = ValidationReport()
    if translation is None:
        rep.ok, rep.stage = False, "json"
        rep.errors = [{"step": "json", "error": "no translation"}]
        return rep
    if translation.error and not translation.data:
        rep.ok, rep.stage = False, "json"
        rep.errors = [{"step": "json", "error": translation.error}]
        return rep

    data = translation.data
    if not isinstance(data.get("ops", []), list):
        rep.ok, rep.stage = False, "json"
        rep.errors = [{"step": "json", "error": "'ops' must be a list"}]
        return rep
    if data.get("refusal") is not None and data["refusal"].get("type") not in \
            ("negated_command", "hypothetical", "unsupported"):
        rep.ok, rep.stage = False, "json"
        rep.errors = [{"step": "json",
                       "error": f"unknown refusal type {data['refusal'].get('type')!r}"}]
        return rep
    if not data.get("ops") and data.get("refusal"):
        rep.is_refusal = True
        rep.refusal = data["refusal"]
        rep.stage = "refusal"
        return rep

    # ---- stage 2: operation construction (Op.from_dict raises on bad shape)
    ops: list[Op] = []
    for i, d in enumerate(data.get("ops", [])):
        try:
            ops.append(Op.from_dict(d))
        except (ValueError, TypeError) as e:
            rep.errors.append({"step": "operation_validation", "error": f"op[{i}]: {e}"})
    if rep.errors:
        rep.ok, rep.stage = False, "operation"
        return rep
    rep.ops = ops

    # ---- stage 3+4: vocabulary lock (includes reference resolution)
    lock_errors = lock.check_ops(ops)
    if lock_errors:
        rep.ok, rep.stage = False, "vocabulary"
        rep.errors = lock_errors
        return rep

    # ---- stage 4b: reference resolution against the live state, in IR order
    defined = {e.name.lower() for e in state.entities.values()}
    defined |= {e.kind.lower() for e in state.entities.values()}
    for i, op in enumerate(ops):
        if op.action == "CREATE" and op.name:
            defined.add(str(op.name).lower())
        elif op.action == "CREATE" and op.kind:
            defined.add(str(op.kind).lower())
        for ref in (op.target, op.dst):
            r = (ref or "").lower().strip()
            if ref and r not in defined and r not in ("it", "this", "that", "them"):
                rep.errors.append({"step": "reference_resolution",
                                   "error": f"op[{i}] {op.action}: '{ref}' is not defined "
                                            f"in the state or earlier in this IR"})
    if rep.errors:
        rep.ok, rep.stage = False, "reference"
        return rep

    rep.stage = "ops"
    return rep
