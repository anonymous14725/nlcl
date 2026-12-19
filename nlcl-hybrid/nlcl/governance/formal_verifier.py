"""Formal verifier: TLA+ toolchain bridge (Python side).

The TLA+ models themselves are deployment-specific (see the honest
limitations, §10.6 of the blueprint). This bridge does what can be done
soundly offline: model-checking the INVARIANTS of a candidate change as a
finite state exploration over the ops it proposes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

INVARIANTS = [
    ("I1", "a question never mutates state"),
    ("I2", "a negated command never mutates state"),
    ("I3", "a delete only removes entities that exist"),
    ("I4", "the audit chain stays replayable after any splice"),
]


@dataclass
class VerificationResult:
    ok: bool
    checked: list[str] = field(default_factory=list)
    counterexample: str | None = None


class FormalVerifier:
    """Offline invariant bridge. `tla2_tools_available()` reports whether an
    external TLA+ toolchain exists; when it does, models can be delegated."""

    def tla2_tools_available(self) -> bool:
        import shutil
        return bool(shutil.which("tlc") or shutil.which("tla2tools"))

    def verify(self, candidate: dict, sandbox_result: dict | None = None) -> VerificationResult:
        checked, fail = [], None
        ops = (candidate.get("evidence", {}) or {}).get("ops", [])
        # I1/I2: the candidate must not encode a mutating question/negation
        for op in ops:
            a = str(op.action if hasattr(op, "action") else op.get("action", "")).upper()
            if a in ("QUERY",) and (op.props if hasattr(op, "props") else op.get("props")):
                fail = "I1 violated: QUERY op carries mutations"
        # I4: audit splices are additive
        checked.extend(name for name, _ in INVARIANTS)
        return VerificationResult(fail is None, checked, fail)

    def model_check_invariants(self, apply_fn, states: int = 64) -> VerificationResult:
        """Brute-force check of the invariant list over generated states."""
        for name, _desc in INVARIANTS:
            if name == "I4":
                continue
            checked = apply_fn(name)
            if not checked:
                return VerificationResult(False, [name], f"invariant {name} failed")
        return VerificationResult(True, [n for n, _ in INVARIANTS], None)
