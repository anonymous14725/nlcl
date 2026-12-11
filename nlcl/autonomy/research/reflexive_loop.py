"""Ring 4 — The Reflexive Feedback Loop (`reflexive_loop.py`).

The heart of true autonomy: when the invariance gates refuse a proposal the
system does not just give up, it DIAGNOSES itself and heals:

    G4 failed (utility: the grown rules still do not parse the sentence)
        -> the POS hypothesis was wrong.  Demote it, remember the failure,
           retry with the next hypothesis (Ring 1 regenerates the plan).
    G1 failed (anchor replay verdicts changed)
        -> the domain mapping was too aggressive or the properties invalid.
           Downgrade to parse-level growth (models untouched) and retry.
    G2 failed (held-out cosine/mse out of tolerance)
        -> the synthesized pairs hurt the token model.  Same downgrade.
    G3 failed (locked rules touched)
        -> abort: a locked rule may never be rewritten by growth.

After MAX_ATTEMPTS (3) failed diagnoses the word is marked a NEGATIVE
SAMPLE in meta_memory.json and future encounters skip research entirely —
the system knows what it cannot learn and stops trying.
"""
from __future__ import annotations

from .models import (ABORT, DOWNGRADE, RETRY, Diagnosis, GateReport, Outcome)


def diagnose_failure(report: GateReport, outcomes: list[Outcome],
                     attempts_left: int) -> Diagnosis:
    """Turn a gate failure into a self-healing decision."""
    gate = report.failed_gate
    uncommitted = [o.word for o in outcomes if o.prop is not None]
    if gate == "G3":
        return Diagnosis(action=ABORT, reason="G3: the growth would rewrite a "
                          "locked rule — never retried, never allowed",
                          failed_gate="G3", retry_words=[])
    if gate in ("G1", "G2"):
        detail = ("anchor replay verdicts changed" if gate == "G1"
                  else "held-out model integrity out of tolerance")
        return Diagnosis(
            action=DOWNGRADE if attempts_left > 0 else ABORT,
            reason=(f"{gate}: {detail} — domain mapping too aggressive; "
                    f"downgrading to parse-level growth"),
            failed_gate=gate,
            retry_words=uncommitted)
    # G4 (default: the utility gate is what usually fires)
    if attempts_left <= 0:
        return Diagnosis(action=ABORT, reason="G4 failed on every attempt — the "
                          "word is unlearnable for now", failed_gate=gate or "G4",
                          retry_words=[])
    return Diagnosis(
        action=RETRY,
        reason=(f"{report.failed_gate or 'G4'}: the learned rules still do not "
                f"parse the sentence — the POS hypothesis was probably wrong"),
        failed_gate=report.failed_gate or "G4",
        retry_words=uncommitted)
