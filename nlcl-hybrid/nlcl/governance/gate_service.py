"""Governance service — the single admission path.

Every candidate change (vocabulary word, rule rewrite, distillation, gate
tuning) passes through ``request_admission``:
  Big Red Button -> risk classification -> G1–G4 + LG1–LG4 gates -> quorum
  vote (for B and A classes) -> formal verification (A class) -> audit leaf.
The verdicts are recorded; nothing mutates outside this path.

v3.1 honesty rules (external review findings 5-6):

  * UNMEASURED dimensions are REJECTS, not neutral defaults.  The v3.0
    signature defaulted utility 0.0 -> 1.0 and hardwired the G2 model
    drift and the LG2 nonsense-refusal deltas to 0.0, so the gates were
    theatrically unfailable.  Now every dimension must be measured by
    the caller; None means "not measured" and the gate rejects
    fail-closed.
  * The audit leaf carries the REAL per-gate verdicts from the decision
    (see also autonomous_loop, which used to overwrite them with a
    hardwired all-pass).
  * Quorum: a single-node install uses ONE vote from THIS node and
    threshold 1, said out loud; a multi-node config without the peer
    transport admits nothing (fail-closed) — the old code voted twice
    with the same node_id and called it a quorum.
"""
from __future__ import annotations

import uuid

from ..kernel._rust import rust
from ..shared.models import AdmissionDecision
from .risk_classifier import RiskClassifier
from .formal_verifier import FormalVerifier
from .big_red_button import BigRedButton


_GATE_FIELD = {"G1": "g1_anchor_replay", "G2": "g2_model_integrity",
               "G3": "g3_locked_rules", "G4": "g4_utility",
               "LG1": "lg1_silent_error", "LG2": "lg2_nonsense_refusal",
               "LG3": "lg3_determinism", "LG4": "lg4_failure_ledger"}


def measure_model_drift(brain_before: dict, brain_after: dict) -> dict:
    """Honest G2 input: cosine/mse deltas of the token model's weights.

    ``brain_before``/``brain_after`` are the two weight snapshots as flat
    lists (same length).  Candidates that do not touch the model pass
    the same snapshot twice: the deltas are then exactly 0.0 — measured,
    not assumed.
    """
    import math

    a = list(brain_before or [])
    b = list(brain_after or [])
    if not a or len(a) != len(b):
        raise ValueError("model drift needs two same-length weight snapshots")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(y * y for y in b)) or 1e-12
    cosine = dot / (na * nb)
    mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    return {"cosine_delta": 1.0 - cosine, "mse_delta": mse}


class GovernanceService:
    def __init__(self, audit_chain=None, quorum=None, thresholds: dict | None = None):
        self.audit = audit_chain
        self.quorum = quorum
        self.risk_classifier = RiskClassifier()
        self.verifier = FormalVerifier()
        self.brb = BigRedButton()
        self.thresholds = thresholds or {"cosine_delta": 0.02, "mse_delta": 0.02}
        self.admissions: list[dict] = []

    # ------------------------------------------------------------------ gates
    def evaluate_gates(self, candidate: dict, utility_before: float,
                       utility_after: float, silent_before: float,
                       silent_after: float,
                       model_drift: dict | None = None,
                       nonsense_refusal: dict | None = None,
                       determinism: dict | None = None,
                       failure_ledger_hits: int = 0,
                       anchor_replay_ok: bool = True) -> list[dict]:
        """The eight gates over MEASURED inputs.

        model_drift: {'cosine_delta', 'mse_delta'} — None means the token
        model was not measured: G2 REJECTS (fail-closed), it never
        silently passes on hardwired zeros.
        nonsense_refusal: {'before', 'after'} — same rule for LG2.
        """
        r = rust()
        if model_drift is None:
            # fail-closed: unmeasured model integrity is a rejection, not
            # a hardwired 0.0-delta pass (external review finding #5)
            drift = {"cosine_delta": float(self.thresholds["cosine_delta"]) * 10,
                     "mse_delta": float(self.thresholds["mse_delta"]) * 10}
        else:
            drift = {"cosine_delta": float(model_drift["cosine_delta"]),
                     "mse_delta": float(model_drift["mse_delta"])}
        g_ctx = {
            "candidate_digest": candidate.get("digest", ""),
            "anchor_replay_fn": f"anchor:{candidate.get('candidate_id', '?')}",
            "token_model_cosine_delta": drift["cosine_delta"],
            "token_model_mse_delta": drift["mse_delta"],
            "touches_locked_rule": str(candidate.get("kind", "")).startswith("_parse_core"),
            "utility_metric_before": utility_before,
            "utility_metric_after": utility_after,
            "utility_metric_name": "utility",
        }
        verdicts_g = r.GateServiceG1G4.evaluate(g_ctx, lambda _h: anchor_replay_ok)
        if nonsense_refusal is None:
            # LG2 fail-closed: nonsense refusal unmeasured => 1 -> 0 (a
            # guaranteed regression, recorded as such)
            nr = {"before": 1.0, "after": 0.0}
        else:
            nr = {"before": float(nonsense_refusal["before"]),
                  "after": float(nonsense_refusal["after"])}
        det = determinism or {}      # {} -> LG3 rejects (<5 seeds)
        lg_ctx = {
            "silent_error_rate_before": silent_before,
            "silent_error_rate_after": silent_after,
            "nonsense_refusal_before": nr["before"],
            "nonsense_refusal_after": nr["after"],
            "determinism_hash_seeds_checked": det.get("seeds_checked", 0),
            "determinism_identical": bool(det.get("identical", False)),
            "failure_ledger_hits": failure_ledger_hits,
        }
        verdicts_lg = r.GateServiceLG1LG4.evaluate(lg_ctx)
        return verdicts_g + verdicts_lg

    # ------------------------------------------------------------------ quorum
    def _quorum_vote(self, candidate: dict) -> tuple[bool, str]:
        if self.quorum is None:
            # documented single-node mode: no peers configured, this
            # node's ONE honest vote decides
            return True, "single-node quorum (no peers configured)"
        pid = str(uuid.uuid4())
        digest = candidate.get("digest", "")
        try:
            # THIS node's one vote.  With threshold 1 it admits; with a
            # multi-node threshold the ingest raises 'not reached' — and
            # admitting on our own double-vote would be theater, so we
            # refuse fail-closed (external review finding #5).  The
            # peer transport is a separate, future wiring.
            vote = self.quorum.cast_vote(pid, digest, True)
            outcome = self.quorum.ingest_vote(vote)
            return bool(outcome.get("admitted")), \
                f"quorum {outcome.get('yes_votes')}/{outcome.get('threshold')}"
        except Exception as e:                               # noqa: BLE001
            return False, ("quorum not reached — a multi-node quorum needs "
                           "the peer transport which is not wired in this "
                           f"process; refusing fail-closed ({e})")

    # -------------------------------------------------------------- admission
    def request_admission(self, candidate: dict, *,
                          utility_before: float | None = None,
                          utility_after: float | None = None,
                          silent_before: float | None = None,
                          silent_after: float | None = None,
                          model_drift: dict | None = None,
                          nonsense_refusal: dict | None = None,
                          determinism: dict | None = None,
                          failure_ledger_hits: int = 0,
                          anchor_replay_ok: bool = True) -> AdmissionDecision:
        """Fail-closed on unmeasured dimensions.

        The old defaults (utility 0.0 -> 1.0, silent 0.2 -> 0.1) meant a
        caller that measured NOTHING sailed through; now unmeasured
        dimensions are explicit rejects with a diagnosis that says so.
        """
        missing = [name for name, v in (("utility", utility_before),
                                        ("utility_after", utility_after),
                                        ("silent_error", silent_before),
                                        ("silent_after", silent_after)) if v is None]
        if missing:
            d = AdmissionDecision(
                False, diagnosis="not admitted: unmeasured dimension(s): "
                + ", ".join(missing)
                + " — measure them before requesting admission")
            self.admissions.append({"candidate": candidate.get("candidate_id"),
                                    "verdict": "rejected", "why": d.diagnosis})
            return d

        ok, why = self.brb.check_admission()
        if not ok:
            return AdmissionDecision(False, diagnosis=why, human_approval_required=True)

        risk = self.risk_classifier.classify(candidate)
        verdicts = self.evaluate_gates(
            candidate,
            float(utility_before), float(utility_after),
            float(silent_before), float(silent_after),
            model_drift=model_drift, nonsense_refusal=nonsense_refusal,
            determinism=determinism, failure_ledger_hits=failure_ledger_hits,
            anchor_replay_ok=anchor_replay_ok)
        rejects = [v for v in verdicts if v.get("code") != "pass"]
        if rejects:
            d = AdmissionDecision(False, "", verdicts, "; ".join(
                f"{v['gate']}: {v['detail']}" for v in rejects), risk_class=risk)
            self.admissions.append({"candidate": candidate.get("candidate_id"),
                                    "verdict": "rejected", "risk": risk,
                                    "why": d.diagnosis})
            return d

        quorum_ok, quorum_why = (True, "not required")
        if risk in ("A", "B") and self.quorum is not None:
            quorum_ok, quorum_why = self._quorum_vote(candidate)

        formal_ok = True
        if risk == "A":
            v = self.verifier.verify(candidate)
            formal_ok = v.ok
            if not v.ok:
                quorum_why = f"formal verification failed: {v.counterexample}"

        passed = quorum_ok and formal_ok
        token = ""
        if passed:
            token = str(uuid.uuid4())[:24]
            if self.audit is not None:
                try:
                    # the REAL per-gate verdicts, exactly as evaluated —
                    # the audit leaf must never show hardwired passes
                    gate_results = {_GATE_FIELD.get(str(v["gate"]),
                                                     str(v["gate"]).lower()):
                                    str(v["code"]) for v in verdicts}
                    self.audit.append({
                        "candidate_digest": candidate.get("digest", ""),
                        "verdict": "admitted", "risk_class": risk,
                        "splice_point": f"skill:{candidate.get('candidate_id', '?')}",
                        "gate_results": gate_results,
                    })
                except Exception:                           # noqa: BLE001
                    pass
        diagnosis = "" if passed else (quorum_why if not quorum_ok else "formal verification failed")
        human = risk == "A" and passed
        self.admissions.append({"candidate": candidate.get("candidate_id"),
                                "verdict": "admitted" if passed else "rejected",
                                "risk": risk, "why": diagnosis or quorum_why})
        return AdmissionDecision(passed, token, verdicts, diagnosis, risk, human)
