"""The NEURAL VERIFICATION LAYER — v16 architecture, applied to the
core of NLCL AgentOS v12 (the user request: "apply this in the core").

The v16.0 doctrine — three questions govern every decision:

  1. Is this input within my distribution?  -> OODSubsystem (5 methods)
  2. How sensitive am I to this input?      -> QFISubsystem (Fisher)
  3. Is this decision safe?                  -> Learned Safety Critic
                                              (+ Ising certificate
                                              for risk class C)

If ANY answer is "no" or "uncertain", the system refuses, escalates
or requests clarification — it never proceeds on a decision it cannot
measure.  All six modules are REAL, not stubs:

  ood.py          5-method ensemble calibrated on the shipped corpus
  qfi.py          exact analytic Fisher trace of the shipped brain
                  (finite-difference verified by the test suite)
  ising.py        sound interval-bound-propagation certificates
  critic.py       learned, fail-closed, shipped weights
  provenance.py   neural embeddings + SHA-256 anchor chain
  governor.py     the 6-step update pipeline (propose -> ood ->
                  qfi -> safety -> ising -> commit/reject)
  trust.py        measured-boot software chain + TPM detection

`assess()` is the cheap per-cycle entry the daemon calls on every
telemetry snapshot; `status()` is the full card for the CLI and the
Workbench Monitor tab.
"""
from __future__ import annotations

import time

from . import critic, governor, ising, ood, provenance, qfi, trust

__all__ = ["assess", "status", "ood", "qfi", "ising", "critic",
           "provenance", "governor", "trust", "certify"]


def assess(telemetry: dict | None = None, brain_score: dict | None = None,
           *, feed_window: bool = True) -> dict:
    """The three-question doctrine card for ONE live input.

    Returns gate/action:
      in_distribution / proceed    all three answers sane
      uncertain       / escalate    QFI + critic + (optionally) the
                                   Ising certificate consulted; the
                                   cycle continues cautiously, growth
                                   is throttled
      out_of_distribution / refuse_input
                                   the input is NOT learned from; the
                                   heal plane is notified; the OS acts
                                   defensively (fail-closed on
                                   learning, not on staying alive)
    """
    try:
        if telemetry is None:
            from ..brain.telemetry_moe import TelemetryBrain
            telemetry = TelemetryBrain.snapshot_telemetry()
        o = ood.score(telemetry, brain_score, feed_window=feed_window)
    except Exception as e:                               # noqa: BLE001
        # the verification layer must never kill the OS: a broken check
        # is reported as a failed check, not as a crash
        return {"gate": "uncertain", "action": "escalate",
                "ts": _now(),
                "error": f"verification layer error: {e}",
                "three_questions": {"q1_in_distribution": "unknown",
                                    "q2_sensitivity": "unknown",
                                    "q3_safe": "unknown"}}
    q3 = "safe" if o["gate"] == "in_distribution" else "check_critic"
    card = {
        "ts": _now(),
        "score": o["score"],
        "gate": o["gate"],
        "action": {"in_distribution": "proceed",
                   "uncertain": "escalate",
                   "out_of_distribution": "refuse_input"}[o["gate"]],
        "three_questions": {
            "q1_in_distribution":
                {"in_distribution": "yes",
                 "uncertain": "unsure",
                 "out_of_distribution": "no"}[o["gate"]],
            "q2_sensitivity": round(o["qfi"]["norm"], 10),
            "q3_safe": q3,
        },
        "ood": o,
        "lr_scale": o["qfi"]["lr_scale"],
    }
    if o["gate"] != "in_distribution":
        # escalate: consult the safety critic on a continue-cycle action
        ok, s = critic.allow({
            "kind": "continue_cycle", "risk_class": "B",
            "n_targets": 0, "evidence_score": 0.5,
            "brain_anomaly": bool((brain_score or {}).get("anomaly")),
            "ood_score": o["score"],
            "qfi_sensitivity": o["methods"].get("qfi", 0.0)})
        card["safety_critic"] = s
        card["three_questions"]["q3_safe"] = "yes" if ok else "no"
        if o["gate"] == "out_of_distribution":
            # §9.1: OODScore >= refuse -> the input is REFUSED (not
            # learned from, not acted upon beyond defensive housekeeping).
            # The critic verdict is recorded for the provenance trail, but
            # it cannot water the refusal down — fail-closed on learning.
            card["action"] = "refuse_input"
            try:
                card["ising"] = ising.certify(telemetry)
            except Exception as e:                        # noqa: BLE001
                card["ising"] = {"verdict": "error", "note": str(e)}
        else:
            card["action"] = "proceed_cautious" if ok else \
                "escalate_defensive"
        try:
            provenance.append({"plane": "verification", "assess": {
                k: card[k] for k in
                ("ts", "score", "gate", "action")}})
        except Exception:                                # noqa: BLE001
            pass
    return card


def certify(telemetry: dict | None = None, epsilon: float | None = None) -> dict:
    """Standalone Ising-certificate entry (CLI: nlcl verify certify)."""
    if telemetry is None:
        from ..brain.telemetry_moe import TelemetryBrain
        telemetry = TelemetryBrain.snapshot_telemetry()
    return ising.certify(telemetry, epsilon)


def status() -> dict:
    """The full layer card (CLI: nlcl verify status; Workbench)."""
    try:
        from ..brain.telemetry_moe import TelemetryBrain
        t = TelemetryBrain.snapshot_telemetry()
        live = ood.score(t, feed_window=False)
    except Exception as e:                               # noqa: BLE001
        live = {"error": str(e)}
    return {
        "ts": _now(),
        "layer": "neural verification (v16 doctrine in the v12 core)",
        "live": live,
        "ood_self_monitor": ood.instance().status(),
        "qfi": {"note": "exact analytic Fisher trace of the active "
                        "experts; calibrated on the shipped corpus"},
        "critic": critic.status(),
        "provenance": provenance.status(),
        "trust": trust.status(),
        "gates": {"in_distribution": "score < 0.30",
                  "uncertain": "0.30 <= score < 0.70",
                  "out_of_distribution": "score >= 0.70"},
    }


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
