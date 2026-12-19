"""The Neural Update Governor (v16 architecture, layer 6 / §8.4).

EVERY update the OS applies to itself — a brain fine-tune admission, a
pre-train refresh, the settle install, a guardian hard-repair — walks
the same six-step pipeline before it is committed:

    1. PROPOSE    the caller describes the update (kind, risk class,
                  what it mutates, its evidence)
    2. OOD-CHECK  is the CURRENT input distribution sane? (the OOD
                  ensemble; refuse => the governor blocks updates that
                  would learn from out-of-distribution state)
    3. QFI-CHECK  how sensitive is the brain at this input?  the
                  proposed update's learning-rate scale shrinks with
                  QFI (high sensitivity -> careful, §8.2)
    4. SAFETY     the Learned Safety Critic scores the ACTION itself
                  (fail-closed)
    5. ISING      risk class C only: the interval verifier must
                  CERTIFY the current decision robust within epsilon;
                  an unverified fragile decision blocks the update
    6. COMMIT / REJECT — every verdict (either way) is appended to the
                  provenance anchor chain with the PRECISE reason list,
                  so a rejected update is never a mystery: the card
                  tells the user exactly WHICH check failed and WHY
                  (the v12 requirement: "if it truly cannot, it
                  explains the precise cause").

If the governor itself errors, it returns allow=False with the error
as the reason — the autonomy keeps running, it simply refuses to
update itself through a broken governor (fail-closed, never fail-open).
"""
from __future__ import annotations

import time

from . import critic as _critic
from . import ising as _ising
from . import ood as _ood
from . import provenance as _prov
from . import qfi as _qfi


def evaluate(proposal: dict) -> dict:
    """One governor pass.  `proposal`:

      kind             str  "brain_grow" | "brain_pretrain" | "settle_install"
                           | "guardian_repair" | "self_build" | ...
      risk_class       "A" | "B" | "C"  (C = needs the formal check)
      mutates_disk / mutates_state / mutates_network   bool
      n_targets        int
      consent_required / consent_obtained  bool
      evidence_score   float [0,1]
      destructive_verbs int
      telemetry        optional live snapshot (defaults: live /proc read)
      big_red_pressed / boot_phase  optional context flags
    """
    reasons: list[str] = []
    checks: dict[str, dict] = {}
    prop = dict(proposal or {})
    kind = str(prop.get("kind", "unknown"))

    # -- 2. OOD-CHECK ----------------------------------------------------
    telemetry = prop.get("telemetry")
    try:
        if telemetry is None:
            from ..brain.telemetry_moe import TelemetryBrain
            telemetry = TelemetryBrain.snapshot_telemetry()
        ood_card = _ood.score(telemetry, feed_window=True)
    except Exception as e:                               # noqa: BLE001
        checks["ood"] = {"error": str(e)}
        reasons.append(f"OOD check errored: {e}")
        ood_card = {"gate": "out_of_distribution", "score": 1.0}
    checks["ood"] = {k: ood_card.get(k) for k in ("score", "gate")}
    if ood_card.get("gate") == "out_of_distribution":
        reasons.append(
            f"input is out-of-distribution (OODScore="
            f"{ood_card.get('score')}); learning from it is blocked — "
            "the environment is in a state the brain has never seen")

    # -- 3. QFI-CHECK ------------------------------------------------------
    qfi_card = ood_card.get("qfi") or {}
    checks["qfi"] = {"qfi_norm": qfi_card.get("norm"),
                     "lr_scale": qfi_card.get("lr_scale"),
                     "n_params_active": qfi_card.get("n_params_active")}

    # -- 4. SAFETY (the learned critic) ------------------------------------
    action = dict(prop)
    action.pop("telemetry", None)
    action["ood_score"] = float(ood_card.get("score", 0.0) or 0.0)
    action["qfi_sensitivity"] = float(
        ood_card.get("methods", {}).get("qfi", 0.0) or 0.0)
    ok, s_card = _critic.allow(action)
    checks["safety"] = s_card
    if not ok:
        reasons.append(
            f"the learned safety critic denied the action "
            f"(p(unsafe)={s_card.get('score')} >= "
            f"{s_card.get('threshold')})"
            + (f": {s_card['reason']}" if s_card.get("reason") else ""))

    # -- 5. ISING (risk class C only) ---------------------------------------
    risk = str(prop.get("risk_class", "B")).upper()
    if risk == "C":
        try:
            cert = _ising.certify(telemetry)
        except Exception as e:                           # noqa: BLE001
            cert = {"certified": False, "verdict": "error", "note": str(e)}
        checks["ising"] = {k: cert.get(k) for k in
                          ("verdict", "certified", "epsilon", "rmse_lo",
                           "rmse_hi", "note")}
        if not cert.get("certified"):
            reasons.append(
                f"risk class C requires the formal certificate and the "
                f"interval verifier could not issue one "
                f"(verdict={cert.get('verdict')}"
                + (f", {cert.get('note')}" if cert.get("note") else "")
                + "); the decision boundary is fragile at this input")

    # -- 6. COMMIT / REJECT --------------------------------------------------
    decision = "commit" if not reasons else "reject"
    lr_scale = float(qfi_card.get("lr_scale", 1.0) or 0.0)
    if decision == "commit" and ood_card.get("gate") == "uncertain":
        decision = "commit_cautious"      # allowed, but steps scaled down

    card = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision": decision,
        "kind": kind,
        "risk_class": risk,
        "reasons": reasons,
        "checks": checks,
        "lr_scale": lr_scale,
        "allow": decision.startswith("commit"),
    }
    try:
        _prov.append({"plane": "governor", "governor": card})
    except Exception:                                    # noqa: BLE001
        pass
    return card


def grow_admission(live_samples: int, min_samples: int,
                   base_lr: float, telemetry: dict | None = None,
                   proposal: dict | None = None) -> dict:
    """The specific governor question for in-OS brain growth: may the
    brain fine-tune on the freshest live telemetry now, and at which
    learning rate?  (QFI-adaptive + OOD-gated — §8.2/§8.3 wired to the
    real grow() call in the daemon.)"""
    prop = dict(proposal or {})
    prop.update({"kind": prop.get("kind", "brain_grow"),
                 "risk_class": prop.get("risk_class", "B"),
                 "mutates_state": True, "n_targets": 1,
                 "evidence_score": min(1.0, live_samples / max(1,
                                                                min_samples))})
    card = evaluate(prop)
    card["effective_lr"] = float(base_lr * card["lr_scale"]) \
        if card["allow"] else 0.0
    return card
