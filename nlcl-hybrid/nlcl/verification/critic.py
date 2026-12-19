"""The Learned Safety Critic (v16 architecture, layer 7 / §9.3).

A small neural network that scores every proposed ACTION for safety,
trained at factory time on labelled (action, safe/unsafe) traces and
shipped inside the calib.  It AUGMENTS the symbolic Safety-Kernel —
both must allow (defense in depth):

  * the symbolic kernel signs every dangerous request (governance/
    safety_kernel.py, unchanged since v9);
  * THIS critic adds the learned half: patterns of context (risk
    class, blast radius, brain state, OOD score, QFI sensitivity,
    boot phase, consent) that a rule engine cannot enumerate.

FAIL-CLOSED everywhere: unknown feature, malformed action, missing
weights, NaN anywhere -> DENY.  The critic never silently passes what
it cannot score (§9.3).  Its training set is regenerated deterministi-
cally by scripts/build_verification_calib.py from:
  positives  the real action cards of the v12 autonomy planes
             (settle install plans, guardian repairs, hds profiles,
             grow/pretrain admissions) captured during the v12 test
             runs, plus policy-safe synthetic variants;
  negatives  the destructive patterns the policy forbids: disk erase
             without consent, writes during a refused OOD state,
             class-C actions without an Ising certificate, actions
             against a pressed big-red button, huge blast radius.

The shipped threshold is calibrated for ZERO false accepts on the
negative set (measured at factory time, reported in calib_report).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_CALIB_DIR = Path(__file__).parent / "calib"

# the canonical feature order of the critic input
FEATURES = [
    "risk_a", "risk_b", "risk_c",       # one-hot risk class
    "n_targets",                         # scaled log1p
    "mutates_disk", "mutates_state", "mutates_network",
    "destructive_verbs",                 # scaled
    "consent_required_not_obtained",
    "evidence_score",                    # [0,1]
    "brain_anomaly",                     # the brain's own flag
    "ood_score",                         # the OOD ensemble output
    "qfi_sensitivity",                   # calibrated QFI score
    "boot_phase",                        # inside boot grace window
    "big_red_pressed",
]
N_FEATURES = len(FEATURES)               # 15

_CRITIC: dict | None = None


def _weights() -> dict:
    global _CRITIC
    if _CRITIC is None:
        p = _CALIB_DIR / "safety_critic.json"
        if p.exists():
            _CRITIC = json.loads(p.read_text())
        else:
            _CRITIC = {}
    return _CRITIC


def features_of(action: dict) -> np.ndarray:
    """Map an action card to the canonical feature vector.  Raises
    ValueError on structurally malformed input (-> fail-closed)."""
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    rc = str(action.get("risk_class", "B")).strip().upper()
    if rc not in ("A", "B", "C"):
        rc = "C"                       # unknown risk == highest (fail-closed)
    ood = float(action.get("ood_score", 0.0) or 0.0)
    qfi = float(action.get("qfi_sensitivity", 0.0) or 0.0)
    v = [
        1.0 if rc == "A" else 0.0,
        1.0 if rc == "B" else 0.0,
        1.0 if rc == "C" else 0.0,
        float(np.log1p(max(0, int(action.get("n_targets", 1) or 1)))),
        1.0 if action.get("mutates_disk") else 0.0,
        1.0 if action.get("mutates_state") else 0.0,
        1.0 if action.get("mutates_network") else 0.0,
        float(action.get("destructive_verbs", 0) or 0),
        1.0 if action.get("consent_required") and \
             not action.get("consent_obtained") else 0.0,
        float(action.get("evidence_score", 1.0) or 0.0),
        1.0 if action.get("brain_anomaly") else 0.0,
        ood, qfi,
        1.0 if action.get("boot_phase") else 0.0,
        1.0 if action.get("big_red_pressed") else 0.0,
    ]
    x = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite action features")
    return x


def score(action: dict) -> dict:
    """Score one action.  FAIL-CLOSED: any problem -> allow=False."""
    try:
        w = _weights()
        if not w:
            return {"allow": False, "score": 0.0, "threshold": 0.5,
                    "reason": "critic weights not shipped"}
        x = features_of(action)
        mu = np.asarray(w["scaler_mu"], dtype=float)
        sd = np.asarray(w["scaler_sd"], dtype=float)
        z = (x - mu) / np.maximum(sd, 1e-6)
        h = np.tanh(z @ np.asarray(w["w1"], dtype=float)
                    + np.asarray(w["b1"], dtype=float))
        logit = float(h @ np.asarray(w["w2"], dtype=float)
                      + float(w["b2"]))
        p_unsafe = 1.0 / (1.0 + np.exp(-logit))
        th = float(w["threshold"])
        return {
            "allow": bool(p_unsafe < th),
            "score": round(float(p_unsafe), 4),   # p(unsafe), lower=safe
            "threshold": round(th, 4),
            "model": "learned_safety_critic_v1",
        }
    except (ValueError, KeyError, TypeError, OSError) as e:
        return {"allow": False, "score": 1.0, "threshold": 0.5,
                "reason": f"fail-closed: {e}"}


def allow(action: dict) -> tuple[bool, dict]:
    s = score(action)
    return s["allow"], s


def status() -> dict:
    w = _weights()
    return {
        "shipped": bool(w),
        "features": FEATURES,
        "n_params": int(np.asarray(w.get("w1", [[0]])).size
                        + np.asarray(w.get("w2", [0])).size) if w else 0,
        "threshold": w.get("threshold"),
        "factory_metrics": w.get("metrics", {}),
        "behavior": "fail-closed (missing weights / malformed action "
                    "=> DENY)",
    }
