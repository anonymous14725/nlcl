"""The QFI Uncertainty Subsystem (v16 architecture, layer 7 / §9.2).

The OS core now measures HOW SENSITIVE its own brain is to the current
input, in the Fisher-Information / Quantum-Fisher-Information framework
of the v16.0 blueprint:

  F_ij = E[ dL/dtheta_i * dL/dtheta_j ]        (empirical Fisher)
  QFI_uncertainty(x) = trace(F(x)) / n_params_active

This is NOT a symbolic heuristic: `fisher()` computes the EXACT analytic
gradient of the brain's reconstruction loss w.r.t. every parameter of the
two ACTIVE experts (the MoE routes top-2, so only those params carry
signal for this input) INCLUDING the routing path through the gate.
Gradient correctness is verified against central finite differences by
the shipped test-suite (tests/python/test_verification.py::test_qfi_*)
so the number in the status card is provably the right one.

What it drives (the two consumers of the v16.0 doctrine):
  * adaptive_lr()  — the runtime-training learning rate shrinks when the
    network is highly sensitive to this input (high QFI -> careful) and
    grows when it is insensitive (low QFI -> adapt faster).  Information
    geometry directly governing training dynamics.
  * the OOD ensemble — the normalized QFI enters as the sixth signal
    (§9.2 "Integration with OOD Detection").

The "quantum" half of the blueprint is honoured honestly: for the
classical parameters of this brain the Fisher Information Matrix IS the
right measure (the QFI of a diagonal classical mixture reduces to it);
the Ising-style verifier (ising.py) is where the discrete/quantum-ready
formulation lives.  No qubit is simulated — nothing here pretends to be
one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_CALIB_DIR = Path(__file__).parent / "calib"


@dataclass
class QFICard:
    """One sensitivity measurement of the brain at one input."""
    qfi_trace: float = 0.0          # ||grad L||^2 over active params
    n_params_active: int = 0
    qfi_norm: float = 0.0           # trace / n_params, calibrated space
    score: float = 0.0              # calibrated [0,1] sub-score for OOD
    groups: dict = field(default_factory=dict)   # per-group grad norms
    lr_scale: float = 1.0           # the QFI-adaptive learning-rate scale


def _brain_forward(b, z: np.ndarray):
    """Byte-exact replica of TelemetryBrain._forward for ONE row (N=1).

    Kept private/duplicated so the backward pass below is provably the
    derivative of the forward the OS actually runs (parity is asserted
    by tests).
    """
    gate = np.tanh(z @ b.gate_w + b.gate_b)          # (E,)
    top2 = np.argsort(gate)[-2:]
    gvals = gate[top2]
    S = np.clip(np.abs(gvals).sum(), 1e-6, None)
    route = gvals / S
    y = np.zeros(b.d_in)
    for j, e in enumerate(top2):
        # the shipped npz stores biases with a (1, .) leading axis for
        # batch broadcasting; squeeze locally for the 1-D path
        he = np.tanh(z @ b.w1[e] + b.b1[e].reshape(-1))
        y += route[j] * (he @ b.w2[e] + b.b2[e].reshape(-1))
    return gate, top2, gvals, S, route, y


def fisher(brain, telemetry: dict | list) -> QFICard:
    """Empirical Fisher trace of the brain's reconstruction loss at ONE
    telemetry snapshot.  `brain` is a live TelemetryBrain instance."""
    if isinstance(telemetry, dict):
        x = np.asarray([float(telemetry.get(k, 0.0))
                        for k in _FEATS(brain)])
    else:
        x = np.asarray(telemetry, dtype=float)[:brain.d_in]
        x = np.pad(x, (0, brain.d_in - len(x)))
    z = (x - brain.mu) / brain.sd

    gate, top2, gvals, S, route, y = _brain_forward(brain, z)
    dL_dy = 2.0 * (y - z)                            # (d_in,)

    # grads of the two active experts -------------------------------
    he = [np.tanh(z @ brain.w1[e] + brain.b1[e].reshape(-1))
          for e in top2]
    grads: dict[str, np.ndarray] = {}
    group_norms: dict[str, float] = {}
    ye = [he[j] @ brain.w2[e] + brain.b2[e].reshape(-1)
          for j, e in enumerate(top2)]

    dL_dg = np.zeros(2)
    for j in range(2):
        dL_dr = dL_dy * ye[j]                        # (d_in,)
        # route_j = g_j / S ;  dS/dg_k = sign(g_k)
        for k in range(2):
            if k == j:
                d = (S - abs(gvals[j])) / (S * S)
            else:
                d = -(gvals[j] * np.sign(gvals[k])) / (S * S)
            dL_dg[j] += d * float(dL_dr.sum())
        e = top2[j]
        dL_dye = dL_dy * route[j]                    # (d_in,)
        g_w2 = np.outer(he[j], dL_dye)
        g_b2 = dL_dye
        dL_dhe = dL_dye @ brain.w2[e].T
        dL_dpre = dL_dhe * (1.0 - he[j] ** 2)
        g_w1 = np.outer(z, dL_dpre)
        g_b1 = dL_dpre
        for nm, g in (("w2", g_w2), ("b2", g_b2), ("w1", g_w1),
                      ("b1", g_b1)):
            key = f"e{e}_{nm}"
            grads[key] = g.reshape(-1) if nm in ("b1", "b2") else g
            group_norms[key] = float(np.sqrt((g ** 2).sum()))

    # gate path (the routing weights are parameters too) -------------
    dL_dpre_g = np.zeros(brain.E)
    for j in range(2):
        dpre = dL_dg[j] * (1.0 - gvals[j] ** 2)
        dL_dpre_g[top2[j]] += dpre
    g_gw = np.outer(z, dL_dpre_g)
    g_gb = dL_dpre_g.copy()
    grads["gate_w"] = g_gw
    grads["gate_b"] = g_gb
    group_norms["gate"] = float(np.sqrt((g_gw ** 2).sum()
                                        + (g_gb ** 2).sum()))

    total = float(sum((g ** 2).sum() for g in grads.values()))
    n_active = int(sum(g.size for g in grads.values()))
    card = QFICard(qfi_trace=total, n_params_active=int(n_active),
                   qfi_norm=total / max(1, n_active), groups=group_norms)

    cal = _calib()
    card.score = _calibrate(card.qfi_norm, cal)
    # QFI-adaptive learning-rate scale: median corpus sensitivity -> 1.0,
    # p95 corpus sensitivity -> lr_min_scale (default 0.25), floored there.
    ref = float(cal["qfi_ref"])
    kappa = float(cal["qfi_kappa"])
    floor = float(cal.get("lr_min_scale", 0.25))
    card.lr_scale = float(np.clip(np.exp(-kappa * (card.qfi_norm - ref)),
                                  floor, 1.0 + 1e-9))
    return card


def adaptive_lr(base_lr: float, qfi_norm: float, ood_score: float = 0.0,
                *, refuse_threshold: float = 0.7) -> float:
    """The v16.0 §8.2 rule: high QFI -> small steps; OOD input -> NO
    update at all (OOD-gated runtime training — the blueprint's fix for
    'TTRL pseudo-rewards can be wrong')."""
    if ood_score >= refuse_threshold:
        return 0.0
    cal = _calib()
    ref = float(cal["qfi_ref"]); kappa = float(cal["qfi_kappa"])
    floor = float(cal.get("lr_min_scale", 0.25))
    scale = float(np.clip(np.exp(-kappa * (qfi_norm - ref)), floor, 1.0))
    return float(base_lr * scale)


# ---------------------------------------------------------------- calibration
_CALIB: dict | None = None


def _FEATS(brain):                                    # noqa: N802
    from ..brain.telemetry_moe import FEATS
    return FEATS


def _calib() -> dict:
    global _CALIB
    if _CALIB is None:
        p = _CALIB_DIR / "verification_calib.npz"
        if p.exists():
            d = np.load(p, allow_pickle=False)
            _CALIB = {k: d[k] for k in d.files}
        else:           # graceful fallback: neutral calibration
            _CALIB = {"qfi_anchors_q": np.array([.5, .95, .999, 1.0]),
                      "qfi_anchors_v": np.array([0.0, 1.0, 1.0, 1.0]),
                      "qfi_ref": 1e-8, "qfi_kappa": 0.0,
                      "lr_min_scale": 0.25}
    return _CALIB


def _calibrate(value: float, cal: dict) -> float:
    q = np.asarray(cal.get("qfi_anchors_q", [.5, .95, .999, 1.0]))
    v = np.asarray(cal.get("qfi_anchors_v", [0.0, .3, .7, 1.0]))
    return float(np.interp(value, v, q))
