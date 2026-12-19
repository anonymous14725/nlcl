"""The Ising Neural Formal Verifier (v16 architecture, layer 7 / §9.4).

The blueprint translates a network's decision boundary into an Ising
model and solves it with a hybrid Benders solver to certify robustness
within a perturbation ball.  On THIS brain the same mathematical job is
done exactly, soundly and classically with INTERVAL BOUND PROPAGATION
(IBP) — the asymptotic step-envelope model of §9.4:

  Given the input z (the live telemetry, in the brain's z-space) and a
  bound epsilon, every input z' with ||z' - z||_inf <= epsilon is
  enclosed by propagating the interval box [z-eps, z+eps] THROUGH the
  actual shipped weights:

    * interval matmul (sign-aware, exact for affine maps)
    * tanh  (monotone -> the interval maps tightly, [tanh(lo), tanh(hi)])
    * the MoE routing: the top-2 route of the CENTER decides; if the
      gate intervals make the selection unstable, the enclosure is
      widened to the top-3 expert union; if even that cannot certify,
      the answer is UNVERIFIED (never a false "robust")
    * route weights themselves are interval-divided (corner enumeration
      of the (g, S) box), degenerate routes -> UNVERIFIED

  The reconstruction error interval is then compared with the anomaly
  threshold tau:

    rmse_hi < tau  ->  CERTIFIED normal  (NO point of the ball flips it)
    rmse_lo > tau  ->  CERTIFIED anomaly (NO point of the ball flips it)
    otherwise      ->  UNVERIFIED  (escalate / refuse the fragile case)

Because interval arithmetic over-approximates the reachable set, every
"certified" answer is mathematically SOUND: no adversarial perturbation
inside the ball can change the decision.  The soundness property itself
is re-tested empirically by brute-force sampling inside the shipped
test-suite (test_verification.py::test_ising_*).

This is the "mathematical backstop" of the Neural Verification Layer:
it is not learned, it cannot be fooled by training data, and it never
pretends a fragile decision is safe.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..brain.telemetry_moe import FEATS, brain as _brain

_CERT_UNCERTAIN = "unverified"


# --------------------------------------------------------------- interval ops
def _imatmul(lo: np.ndarray, hi: np.ndarray,
             W: np.ndarray, b: np.ndarray | None = None):
    """Sign-aware interval affine map: exact for y = x @ W + b
    (x: (d_in,), W: (d_in, d_out) -> y: (d_out,)).

    The standard IBP form: positive weights carry the low end, negative
    weights the high end — no elementwise where (it broadcasts the mask
    shape into the output and corrupts the bounds)."""
    Wp = np.maximum(W, 0)
    Wm = np.minimum(W, 0)
    lo_out = np.asarray(lo) @ Wp + np.asarray(hi) @ Wm
    hi_out = np.asarray(hi) @ Wp + np.asarray(lo) @ Wm
    if b is not None:
        lo_out = lo_out + b
        hi_out = hi_out + b
    return lo_out, hi_out


def _itanh(lo: np.ndarray, hi: np.ndarray):
    """Monotone activation -> tight interval image."""
    return np.tanh(lo), np.tanh(hi)


def _iratio(g_lo, g_hi, s_lo, s_hi):
    """Interval division g/S with corner enumeration (sound when
    0 not in [s_lo, s_hi])."""
    corners_g = [g_lo, g_lo, g_hi, g_hi]
    corners_s = [s_lo, s_hi, s_lo, s_hi]
    vals = []
    for g, s in zip(corners_g, corners_s):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = g / s
        vals.append(np.where(np.isfinite(v), v, np.inf))
    vals = np.stack(vals)
    return vals.min(axis=0), vals.max(axis=0)


def _isq(lo, hi):
    """Interval squaring [a,b] -> [0 if 0 in [a,b] else min(a^2,b^2), max^2]."""
    zero_in = (lo <= 0) & (hi >= 0)
    lo2 = np.where(zero_in, 0.0,
                   np.minimum(np.abs(lo) ** 2, np.abs(hi) ** 2))
    hi2 = np.maximum(lo ** 2, hi ** 2)
    return lo2, hi2


# ------------------------------------------------------------------- certify
def certify(telemetry: dict | list, epsilon: float | None = None) -> dict:
    """Certify the brain's anomaly decision at ONE input, within the
    l_inf ball of the given epsilon (z-space units = feature sd)."""
    b = _brain()
    th = _verification_thresholds()
    eps = float(epsilon if epsilon is not None
                else th.get("epsilon_default", 0.05))
    eps = min(eps, float(th.get("epsilon_max", 0.5)))

    if isinstance(telemetry, dict):
        x = np.asarray([float(telemetry.get(k, 0.0)) for k in FEATS])
    else:
        x = np.asarray(telemetry, dtype=float)[:b.d_in]
        x = np.pad(x, (0, b.d_in - len(x)))
    z = (x - b.mu) / b.sd

    z_lo, z_hi = z - eps, z + eps
    tau = float(b.threshold)

    # -- gate enclosure + route stability -----------------------------
    g_lo, g_hi = _imatmul(z_lo, z_hi, b.gate_w, b.gate_b)
    g_lo, g_hi = _itanh(g_lo, g_hi)
    center = (g_lo + g_hi) / 2.0
    order = np.argsort(center)[::-1]
    top2 = order[:2]
    sel_floor = float(min(g_lo[top2[0]], g_lo[top2[1]]))
    # soundness: EVERY unselected expert whose gate interval could
    # overtake a selected one joins the union enclosure
    overtakers = [int(e) for e in order[2:] if g_hi[e] > sel_floor]
    unstable = bool(overtakers)
    active = list(top2) + overtakers

    # -- expert enclosures ----------------------------------------------
    y_lo = np.zeros(b.d_in)
    y_hi = np.zeros(b.d_in)
    route_notes: list[str] = []
    if unstable:
        route_notes.append(
            f"route unstable at this epsilon; union enclosure over "
            f"{len(active)} experts used")
        if len(active) > 5:
            return _card(eps, tau, None, None, _CERT_UNCERTAIN, False,
                         "gate instability beyond the union budget "
                         "(epsilon too large for a sound certificate)")
    else:
        gv_lo = np.array([g_lo[e] for e in top2])
        gv_hi = np.array([g_hi[e] for e in top2])
        s_lo = float(np.abs(gv_lo).sum())
        s_hi = float(np.abs(gv_hi).sum())
        if s_lo < 1e-6:
            return _card(eps, tau, None, None, _CERT_UNCERTAIN, False,
                         "degenerate route (gate sum ~ 0); the decision "
                         "is fragile at this input")
        r_lo, r_hi = _iratio(gv_lo, gv_hi, s_lo, s_hi)

    for pos, e in enumerate(active):
        # biases in the shipped npz carry a (1, .) axis — squeeze for
        # the 1-D interval path
        h_lo, h_hi = _imatmul(z_lo, z_hi, b.w1[e], b.b1[e].reshape(-1))
        h_lo, h_hi = _itanh(h_lo, h_hi)
        ye_lo, ye_hi = _imatmul(h_lo, h_hi, b.w2[e], b.b2[e].reshape(-1))
        if not unstable:
            # y += route[pos] * ye with interval route AND interval ye:
            # exhaustive corner enumeration (sound for any sign)
            r_lo_j, r_hi_j = float(r_lo[pos]), float(r_hi[pos])
            cand_lo = np.minimum(np.minimum(r_lo_j * ye_lo, r_hi_j * ye_lo),
                                 np.minimum(r_lo_j * ye_hi, r_hi_j * ye_hi))
            cand_hi = np.maximum(np.maximum(r_lo_j * ye_lo, r_hi_j * ye_lo),
                                 np.maximum(r_lo_j * ye_hi, r_hi_j * ye_hi))
            y_lo += cand_lo
            y_hi += cand_hi
        else:
            # union enclosure: this expert may carry a route weight in
            # [-1, 1] (tanh gate ratios can be negative) -> corners
            c_lo = np.minimum(-ye_hi, ye_lo)
            c_hi = np.maximum(-ye_lo, ye_hi)
            y_lo += c_lo
            y_hi += c_hi

    # -- the error enclosure against the moving target z' ---------------
    err_lo = y_lo - z_hi
    err_hi = y_hi - z_lo
    e_lo2, e_hi2 = _isq(err_lo, err_hi)
    rmse_lo = float(np.sqrt(max(0.0, e_lo2.mean())))
    rmse_hi = float(np.sqrt(max(0.0, e_hi2.mean())))

    if rmse_hi < tau:
        verdict = "certified_normal"
    elif rmse_lo > tau:
        verdict = "certified_anomaly"
    else:
        verdict = _CERT_UNCERTAIN

    note = "; ".join(route_notes) or None
    return _card(eps, tau, rmse_lo, rmse_hi, verdict, not unstable, note,
                 n_experts=len(active))


def _card(eps, tau, lo, hi, verdict, route_stable, note, *,
          n_experts: int = 2) -> dict:
    return {
        "epsilon": round(eps, 5),
        "threshold": round(tau, 4),
        "rmse_lo": None if lo is None else round(lo, 4),
        "rmse_hi": None if hi is None else round(hi, 4),
        "verdict": verdict,
        "certified": verdict in ("certified_normal", "certified_anomaly"),
        "route_stable": bool(route_stable),
        "experts_in_enclosure": n_experts,
        "note": note,
        "method": "interval bound propagation (sound enclosure; "
                  "the classical hybrid-Ising backstop of v16 §9.4)",
    }


def _verification_thresholds() -> dict:
    try:
        from ..graphs import thresholds as _th
        return _th("verification")
    except Exception:                                   # noqa: BLE001
        return {}
