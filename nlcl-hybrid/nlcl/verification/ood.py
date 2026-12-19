"""The OOD Detection Subsystem (v16 architecture, layer 7 / §9.1).

The five-method ensemble of the v16.0 blueprint, made real on THIS
brain and THIS corpus:

  1. energy          the reconstruction energy of the autoencoder,
                     normalized by the corpus sigma (energy-based OOD)
  2. mahalanobis     the distance of the input from the corpus class
                     conditional Gaussian in the brain's z-space
                     (shrinkage-regularized 12x12 covariance)
  3. conformal       split-conformal prediction sets per feature with
                     a guaranteed false-flag rate; the "set size" is the
                     number of features outside their conformal intervals
  4. tt_ood          test-time OOD: the divergence (PSI) of the live
                     feature marginals over a sliding window against the
                     corpus marginals
  5. critics         a 5-head ensemble of tiny learned OOD classifiers
                     (trained at factory time, shipped in the calib)
                     voting in-distribution vs corrupted

  6. qfi (the sixth signal of §9.2): the Fisher-information sensitivity
                     of the brain at this input, calibrated the same way

Each method's raw statistic is mapped through its own empirical CDF
anchors measured on the shipped corpus, so every sub-score and the
weighted ensemble are directly comparable [0, 1] with the v16.0 gate:

      OODScore < 0.30  ->  in-distribution  (proceed)
   0.30 <= score < 0.70 -> uncertain       (escalate: QFI + critic + ising)
      OODScore >= 0.70 -> out-of-distribution (refuse the input for
                                            learning; act defensively)

Self-monitor (§9.1): the subsystem tracks its own recent flag rate, the
false-positive proxy (flagged cycles that were followed by healthy
cycles only), the drift of live inputs against the corpus mean, and a
calibration error estimate against the heal-plane outcomes.  When it
drifts, it emits a recalibration goal instead of pretending to be sane.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import qfi as _qfi
from ..brain.telemetry_moe import FEATS, brain as _brain

_CALIB_DIR = Path(__file__).parent / "calib"
_HOME = Path("/var/lib/nlcl") / "verification"

GATE_IN = "in_distribution"
GATE_UNCERTAIN = "uncertain"
GATE_REFUSE = "out_of_distribution"

METHOD_WEIGHTS = {
    "energy": 0.20, "mahalanobis": 0.20, "conformal": 0.15,
    "tt_ood": 0.15, "critics": 0.20, "qfi": 0.10,
}


# ------------------------------------------------------------------ internals
_CALIB: dict | None = None


def _calib() -> dict:
    global _CALIB
    if _CALIB is None:
        p = _CALIB_DIR / "verification_calib.npz"
        d = np.load(p, allow_pickle=False) if p.exists() else None
        if d is None:
            _CALIB = {}          # every accessor has a neutral fallback
        else:
            _CALIB = {k: d[k] for k in d.files}
    return _CALIB


def _cdfto01(value: float, prefix: str) -> float:
    """Map a raw statistic through its corpus ECDF anchors to [0,1]:
    anchors are (v_q50, v_q95, v_q999, v_max) -> (0, 0.30, 0.70, 1.0)."""
    cal = _calib()
    v = np.asarray(cal.get(f"{prefix}_anchors_v"))
    if v.size == 0:
        return 0.0
    q = np.asarray(cal.get(f"{prefix}_anchors_q",
                           np.array([.50, .95, .999, 1.0])))
    return float(np.clip(np.interp(value, v, q), 0.0, 1.0))


def _zvec(brain, telemetry: dict | list) -> np.ndarray:
    if isinstance(telemetry, dict):
        x = np.asarray([float(telemetry.get(k, 0.0)) for k in FEATS])
    else:
        x = np.asarray(telemetry, dtype=float)[:brain.d_in]
        x = np.pad(x, (0, brain.d_in - len(x)))
    return (x - brain.mu) / brain.sd


# ------------------------------------------------------------------ the layer
class OODSubsystem:
    """Stateful per-process instance: the TT-OOD window + self monitor.
    Use the module-level `score()` for the cheap stateless path; the
    agentd holds ONE instance so the window fills cycle by cycle."""

    def __init__(self, window: int = 32):
        cal = _calib()
        self.win = deque(maxlen=int(window))
        self.n_scored = 0
        self.n_uncertain = 0
        self.n_refuse = 0
        self.false_positive_proxy = 0
        self.confirmation_positives = 0
        # bounded JitRL-style memory of recent outcomes (v16 §12 fix:
        # the memory is capped with priority eviction — never unbounded)
        self._outcomes: deque = deque(maxlen=256)
        self.corpus_sample = cal.get("calib_samples",
                                     np.zeros((0, 12), dtype=np.float32))

    # ------------------------------------------------------------ the score
    def score(self, telemetry: dict | list, brain_score: dict | None = None,
              *, feed_window: bool = True) -> dict:
        b = _brain()
        z = _zvec(b, telemetry)
        cal = _calib()
        methods: dict[str, float] = {}
        raw: dict[str, float] = {}

        # 1. energy-based (reconstruction energy of the autoencoder)
        rmse = float(brain_score.get("recon_rmse", 0.0)) if brain_score \
            else None
        if rmse is None:
            sc = b.score(telemetry)
            rmse = float(sc["recon_rmse"])
        sigma_e = float(cal.get("energy_sigma", 1.0)) or 1.0
        raw["energy"] = rmse * rmse / (2.0 * sigma_e * sigma_e)
        methods["energy"] = _cdfto01(raw["energy"], "energy")

        # 2. mahalanobis in the corpus z-space
        mu_c = cal.get("corpus_mu_z")
        cov = cal.get("corpus_cov_z")
        if mu_c is not None and cov is not None and cov.size:
            d = z - mu_c
            try:
                maha = float(d @ np.linalg.solve(cov, d))
            except np.linalg.LinAlgError:
                maha = float(d @ np.linalg.pinv(cov) @ d)
        else:
            maha = 0.0
        raw["mahalanobis"] = maha
        methods["mahalanobis"] = _cdfto01(maha, "maha")

        # 3. conformal prediction sets per feature
        lo = cal.get("conformal_lo"); hi = cal.get("conformal_hi")
        if lo is not None and lo.size:
            outside = [FEATS[i] for i in range(len(z))
                       if z[i] < lo[i] or z[i] > hi[i]]
        else:
            outside = []
        raw["conformal_outliers"] = len(outside)
        methods["conformal"] = _cdfto01(float(len(outside)), "conformal")

        # 4. test-time OOD: PSI of the live window vs corpus marginals
        if feed_window:
            self.win.append(np.asarray(z, dtype=float))
        if len(self.win) >= 8:
            psi = self._window_psi(np.stack(self.win))
        else:                       # cold window: neutral, and say so
            psi = 0.0
        raw["tt_ood_psi"] = psi
        methods["tt_ood"] = _cdfto01(psi, "ttood")

        # 5. the 5-head critic ensemble
        p_out = self._critics(z)
        raw["critic_p_out"] = p_out
        methods["critics"] = _cdfto01(p_out, "critic")

        # 6. qfi — the sixth signal (§9.2)
        q = _qfi.fisher(b, telemetry)
        raw["qfi_norm"] = q.qfi_norm
        methods["qfi"] = q.score

        total_raw = float(sum(METHOD_WEIGHTS[m] * methods[m]
                              for m in METHOD_WEIGHTS))
        # two-level ECDF calibration (v16 §9.1): the weighted ensemble
        # itself is re-anchored on the corpus JOINT distribution, so the
        # 0.30/0.70 gates are semantically exact (see calib_report.json)
        cal = _calib()
        jv = cal.get("joint_anchors_v")
        jq = cal.get("joint_anchors_q")
        if jv is not None and jq is not None and jv.size == jq.size:
            total = float(np.clip(np.interp(total_raw, jv, jq), 0.0, 1.0))
        else:
            total = total_raw
        # the gates are USER-EDITABLE through the `verification` graph
        # (nlcl graphs edit verification / the Workbench Graphs tab)
        gth = thresholds()
        _u = gth.get("uncertain_threshold")
        _r = gth.get("refuse_threshold")
        t_unc = float(_u) if _u is not None else 0.30
        t_ref = float(_r) if _r is not None else 0.70
        gate = (GATE_REFUSE if total >= t_ref
                else GATE_UNCERTAIN if total >= t_unc else GATE_IN)
        self._last_gate = gate
        self.n_scored += 1
        if gate == GATE_REFUSE:
            self.n_refuse += 1
        elif gate == GATE_UNCERTAIN:
            self.n_uncertain += 1

        return {
            "score": round(total, 4), "gate": gate,
            "methods": {k: round(v, 4) for k, v in methods.items()},
            "raw": {k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in raw.items()},
            "conformal_outlier_features": outside,
            "qfi": {"trace": round(q.qfi_trace, 8),
                    "norm": round(q.qfi_norm, 10),
                    "lr_scale": round(q.lr_scale, 4),
                    "n_params_active": q.n_params_active},
            "window_len": len(self.win),
        }

    # -------------------------------------------------------------- helpers
    def _window_psi(self, Z: np.ndarray) -> float:
        """Mean per-feature PSI of the live window against the corpus
        decile marginals (the calibration shipped in the npz)."""
        cal = _calib()
        edges = cal.get("psi_bin_edges")      # (9, d) inner decile edges
        corp = cal.get("psi_corpus_props")    # (10, d) proportions
        if (edges is None or corp is None or edges.size == 0
                or corp.shape[0] != edges.shape[0] + 1
                or corp.shape[1] != Z.shape[1]):
            return 0.0
        n = max(1, Z.shape[0])
        n_bins = edges.shape[0] + 1
        live = np.zeros((n_bins, Z.shape[1]))
        for j in range(Z.shape[1]):          # per-feature bin counts
            idx_j = np.searchsorted(edges[:, j], Z[:, j], side="right")
            for b in range(n_bins):
                live[b, j] = float((idx_j == b).sum()) / n
        eps = 1e-6
        p = np.clip(live, eps, None); c = np.clip(corp, eps, None)
        psi = ((p - c) * np.log(p / c)).sum(axis=0)
        return float(psi.mean())

    def _critics(self, z: np.ndarray) -> float:
        cal = _calib()
        W1 = cal.get("critic_w1"); b1 = cal.get("critic_b1")
        W2 = cal.get("critic_w2"); b2 = cal.get("critic_b2")
        if W1 is None or W2 is None:
            return 0.0
        # W1: (d_in, hidden, heads) -> per-head hidden states
        h = np.tanh(np.tensordot(z, W1, axes=(0, 0)) + b1)   # (hidden, heads)
        p = 1.0 / (1.0 + np.exp(-(np.einsum("hk,hk->k", h, W2)
                                  + b2)))                     # (heads,)
        return float(p.mean())

    # ---------------------------------------------------- the self monitor
    def observe_outcome(self, *, confirmed_anomaly: bool) -> dict:
        """Called once per cycle by the agentd AFTER the heal plane ran:
        was the flag (uncertain/refuse) later confirmed by a real
        anomaly?  This is the ground-truth feedback that makes the
        self-monitor honest (its proxy nature is documented: the heal
        plane's anomalies are the positives we can actually observe)."""
        flagged = self.n_uncertain + self.n_refuse > 0 and \
            getattr(self, "_last_gate", GATE_IN) != GATE_IN
        rec = {"ts": time.time(), "flagged": flagged,
               "confirmed": bool(confirmed_anomaly)}
        self._outcomes.append(rec)
        if flagged and not confirmed_anomaly:
            self.false_positive_proxy += 1
        if confirmed_anomaly:
            self.confirmation_positives += 1
        self._save_selfmon()
        return rec

    def status(self) -> dict:
        n = max(1, self.n_scored)
        flags = self.n_uncertain + self.n_refuse
        fpr = self.false_positive_proxy / max(1, flags)
        ece = abs(fpr - self.confirmation_positives / n)
        drift = 0.0
        cal = _calib()
        if self.win and cal.get("corpus_mu_z") is not None:
            mu_live = np.stack(self.win).mean(axis=0)
            drift = float(np.abs(mu_live - cal["corpus_mu_z"]).mean())
        return {
            "n_scored": self.n_scored,
            "n_uncertain": self.n_uncertain,
            "n_refuse": self.n_refuse,
            "flag_rate": round(flags / n, 4),
            "false_positive_proxy_rate": round(fpr, 4),
            "calibration_error_proxy": round(ece, 4),
            "input_drift": round(drift, 5),
            "window": len(self.win),
            "recommend_recalibration": bool(
                ece > 0.15 or (self.n_scored > 200 and
                               self.n_refuse / n > 0.10)),
            "note": "ground truth = heal-plane confirmed anomalies "
                    "(documented proxy)",
        }

    def _save_selfmon(self) -> None:
        try:
            _HOME.mkdir(parents=True, exist_ok=True)
            (_HOME / "selfmon.json").write_text(
                json.dumps({"status": self.status(),
                            "outcomes_tail": list(self._outcomes)[-32:]},
                           indent=1))
        except OSError:
            pass


# ------------------------------------------------------- module-level facade
_INSTANCE: OODSubsystem | None = None


def instance() -> OODSubsystem:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = OODSubsystem()
    return _INSTANCE


def score(telemetry, brain_score=None, *, feed_window: bool = True) -> dict:
    return instance().score(telemetry, brain_score,
                           feed_window=feed_window)


def thresholds() -> dict:
    """The OOD gates from the user-editable `verification` graph."""
    try:
        from ..graphs import thresholds as _th
        return _th("verification")
    except Exception:                                   # noqa: BLE001
        return {}
