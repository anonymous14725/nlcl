"""The runtime face of the REAL trained brain (telemetry_moe_v1).

The v3.1 audit found the shipped "brain" was fixed-seed random matrices
with no training and no consumer.  This module is the replacement:

  * weights come from nlcl/brain/weights/telemetry_moe_v1.npz, genuinely
    trained by gradient descent (scripts/train_brain.py) on REAL telemetry
    collected from this machine class (test-suite runs + CPU/IO/memory
    stress + idle), metrics in weights/training_report.json;
  * the model is CONSUMED: every autonomy cycle the agent scores the live
    telemetry vector; a reconstruction error above the calibrated p99
    threshold raises an SHDP anomaly that the self-healing plane reacts to
    (see nlcl/selfheal.py) — the brain finally drives behaviour;
  * numpy-only inference, no third-party dependency, ~2.8K parameters.

The old MoE streamer (tiered_cache + moe_streamer) keeps its role as the
cache/prefetch engineering benchmark it really is — but the cognitive
consumer of the OS is THIS model, and it is honest about what it is.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

FEATS = ["cpu_user", "cpu_system", "cpu_idle", "cpu_iowait", "cpu_steal",
         "mem_used_frac", "mem_avail_frac", "swap_frac", "disk_io_rate",
         "ctx_rate", "procs_running", "loadavg1"]
FORECAST_NAMES = ["loadavg1", "cpu_user", "mem_used_frac"]

_WEIGHTS_DIR = Path(__file__).parent / "weights"
# v12: the PRE-TRAINED brain (the same 10,952-param MoE architecture
# family, but through the staged curriculum: best-of-4 init reconstruction
# + labelled catastrophic-prior curriculum under a real-fit guard-rail +
# gate-frozen specialization — see weights/pretrain_report.json) is the
# default; v2 stays as the honest reference it was measured against.
_cands = [_WEIGHTS_DIR / f for f in
          ("telemetry_moe_pre.npz", "telemetry_moe_v2.npz",
           "telemetry_moe_v1.npz")]
_DEFAULT_WEIGHTS = next((p for p in _cands if p.exists()), _cands[-1])
_LIVE_WEIGHTS = Path("/var/lib/nlcl") / "brain" / "telemetry_moe_live.npz"


class TelemetryBrain:
    """Loads the trained weights once; scores telemetry forever."""

    def __init__(self, weights_path: Path | str | None = None):
        # v11: a live-trained brain (grown in the OS from live telemetry)
        # takes precedence over the shipped weights
        if weights_path is None and _LIVE_WEIGHTS.exists():
            weights_path = _LIVE_WEIGHTS
        self.path = Path(weights_path or _DEFAULT_WEIGHTS)
        d = np.load(self.path, allow_pickle=False)
        self.gate_w = d["gate_w"]; self.gate_b = d["gate_b"]
        self.w1 = d["w1"]; self.b1 = d["b1"]
        self.w2 = d["w2"]; self.b2 = d["b2"]; self.fw = d["fw"]
        self.meta = json.loads(str(d["meta"]))
        self.d_in = int(self.gate_w.shape[0])
        self.E = int(self.gate_w.shape[1])
        self.forecast_idx = [int(i) for i in d["forecast_idx"]]
        self.mu = np.asarray(self.meta["norm_mu"], dtype=float)
        self.sd = np.asarray(self.meta["norm_sd"], dtype=float)
        self.threshold = float(self.meta["anomaly_threshold_rmse_p99"])
        self.trained_at = self.meta.get("trained_at", "unknown")
        self.samples_seen = self.meta.get("train_samples", 0)

    # -------------------------------------------------------------- scoring
    def _forward(self, x: np.ndarray):
        gate = np.tanh(x @ self.gate_w + self.gate_b)      # (N, E)
        top2 = np.argsort(gate, axis=1)[:, -2:]
        rows = np.arange(x.shape[0])[:, None]
        gvals = gate[rows, top2]
        route = gvals / np.clip(np.abs(gvals).sum(axis=1, keepdims=True),
                                1e-6, None)
        y = np.zeros((x.shape[0], self.d_in))
        fc = np.zeros((x.shape[0], self.fw.shape[2]))
        for e in range(self.E):
            he = np.tanh(x @ self.w1[e] + self.b1[e])
            ye = he @ self.w2[e] + self.b2[e]
            fe = he @ self.fw[e]
            for j in range(2):
                m = top2[:, j] == e
                if m.any():
                    y[m] += route[m, j:j + 1] * ye[m]
                    fc[m] += route[m, j:j + 1] * fe[m]
        return y, fc, gate, top2

    def score(self, features: dict | list) -> dict:
        """Score one telemetry snapshot (dict of FEATS, or raw 12-vector).

        Returns an honest card:
          anomaly (bool), recon_rmse, threshold, expert_id (dominant),
          forecast (next-step loadavg1 / cpu_user / mem_used_frac, raw scale)
        """
        if isinstance(features, dict):
            x = np.asarray([float(features.get(k, 0.0)) for k in FEATS])
        else:
            x = np.asarray(features, dtype=float)[:self.d_in]
            x = np.pad(x, (0, self.d_in - len(x)))
        z = (x - self.mu) / self.sd
        y, fc, gate, top2 = self._forward(z[None, :])
        rmse = float(np.sqrt(((y[0] - z) ** 2).mean()))
        expert = int(top2[0, -1])
        fc_raw = fc[0] * self.sd[self.forecast_idx] + self.mu[self.forecast_idx]
        return {
            "anomaly": bool(rmse > self.threshold),
            "recon_rmse": round(rmse, 4),
            "threshold": round(self.threshold, 4),
            "expert_id": expert,
            "expert_margin": round(float(gate[0, top2[0, -1]]
                                         - gate[0, top2[0, 0]]), 4),
            "forecast": {n: round(float(v), 4)
                         for n, v in zip(FORECAST_NAMES, fc_raw)},
            "model": self.meta["model"], "trained_at": self.trained_at,
        }

    # ------------------------------------------------------------ live feed
    @staticmethod
    def snapshot_telemetry() -> dict:
        """Collect one live telemetry vector from /proc (same feature
        definitions as the training sampler — sampler/runner parity is
        verified by tests).  The FIRST call in a process warms up the
        rate baselines (disk/ctx deltas need a previous sample), so the
        returned snapshot is never a misleading all-zero vector."""
        if not hasattr(TelemetryBrain.snapshot_telemetry, "_warm"):
            TelemetryBrain.snapshot_telemetry._warm = True
            TelemetryBrain._raw_snapshot()          # establish baselines
            time.sleep(0.2)                          # a real delta window
        return TelemetryBrain._raw_snapshot()

    @staticmethod
    def _raw_snapshot() -> dict:
        out = {k: 0.0 for k in FEATS}
        try:
            stat = Path("/proc/stat").read_text()
            for line in stat.splitlines():
                if line.startswith("cpu "):
                    p = [float(v) for v in line.split()[1:9]]
                    tot = sum(p) or 1.0
                    out["cpu_user"] = p[0] / tot
                    out["cpu_system"] = p[2] / tot
                    out["cpu_idle"] = p[3] / tot
                    out["cpu_iowait"] = p[4] / tot
                    out["cpu_steal"] = p[7] / tot
                    break
            mi = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, v = line.split(":", 1)
                mi[k] = int(v.strip().split()[0])
            total = mi.get("MemTotal", 1)
            avail = mi.get("MemAvailable", 0)
            out["mem_used_frac"] = max(0.0, (total - avail) / total)
            out["mem_avail_frac"] = avail / total
            st, sf = mi.get("SwapTotal", 0), mi.get("SwapFree", 0)
            out["swap_frac"] = 0.0 if st == 0 else (st - sf) / st
            la = Path("/proc/loadavg").read_text().split()
            out["loadavg1"] = float(la[0]) / 8.0
            out["procs_running"] = int(la[3].split("/")[0]) / 500.0
        except (OSError, ValueError, IndexError):
            pass
        # rates need a previous sample
        t = time.monotonic()
        prev = getattr(TelemetryBrain.snapshot_telemetry, "_prev", None)
        TelemetryBrain.snapshot_telemetry._prev = (t, out.copy())
        if prev is not None:
            dt = max(1e-6, t - prev[0])
            try:
                io_ms = 0
                for line in Path("/proc/diskstats").read_text().splitlines():
                    p = line.split()
                    if p[2].startswith(("loop", "ram", "sr")):
                        continue
                    io_ms += int(p[12])
                prev_io = getattr(TelemetryBrain.snapshot_telemetry,
                                  "_prev_io", io_ms)
                out["disk_io_rate"] = max(0.0, io_ms - prev_io) / (dt * 1000.0)
                TelemetryBrain.snapshot_telemetry._prev_io = io_ms
                ctxt = 0
                for line in Path("/proc/stat").read_text().splitlines():
                    if line.startswith("ctxt "):
                        ctxt = int(line.split()[1]); break
                prev_ctx = getattr(TelemetryBrain.snapshot_telemetry,
                                   "_prev_ctx", ctxt)
                if ctxt >= prev_ctx:
                    out["ctx_rate"] = (ctxt - prev_ctx) / dt / 10000.0
                TelemetryBrain.snapshot_telemetry._prev_ctx = ctxt
            except (OSError, ValueError, IndexError):
                pass
        return out

    def card(self) -> dict:
        return {
            "model": self.meta["model"],
            "params": int(self.meta.get("params_total", 0)),
            "experts": self.E,
            "trained_at": self.trained_at,
            "train_samples": self.samples_seen,
            "threshold": round(self.threshold, 4),
            "weights": str(self.path),
        }


def grow(home: Path | str = "/var/lib/nlcl", min_samples: int = 300,
         epochs: int = 40, lr: float = 0.003) -> dict:
    """In-OS brain growth (v11, limitation removal #2, the live half).

    The daemon appends every cycle's telemetry snapshot to
    <home>/telemetry/live.jsonl.  `grow()` fine-tunes the CURRENT weights
    on the freshest samples (time-ordered, holdout-validated), and admits
    the result as telemetry_moe_live.npz ONLY when the holdout loss
    strictly improves — growth is proven, never assumed.
    """
    import sys
    from pathlib import Path as _P
    home = _P(home)
    live = home / "telemetry" / "live.jsonl"
    card: dict = {"ok": False, "samples": 0, "model": "telemetry_moe_live"}
    if not live.exists():
        card["why"] = "no live telemetry yet"
        return card
    rows = []
    try:
        with live.open() as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                    rows.append([float(d.get(k, 0.0)) for k in FEATS])
                except ValueError:
                    continue
    except OSError:
        card["why"] = "unreadable telemetry file"
        return card
    rows = rows[-4000:]
    if len(rows) < min_samples:
        card["why"] = f"only {len(rows)} samples (<{min_samples})"
        return card
    import numpy as np
    x = np.clip(np.asarray(rows), 0.0, 3.0)
    # reuse the CURRENT normalisation so the fine-tune matches the scorer
    brain = TelemetryBrain()
    mu, sd = brain.mu, brain.sd
    z = (x - mu) / sd
    X, Y = z[:-1], z[1:][:, [FEATS.index(n) for n in FORECAST_NAMES]]
    cut = max(1, int(len(X) * 0.8))
    Xtr, Ytr, Xho, Yho = X[:cut], Y[:cut], X[cut:], Y[cut:]
    # rebuild a trainable model from the current weights (the trainer ships
    # both beside the package and under /usr/share/nlcl/scripts)
    import sys
    for _cand in (_P(__file__).resolve().parents[2] / "scripts",
                  _P("/usr/share/nlcl/scripts")):
        if (_cand / "train_brain.py").exists():
            sys.path.insert(0, str(_cand))
            break
    try:
        from train_brain import TelemetryMoE           # type: ignore
    except ImportError:
        card["why"] = "trainer not shipped"
        return card
    m = TelemetryMoE(brain.d_in, experts=brain.E, hidden=brain.w1.shape[2],
                     rng=np.random.default_rng(7))
    m.gate_w, m.gate_b = np.array(brain.gate_w), np.array(brain.gate_b)
    m.w1, m.b1 = np.array(brain.w1), np.array(brain.b1)
    m.w2, m.b2 = np.array(brain.w2), np.array(brain.b2)
    m.fw = np.array(brain.fw)
    m._zero_grads()

    def _val(model):
        yv, fcv, _ = model.forward(Xho)
        return float(((yv - Xho) ** 2).mean() + ((fcv - Yho) ** 2).mean())

    base = _val(m)
    rng = np.random.default_rng(11)
    for ep in range(epochs):
        p = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), 64):
            idx = p[i:i + 64]
            m.step(Xtr[idx], Ytr[idx], lr)
    after = _val(m)
    card.update({"samples": len(rows), "base_val": round(base, 5),
                 "after_val": round(after, 5),
                 "improved": after < base})
    if after >= base:
        card["why"] = (f"holdout loss did not improve "
                       f"({base:.5f} -> {after:.5f}); keeping current brain")
        return card
    errs = np.sqrt(((m.forward(Xho)[0] - Xho) ** 2).mean(axis=1))
    meta = dict(brain.meta)
    meta.update({
        "model": "telemetry_moe_live",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_samples": len(Xtr),
        "grew_from": brain.meta.get("model", "?"),
        "live_growth": True,
        "anomaly_threshold_rmse_p99": float(np.percentile(errs, 99)),
    })
    out = home / "brain" / "telemetry_moe_live.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out), meta)
    card["ok"] = True
    card["weights"] = str(out)
    return card


_SINGLETON: TelemetryBrain | None = None


def brain() -> TelemetryBrain:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = TelemetryBrain()
    return _SINGLETON
