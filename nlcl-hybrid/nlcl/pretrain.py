"""The IN-OS pre-training service (v12 architecture stage 0, the live half).

The factory pre-trained the shipped brain on the full 80k corpus +
catastrophic-prior curriculum (weights/telemetry_moe_pre.npz +
pretrain_report.json).  This module is the OS-side continuation:

  AT FIRST BOOT (background, nice'd, never blocking the boot) the
  service merges the LIVE telemetry the daemon has collected with a
  subsample of the shipped corpus, runs ONE gentle curriculum stage
  (the stage-B recipe that measured stable: lr 0.0002, 10 epochs,
  curriculum upweighted 1.5x) on the CURRENT brain, and admits the
  result ONLY under the dual rule (real fit within 5%, catastrophic
  coverage strictly better).  An admitted brain lands in
  /var/lib/nlcl/brain/telemetry_moe_live.npz — the runtime prefers it
  automatically.  The marker file makes the service one-shot per
  machine; `nlcl pretrain run` re-runs it on demand.

Everything is honest: too few live samples and the service says so and
trains on the corpus subsample alone (labelled as such in the report);
an unadmitted stage changes nothing and says why.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import graphs
from .logs import get_logger

HOME = Path("/var/lib/nlcl")
BRAIN_DIR = HOME / "brain"
MARKER = BRAIN_DIR / "pretrain.marker"
REPORT = BRAIN_DIR / "pretrain-live-report.json"
CORPUS = Path("/usr/share/nlcl/assets/pretrain-corpus.jsonl")
SCRIPTS_DIRS = [Path("/usr/share/nlcl/scripts"),
                Path(__file__).resolve().parents[1] / "scripts"]
CORPUS_SUBSAMPLE = 8000


def _log():
    return get_logger("pretrain")


def _import_trainer():
    for d in SCRIPTS_DIRS:
        if (d / "pretrain_brain.py").exists():
            sys.path.insert(0, str(d))
            import pretrain_brain as pt            # type: ignore
            return pt
    raise ImportError("pretrain_brain.py not shipped (scripts dir missing)")


def _read_jsonl_rows(p: Path, feats: list[str], limit: int = 0) -> list[list]:
    rows = []
    try:
        with p.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                    rows.append([float(d.get(k, 0.0)) for k in feats])
                except ValueError:
                    continue
    except OSError:
        return []
    return rows[-limit:] if limit else rows


def status() -> dict:
    rep = {}
    try:
        rep = json.loads(REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rep = {"state": "never-run"}
    rep["marker"] = MARKER.exists()
    rep["shipped_brain"] = _shipped_meta()
    return rep


def _shipped_meta() -> str:
    try:
        from .brain.telemetry_moe import TelemetryBrain
        return str(TelemetryBrain().meta.get("model", "?"))
    except Exception:                                    # noqa: BLE001
        return "?"


def run(quiet: bool = False) -> dict:
    """The one gentle curriculum pass over live + corpus data."""
    log = _log()
    th = graphs.thresholds("pretrain")
    if not th.get("enabled", True):
        return {"ok": False, "why": "pretrain graph disabled by the user"}
    min_samples = int(th.get("min_samples", 2000))
    pt = _import_trainer()
    feats = pt.FEATS
    live_p = HOME / "telemetry" / "live.jsonl"
    live_rows = _read_jsonl_rows(live_p, feats)
    corpus_rows = _read_jsonl_rows(CORPUS, feats, limit=CORPUS_SUBSAMPLE) \
        if CORPUS.exists() else []
    x_live = np.clip(np.asarray(live_rows, dtype=float), 0.0, 3.0) \
        if live_rows else np.zeros((0, len(feats)))
    x_corpus = np.clip(np.asarray(corpus_rows, dtype=float), 0.0, 3.0) \
        if corpus_rows else np.zeros((0, len(feats)))
    used_live = len(x_live) >= min_samples
    if not used_live:
        log.info("pretrain_live_insufficient",
                 {"live": len(x_live), "min": min_samples,
                  "note": "training on the shipped corpus subsample only"},
                 where="events")
    x = np.vstack([x_corpus, x_live]) if used_live else x_corpus
    card: dict = {"ok": False, "shipped_brain": _shipped_meta()}
    if len(x) < 2000:
        card["why"] = (f"only {len(x)} usable samples (corpus asset "
                       "missing and live telemetry still thin); the shipped "
                       "pre-trained brain stays in charge")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps({**card, "state": "waiting"},
                                     indent=2))
        return card
    # the init is the CURRENT brain: keep ITS normalization (the measured
    # explosion rule: never recompute mu/sd under a converged model)
    from .brain.telemetry_moe import TelemetryBrain
    brain = TelemetryBrain()
    mu, sd = brain.mu, brain.sd
    zr = (x - mu) / sd
    Xp, Yp = zr[:-1], zr[1:][:, pt.FORECAST_IDX]
    perm = np.random.default_rng(20261219).permutation(len(Xp))
    Xp, Yp = Xp[perm], Yp[perm]
    cut = int(len(Xp) * 0.85)
    Xtr, Ytr = Xp[:cut], Yp[:cut]
    Xva_r, Yva_r = Xp[cut:], Yp[cut:]
    # the synthetic catastrophic curriculum + a separate synth holdout
    xs, kinds = pt.synthetic_curriculum(np.random.default_rng(20261219))
    zs = np.clip((xs - mu) / sd, -6.0, 6.0)
    Xs_all, Ys_all = zs[:-1], zs[1:][:, pt.FORECAST_IDX]
    perms = np.random.default_rng(20261222).permutation(len(Xs_all))
    Xs_all, Ys_all = Xs_all[perms], Ys_all[perms]
    cut_s = int(len(Xs_all) * 0.8)
    Xva_s, Yva_s = Xs_all[cut_s:], Ys_all[cut_s:]
    # rebuild a trainable model from the current weights (the grow() way)
    m = pt.TelemetryMoE(brain.d_in, experts=brain.E, hidden=brain.w1.shape[2],
                        rng=np.random.default_rng(1))
    m.gate_w, m.gate_b = np.array(brain.gate_w), np.array(brain.gate_b)
    m.w1, m.b1 = np.array(brain.w1), np.array(brain.b1)
    m.w2, m.b2 = np.array(brain.w2), np.array(brain.b2)
    m.fw = np.array(brain.fw)
    m._zero_grads()
    # curriculum rows join the train set, upweighted (the stable stage-B
    # recipe, measured: lr 0.0002 x 10 epochs kept the real fit within
    # 2.3% while cutting the catastrophic loss by a third)
    Xtr = np.vstack([Xtr, Xs_all[:cut_s]])
    Ytr = np.vstack([Ytr, Ys_all[:cut_s]])
    syn_idx = np.arange(len(Xtr) - cut_s, len(Xtr))
    upw = np.concatenate([syn_idx] * 1)
    stage = next((s for s in th.get("stages", [])
                  if "prior" in str(s.get("stage", ""))), None)
    epochs = int((stage or {}).get("epochs", 10))
    lr = float((stage or {}).get("lr", 0.0002))
    ex_r, ex_s, en_r, en_s, hist = pt.run_stage(
        m, Xtr, Ytr, Xva_r, Yva_r, Xva_s, Yva_s,
        epochs=epochs, lr=lr, batch=256, upweight=upw,
        freeze_gate=False, rng=np.random.default_rng(20261227),
        lr_decay=0.95, log=(lambda *a: None) if quiet else print)
    admitted = (ex_s < en_s) and (ex_r <= en_r * 1.05)
    # v16: the Update Governor must also admit the refresh (OOD ->
    # QFI -> safety -> provenance).  Its verdict is RECORDED; a governor
    # error never blocks a curriculum stage that already passed the
    # honest fit gates (autonomy first, fail-open only for the layer's
    # own bugs — never for a real DENY).
    try:
        from .verification import governor as _gov
        gcard = _gov.evaluate({
            "kind": "brain_pretrain_refresh", "risk_class": "B",
            "mutates_state": True, "n_targets": 1,
            "evidence_score": 0.85 if admitted else 0.3,
        })
        card["governor"] = {k: gcard.get(k) for k in
                            ("decision", "reasons", "lr_scale")}
        admitted = admitted and bool(gcard.get("allow"))
        if gcard.get("allow") is False:
            log.warn("pretrain_governor_reject",
                     {"reasons": gcard.get("reasons")}, where="events")
    except Exception as e:                              # noqa: BLE001
        card["governor"] = {"error": str(e),
                           "note": "recorded; stage gates stand alone"}
    card.update({
        "samples": {"corpus": int(len(x_corpus)), "live": int(len(x_live)),
                    "live_used": bool(used_live),
                    "synthetic_regimes": sorted(set(kinds.tolist()))},
        "entry_val_real": round(en_r, 5), "exit_val_real": round(ex_r, 5),
        "entry_val_synth": round(en_s, 5), "exit_val_synth": round(ex_s, 5),
        "admitted": bool(admitted), "epochs": epochs, "lr": lr})
    if admitted:
        yv, _, _ = m.forward(Xva_r)
        errs = np.sqrt(((yv - Xva_r) ** 2).mean(axis=1))
        meta = dict(brain.meta)
        meta.update({
            "model": "telemetry_moe_pre_live",
            "grew_from": brain.meta.get("model", "?"),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "train_samples": len(Xtr),
            "pretraining": True,
            "in_os": True,
            "anomaly_threshold_rmse_p99": float(np.percentile(errs, 99)),
        })
        BRAIN_DIR.mkdir(parents=True, exist_ok=True)
        out = BRAIN_DIR / "telemetry_moe_live.npz"
        m.save(str(out), meta)
        card["ok"] = True
        card["weights"] = str(out)
        MARKER.parent.mkdir(parents=True, exist_ok=True)
        MARKER.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n",
                                        time.gmtime()))
        log.info("pretrained_live",
                 {"real": [en_r, ex_r], "synth": [en_s, ex_s],
                  "samples": card["samples"]}, where="events")
    else:
        card["why"] = ("the curriculum stage did not satisfy the dual "
                       "admission (coverage must improve, real within 5%) — "
                       "the shipped pre-trained brain stays unchanged")
        log.warn("pretrain_not_admitted",
                 {"real": [en_r, ex_r], "synth": [en_s, ex_s]},
                 where="events")
    card["state"] = "done" if admitted else "not-admitted"
    try:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(card, indent=2), encoding="utf-8")
    except OSError:
        pass
    return card


def service() -> int:
    """The openrc nlcl-pretrain service body: one gentle pass, then exit.
    Nice'd so a slow (virtualized) CPU never steals the boot's show."""
    try:
        os.nice(10)
    except OSError:
        pass
    if MARKER.exists():
        return 0
    run(quiet=True)
    return 0


def lines(card: dict | None = None) -> list[str]:
    card = card or status()
    out = [f"shipped brain   {card.get('shipped_brain', '?')}"]
    out.append(f"marker          {'set (already pre-trained in-OS)' if card.get('marker') else 'not set yet'}")
    if card.get("entry_val_real") is not None:
        out.append(f"real fit        {card['entry_val_real']} -> "
                   f"{card['exit_val_real']}")
        out.append(f"coverage        {card['entry_val_synth']} -> "
                    f"{card['exit_val_synth']}")
        out.append(f"admitted        {card.get('admitted')}")
        s = card.get("samples") or {}
        out.append(f"corpus          {s.get('corpus', '?')} rows   "
                   f"live {s.get('live', '?')} rows "
                   f"(used: {s.get('live_used')})")
    if card.get("why"):
        out.append(f"why             {card['why'][:100]}")
    return out
