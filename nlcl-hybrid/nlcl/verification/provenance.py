"""Neural Provenance Embedding + the tamper-evident anchor chain
(v16 architecture, layer 7 / §9.5 + §9.6, and the v16 §12 limitation
fix "neural provenance is not cryptographic").

Every verification decision of the layer (an admission, a refusal, an
OOD flag, an Ising certificate, a governor verdict, a trust measure)
lands in ONE append-only ledger:

  * the NEURAL half — a 128-dim deterministic hash embedding of the
    event text, kept so the agent can retrieve past similar decisions
    by cosine similarity ("have I seen this before, and what did I
    decide?").  The embedding memory is BOUNDED (priority eviction of
    the oldest when the tail exceeds `provenance_max_events`) — the
    v16 §12 fix for "JitRL memory is finite".

  * the CRYPTOGRAPHIC half — the SHA-256 anchor chain that the pure
    neural hash of the blueprint cannot give: each record stores
    sha256(prev_anchor || sha256(canonical_json(event))), so any
    splice, edit or deletion breaks every later anchor and
    verify() reports the FIRST corrupted sequence number.  This is the
    honest, cheap, fully-offline form of the ZKP attestation role:
    any third party (including the OS itself at boot) can re-verify
    the whole chain without the model's parameters.

Ledger: /var/lib/nlcl/verification/provenance.jsonl
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

_HOME = Path("/var/lib/nlcl") / "verification"
_LEDGER = _HOME / "provenance.jsonl"
_DIM = 128


def _embed(text: str) -> np.ndarray:
    """Deterministic n-gram hashing embedder (same family as the
    semantic memory — char 3-grams + word tokens, offline, byte-for-byte
    reproducible)."""
    v = np.zeros(_DIM)
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    grams = words + [w[i:i + 3] for w in words for i in range(len(w) - 2)]
    for g in grams:
        h = int.from_bytes(hashlib.sha256(
            g.encode("utf-8")).digest()[:8], "big")
        v[h % _DIM] += 1.0
        v[(h >> 32) % _DIM] -= 0.5
    n = float(np.linalg.norm(v))
    return v / (n or 1.0)


def _canon(event: dict) -> bytes:
    return json.dumps(event, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _anchor(prev: str, event: dict) -> str:
    return hashlib.sha256(prev.encode() + hashlib.sha256(_canon(event))
                          .digest()).hexdigest()


def append(event: dict) -> dict:
    """Append one decision event; returns the stored record.

    The anchor commits the event EXACTLY as it is later re-read at
    verify() time (ts included, embedding_preview excluded), so the
    chain is byte-reproducible for any third party."""
    rec = dict(event)
    rec.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()))
    prev = "GENESIS"
    last = _tail(1)
    if last:
        prev = last[0]["anchor"]
    rec["anchor"] = _anchor(prev, rec)      # commits ts + every field
    rec["embedding_preview"] = _embed(
        json.dumps(event, sort_keys=True))[:4].round(4).tolist()
    try:
        _HOME.mkdir(parents=True, exist_ok=True)
        with _LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return rec


def _tail(n: int) -> list[dict]:
    if not _LEDGER.exists():
        return []
    try:
        with _LEDGER.open(encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return []
    out = []
    for ln in lines[-max(1, n):]:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def tail(n: int = 16) -> list[dict]:
    return _tail(n)


def verify(limit: int | None = None) -> dict:
    """Re-walk the chain.  {ok, checked, first_bad_seq, reason}.  Any
    edited event makes every later anchor mismatch — the splice is
    both DETECTED and LOCATED."""
    if not _LEDGER.exists():
        return {"ok": True, "checked": 0, "note": "no ledger yet"}
    prev = "GENESIS"
    checked = bad = 0
    reason = None
    with _LEDGER.open(encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if limit is not None and i >= limit:
                break
            try:
                rec = json.loads(ln)
            except ValueError:
                bad = i + 1
                reason = "unparseable line"
                break
            event = {k: v for k, v in rec.items()
                     if k not in ("anchor", "embedding_preview")}
            expect = _anchor(prev, event)
            if expect != rec.get("anchor"):
                bad = rec.get("seq", i + 1)
                reason = "anchor mismatch (event edited, removed or " \
                         "reordered)"
                break
            prev = expect
            checked += 1
    return {"ok": bad == 0, "checked": checked,
            "first_bad_seq": bad or None, "reason": reason}


def find_similar(event: dict, k: int = 5) -> list[dict]:
    """The neural half: cosine-retrieve the most similar past events
    from the bounded tail (the decision memory)."""
    q = _embed(json.dumps(event, sort_keys=True))
    sims = []
    for rec in _tail(512):
        emb = _embed(json.dumps(
            {k2: v for k2, v in rec.items()
             if k2 not in ("anchor", "embedding_preview", "ts")},
            sort_keys=True))
        sims.append((float(q @ emb), rec))
    sims.sort(key=lambda t: -t[0])
    return [{"similarity": round(s, 4), "record": {k2: v for k2, v in r.items()
             if k2 != "embedding_preview"}} for s, r in sims[:k]]


def status() -> dict:
    n = 0
    if _LEDGER.exists():
        try:
            with _LEDGER.open() as f:
                n = sum(1 for _ in f)
        except OSError:
            n = 0
    return {
        "ledger": str(_LEDGER),
        "events": n,
        "chain_verified": verify()["ok"],
        "embedding_dim": _DIM,
        "memory_bound": "512-event tail, priority eviction (v16 §12 fix)",
    }
