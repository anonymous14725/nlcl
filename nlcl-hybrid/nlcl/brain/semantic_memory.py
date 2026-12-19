"""Semantic Memory — Layer 2's vector store (v9.0 §3, Layer 2).

Stores embeddings of USB device descriptors, driver snippets, API notes
and past interactions, and retrieves them by cosine similarity.  The
encoder is a deterministic n-gram hash embedder (no external model), so
the memory works offline and is reproducible byte-for-byte — the same
"offline semantic understanding" claim of Layer 2, at honest scale.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

_DIM = 256


def embed(text: str) -> np.ndarray:
    """Deterministic n-gram hashing embedder (char 3-grams + word tokens)."""
    v = np.zeros(_DIM)
    words = re.findall(r"[a-z0-9]+", text.lower())
    grams: list[str] = []
    for w in words:
        grams.append(w)
        grams.extend(w[i:i + 3] for i in range(max(0, len(w) - 2)))
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(),
                            "big")
        v[h % _DIM] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class SemanticMemory:
    """A tiny vector DB: insert((kind, text, meta)) -> top-k cosine hits."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []
        self.vecs: list[np.ndarray] = []
        if self.path and self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    self.items.append(rec)
                    self.vecs.append(embed(rec["text"]))

    def insert(self, kind: str, text: str, meta: dict | None = None) -> int:
        rec = {"kind": kind, "text": text,
               "meta": meta or {}, "id": len(self.items)}
        self.items.append(rec)
        self.vecs.append(embed(text))
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec["id"]

    def search(self, query: str, k: int = 5,
               kind: str | None = None) -> list[dict]:
        if not self.items:
            return []
        q = embed(query)
        V = np.vstack([v for v, it in zip(self.vecs, self.items)
                       if kind is None or it["kind"] == kind])
        cand = [(i, it) for i, (v, it) in enumerate(zip(self.vecs, self.items))
                if kind is None or it["kind"] == kind]
        if not cand:
            return []
        sims = V @ q
        order = np.argsort(sims)[::-1][:k]
        out = []
        for j in order:
            i, it = cand[j]
            out.append({"item": it, "score": round(float(sims[j]), 4)})
        return out

    def __len__(self) -> int:
        return len(self.items)
