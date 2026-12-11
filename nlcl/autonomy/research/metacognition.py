"""Metacognitive memory (`meta_memory.json`): knowing what it knows.

The ARL does not search blindly.  Between research events it maintains:

    source_reliability   per inferred domain bucket, a Beta-style count of
                         (hits, asks) per source, blended with tier priors —
                         "for embedded words, wikipedia works, dictionaryapi
                         does not; route the L2 tier first"
    failed_hypotheses    per word, the hypotheses that already died on a
                         gate ("noun failed G4") — Ring 1 demotes them
    negative_cache       words whose research failed N times (negative
                         samples): future encounters skip research entirely
                         until the entry expires (TTL) or :forget clears it

Persistence: ~/.nlcl/meta_memory.json (NLCL_META_FILE relocates it).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

# priors per source name (before any evidence): tier-informed starting points
PRIOR_RELIABILITY: dict[str, float] = {
    # L1 authoritative lexicons
    "dictionaryapi": 0.75, "wiktionary": 0.70, "wordnet": 0.80,
    # L2 technical / encyclopedic
    "wikipedia": 0.85, "wikipedia_search": 0.70, "wiktionary_search": 0.65,
    "datamuse": 0.60,
    # L3 engineering / code
    "stackoverflow": 0.80, "github": 0.60,
    # L4 general web (fallback only)
    "duckduckgo": 0.50, "duckduckgo_html": 0.40, "bing": 0.35,
    # local, never-fail tiers
    "cache": 1.0, "offline": 1.0,
}
_SMOOTHING = 5.0            # pseudo-asks of the prior
_NEGATIVE_TTL = 24 * 3600    # a negative sample blocks re-research for a day
_NEGATIVE_STRIKES = 3        # ...after this many failed research sessions


class MetacognitiveMemory:
    """The persistent 'where to look and what already failed' memory."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            path = os.environ.get("NLCL_META_FILE") \
                or str(Path.home() / ".nlcl" / "meta_memory.json")
        self.path = Path(path)
        self.data: dict = {"source_reliability": {}, "failed_hypotheses": {},
                            "negative_cache": {}}
        self.load()

    # ------------------------------------------------------------- io
    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {
                        "source_reliability": loaded.get("source_reliability", {}) or {},
                        "failed_hypotheses": loaded.get("failed_hypotheses", {}) or {},
                        "negative_cache": loaded.get("negative_cache", {}) or {},
                    }
            except Exception:
                pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, indent=1, ensure_ascii=False),
                encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------- source reliability
    def reliability(self, bucket: str, source: str) -> float:
        """Blended reliability in [0,1]: prior + observed (hits, asks)."""
        counts = self.data["source_reliability"].get(bucket, {}) \
            .get(source, [0, 0])
        hits, asks = counts[0], counts[1]
        prior = PRIOR_RELIABILITY.get(source, 0.5)
        return (hits + _SMOOTHING * prior) / (asks + _SMOOTHING)

    def order_sources(self, bucket: str, sources: list[str]) -> list[str]:
        """Metacognitive routing: order candidate sources by reliability."""
        return sorted(sources, key=lambda s: -self.reliability(bucket, s))

    def record_ask(self, bucket: str, source: str) -> None:
        slot = self.data["source_reliability"].setdefault(bucket, {})
        counts = slot.setdefault(source, [0, 0])
        counts[1] += 1

    def record_hit(self, bucket: str, source: str) -> None:
        counts = self.data["source_reliability"].setdefault(bucket, {}) \
            .setdefault(source, [0, 0])
        counts[0] += 1
        counts[1] += 1

    def reinforce_success(self, bucket: str, sources: list[str]) -> None:
        """Sources whose evidence fed a COMMITTED proposal become more
        reliable for this bucket; sources that were asked and stayed silent
        were already counted as asks."""
        for s in sources:
            self.record_hit(bucket, s)
        self.save()

    def record_failure(self, bucket: str, sources: list[str]) -> None:
        """A failed research session: answering sources lose standing
        (they produced evidence that did not survive the gates)."""
        for s in sources:
            slot = self.data["source_reliability"].setdefault(bucket, {})
            counts = slot.setdefault(s, [0, 0])
            counts[1] += 1          # an ask that ended in failure
        self.save()

    # ------------------------------------------- hypotheses & failures
    def fail_hypothesis(self, word: str, pos: str, reason: str) -> None:
        """Remember that this POS hypothesis for this word already failed."""
        key = f"{pos}_hypothesis_failed_{reason}"
        lst = self.data["failed_hypotheses"].setdefault(word, [])
        if key not in lst:
            lst.append(key)
        self.save()

    def failed_for(self, word: str) -> list[str]:
        return list(self.data["failed_hypotheses"].get(word, []))

    def clear_failures(self, word: str) -> None:
        self.data["failed_hypotheses"].pop(word, None)

    # -------------------------------------------------- negative cache
    def log_negative(self, word: str, reason: str = "") -> None:
        """A research session ended unlearnable: count a strike; after
        _NEGATIVE_STRIKES strikes the word becomes a negative sample and
        future encounters skip research until the TTL expires."""
        rec = self.data["negative_cache"].setdefault(
            word, {"count": 0, "reasons": []})
        rec["count"] = rec.get("count", 0) + 1
        rec["ts"] = time.time()
        rec["reasons"] = (rec.get("reasons") or [])[-2:] + [reason or "unlearnable"]
        if rec["count"] >= _NEGATIVE_STRIKES:
            rec["until"] = time.time() + _NEGATIVE_TTL
            rec["negative_sample"] = True
        self.save()

    def negative_strikes(self, word: str) -> int:
        return int(self.data["negative_cache"].get(word, {}).get("count", 0))

    def is_known_negative(self, word: str) -> bool:
        rec = self.data["negative_cache"].get(word)
        if not rec:
            return False
        until = rec.get("until") or 0
        if until and time.time() < until:
            return True
        if until and time.time() >= until:
            # the TTL expired: allow research again, keep the history count
            rec.pop("until", None)
            rec["negative_sample"] = False
            self.save()
        return False

    def negative_reason(self, word: str) -> str:
        rec = self.data["negative_cache"].get(word, {})
        reasons = rec.get("reasons") or [""]
        until = rec.get("until")
        ttl = ""
        if until:
            import datetime
            ttl = f" until {datetime.datetime.fromtimestamp(until):%Y-%m-%d %H:%M}"
        return f"{reasons[-1]}{ttl}" if reasons else ""

    # --------------------------------------------------------- :forget
    def forget(self, word: str) -> None:
        """Clear every trace of a word (ledger removal calls this too)."""
        changed = False
        for key in ("failed_hypotheses", "negative_cache"):
            if word in self.data[key]:
                self.data[key].pop(word)
                changed = True
        if changed:
            self.save()

    # -------------------------------------------------------- reporting
    def status_lines(self) -> list[str]:
        out = []
        rel = self.data["source_reliability"]
        if rel:
            out.append("   learned source reliability (bucket: source=p Hits/Asks):")
            for bucket in sorted(rel):
                row = ", ".join(
                    f"{s}={self.reliability(bucket, s):.2f}"
                    f" ({c[0]}/{c[1]})"
                    for s, c in sorted(rel[bucket].items(),
                                       key=lambda kv: -self.reliability(bucket, kv[0]))[:6])
                out.append(f"     {bucket:<10} {row}")
        else:
            out.append("   no learned source reliability yet "
                       "(tier priors are in use)")
        failed = self.data["failed_hypotheses"]
        if failed:
            shown = "; ".join(f"{w}: {', '.join(v[:2])}"
                              for w, v in list(sorted(failed.items()))[:6])
            out.append(f"   failed hypotheses remembered: {shown}")
        neg = [w for w, r in self.data["negative_cache"].items()
               if self.is_known_negative(w)]
        if neg:
            out.append(f"   negative samples (research skipped): {', '.join(sorted(neg))}")
        return out
