"""Ring 2 — Adaptive Multi-Source Retrieval (`retriever.py`).

The heterogeneous source matrix (v3.1), tiered and re-ordered per word by
the metacognitive memory:

    L1 authoritative lexicons   dictionaryapi, wiktionary, wordnet
    L2 technical/encyclopedic   wikipedia (+ search), wiktionary search, datamuse
    L3 engineering/code          stackoverflow, github
    L4 general web (fallback)   duckduckgo instant answers, duckduckgo HTML,
                                 bing HTML — with the DEEP FETCH mandate

Autonomous failover: a tier's sources are queried CONCURRENTLY (bounded
pool); if a tier produces no usable evidence the loop cascades to the next
tier by itself.  Search snippets are never accepted as evidence: every L4
result URL is deep-fetched and the exact definition sentences extracted.

The built-in seed/offline cache answers before any network is touched, so
sandboxed runs stay deterministic.  Every ask (and every silence) is fed
back into `meta_memory.json`.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

from .models import Evidence

SOURCE_TIERS: dict[str, list[str]] = {
    "L1": ["dictionaryapi", "wiktionary", "wordnet"],
    "L2": ["wikipedia", "wikipedia_search", "wiktionary_search", "datamuse"],
    "L3": ["stackoverflow", "github"],
    "L4": ["duckduckgo", "duckduckgo_html", "bing"],
}
TIER_OF: dict[str, str] = {name: tier for tier, names in SOURCE_TIERS.items()
                            for name in names}

_MAX_WORKERS = 6          # the async semaphore: max concurrent connections
_WALL_BUDGET = 12.0       # seconds per research attempt
_DEEP_FETCH_PAGES = 2     # L4 result pages actually fetched per query


class AdaptiveRetriever:
    """Ring 2: ask the matrix, with failover and the deep-fetch mandate."""

    def __init__(self, researcher, metacognition, out=None):
        self.researcher = researcher          # nlcl.autonomy.webresearch.WebResearcher
        self.meta = metacognition
        self.out = out or (lambda *_: None)

    # ---------------------------------------------------------------- api
    def execute(self, word: str, hypothesis, bucket: str,
                phrases: list[str] | None = None) -> list[Evidence]:
        """Retrieve evidence for one hypothesis of one word."""
        w = word.strip().lower()
        if not w:
            return []
        t0 = time.time()
        # ---- baked-in knowledge first (deterministic offline path)
        cached = self._cache_or_seed(w)
        if cached:
            return [cached]
        if self.researcher.offline:
            return []
        queries = hypothesis.queries or [w]
        order = hypothesis.source_order or [s for tier in SOURCE_TIERS.values()
                                            for s in tier]
        budget = max(1, hypothesis.budget)
        evidence: list[Evidence] = []
        # ---- tier cascade: ask a tier concurrently, fail over autonomously
        for tier in ("L1", "L2", "L3", "L4"):
            if time.time() - t0 > _WALL_BUDGET or budget <= 0:
                break
            names = [n for n in SOURCE_TIERS[tier]
                     if n in order or not order] or SOURCE_TIERS[tier]
            names = self.meta.order_sources(bucket, names)
            if tier == "L4":
                got = self._tier_l4(w, queries, bucket, budget)
            else:
                got = self._tier_api(w, names, tier, bucket, budget,
                                     queries if tier == "L3" else None)
            for ev in got:
                budget -= 1
            evidence.extend(got)
            if any(e.answered for e in evidence) and tier in ("L1", "L2", "L3"):
                break                      # a real dictionary answered; done
        # ---- compound evidence: 'shuttle' alone may be unknown while
        # 'space shuttle' is a well-defined concept — research the phrase
        if not any(e.answered for e in evidence) and phrases:
            for phrase in phrases[:2]:
                got = self._tier_api(phrase, self.meta.order_sources(
                    bucket, SOURCE_TIERS["L1"]), "L1", bucket, budget, None)
                if not any(e.answered for e in got):
                    got = self._tier_api(phrase, self.meta.order_sources(
                        bucket, SOURCE_TIERS["L2"]), "L2", bucket, budget, None)
                if any(e.answered for e in got):
                    for ev in got:         # the evidence belongs to the word
                        ev.word = w
                    evidence.extend(got)
                    break
        evidence = [e for e in evidence if e is not None]
        answered = [e for e in evidence if e.answered]
        if answered:
            self._remember(w, answered)     # deterministic retries
        return evidence

    # ------------------------------------------------------------ tiers
    def _tier_api(self, word: str, names: list[str], tier: str, bucket: str,
                  budget: int, queries: list[str] | None) -> list[Evidence]:
        """Ask the tier's API sources concurrently; return their evidence."""
        names = names[:max(1, budget)]

        def ask(name: str) -> Evidence:
            self.meta.record_ask(bucket, name)
            try:
                if queries:                     # L3: the expanded query matters
                    q = queries[0] if name in ("stackoverflow", "github") else word
                    hit = getattr(self.researcher, f"_from_{name}")(q)
                else:
                    q = word
                    hit = getattr(self.researcher, f"_from_{name}")(q)
            except Exception:
                hit = None
            if hit is not None and hit.meanings:
                self.meta.record_hit(bucket, name)
                return Evidence(source=name, tier=tier, word=word,
                                meanings=hit.meanings)
            return Evidence(source=name, tier=tier, word=word, failed=True)

        with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(names) or 1)) as ex:
            return list(ex.map(ask, names))

    def _tier_l4(self, word: str, queries: list[str], bucket: str,
                 budget: int) -> list[Evidence]:
        """The open-web fallback: search, then DEEP FETCH the result pages —
        a snippet is never evidence, the page's own definition sentences are."""
        if budget <= 0:
            return []
        self.out(f"[research] {word}: deep-searching the open web (L4) ...")
        urls = self._search_result_links(queries[0])
        for q in queries[1:2]:
            urls += self._search_result_links(q)
        urls = [u for u in dict.fromkeys(urls) if u][:_DEEP_FETCH_PAGES]
        if not urls:
            for name in ("duckduckgo", "duckduckgo_html", "bing"):
                self.meta.record_ask(bucket, name)
            return [Evidence(source="duckduckgo_html", tier="L4", word=word,
                            failed=True)]
        pages = self._deep_fetch_all(urls)
        for u in urls:
            self.meta.record_ask(bucket, u.split("/")[2] if "/" in u else u)
        evidence = []
        for (url, text) in pages:
            defs = self._extract_definitions(text, word)
            if defs:
                self.out(f"[research] {word}: deep fetch {url[:60]} -> "
                         f"{len(defs)} definition sentence(s)")
                evidence.append(Evidence(source="web_page", tier="L4", word=word,
                                         url=url, deep_fetched=True,
                                         meanings=[{"pos": "", "defs": defs,
                                                    "syns": []}]))
        if not evidence:
            return [Evidence(source="web_page", tier="L4", word=word, failed=True)]
        return evidence

    # ------------------------------------------------------- deep fetch
    def _search_result_links(self, query: str) -> list[str]:
        """Result URLs of the open-web search engines (no key, no cookies)."""
        import urllib.parse
        urls: list[str] = []
        try:
            page = self.researcher._fetch(
                self.researcher.endpoints["duckduckgo_html"].format(
                    w=urllib.parse.quote_plus(query)))
            for href in re.findall(r'href="([^"]+)"', page or ""):
                if href.startswith("http") and "duckduckgo.com" not in href:
                    urls.append(href)
        except Exception:
            pass
        if not urls:
            try:
                page = self.researcher._fetch(
                    self.researcher.endpoints["bing"].format(
                        w=urllib.parse.quote_plus(query)))
                for href in re.findall(r'<h2><a[^>]+href="([^"]+)"', page or ""):
                    if href.startswith("http"):
                        urls.append(href)
            except Exception:
                pass
        return urls[:6]

    def _deep_fetch_all(self, urls: list[str]) -> list[tuple[str, str]]:
        """Fetch pages concurrently (bounded pool, hard per-request timeout)."""
        def fetch(url: str):
            try:
                text = self.deep_fetch(url)
            except Exception:
                text = ""
            return url, text
        with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(urls) or 1)) as ex:
            return list(ex.map(fetch, urls))

    def deep_fetch(self, url: str) -> str:
        """Fetch a URL and return its readable text (the L4 mandate)."""
        return self.researcher.deep_fetch(url)

    @staticmethod
    def _extract_definitions(text: str, word: str) -> list[str]:
        """Exact definition sentences out of a deep-fetched page."""
        if not text:
            return []
        w = word.lower()
        out = []
        for raw in re.split(r"(?<=[.!?])\s+", text):
            s = raw.strip()
            if not (20 < len(s) <= 300):
                continue
            low = s.lower()
            if w not in low:
                continue
            if re.search(rf"\b{re.escape(w)}\b\s+(is|are|refers? to|means?|"
                         rf"describes?|denotes?)\b", low) \
                    or re.match(rf"^{re.escape(w)}\b *[::-]", low) \
                    or re.search(rf"\b{re.escape(w)}\b[^.]*\b(defined as|"
                                 rf"known as|called)\b", low):
                out.append(s[:240])
            if len(out) >= 3:
                break
        return out

    # ------------------------------------------------------------- cache
    def _cache_or_seed(self, word: str) -> Evidence | None:
        cache = self.researcher.cache or {}
        if word in cache:
            return Evidence(source="cache", tier="cache", word=word,
                            meanings=cache[word]["meanings"])
        from ..webresearch import SEED_CACHE
        if word in SEED_CACHE:
            return Evidence(source="offline", tier="offline", word=word,
                            meanings=SEED_CACHE[word]["meanings"])
        return None

    def _remember(self, word: str, answered: list[Evidence]) -> None:
        """Store the merged answer so retries and future boots are local."""
        meanings: list[dict] = []
        for ev in answered:
            meanings.extend(ev.meanings)
        merged = self.researcher._merge(meanings)
        if merged:
            self.researcher.cache[word] = {"meanings": merged}
