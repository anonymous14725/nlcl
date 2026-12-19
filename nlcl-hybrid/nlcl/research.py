"""The OS-level autonomous research plane (v11 — limitation removal #6b).

v10 shipped the web-research ladder only as the language-path's offline
seed cache. v11 makes research a standing capability of the OS:

  * the REAL source ladder (WebResearcher: dictionaryapi, wiktionary,
    wikipedia, datamuse, duckduckgo instant answers + html, bing,
    stackoverflow, github — every one keyless, every one really fetched)
  * an agenda file the user (or the daemon) feeds with topics:
    /var/lib/nlcl/research/agenda.txt — one topic per line
  * real evidence cards: query, live/offline status, per-word meanings,
    deep page fetches with readable text, citations (source + URL),
    evidence grading (E1 direct definition / E2 search snippet / E3
    related text / E4 cache), confidence
  * everything is distilled into the SemanticMemory vector store
    (Layer 2's real index) so later cycles can retrieve it offline
  * every research run is signed into the structured logs and the event
    bus (Workbench research panel), and appends to a persistent
    research-history JSONL with full citations

Offline behaviour is declared, not hidden: without network the run says
`offline` in its card, serves only the baked-in seed cache + the
semantic-memory recall path, and never pretends a page was fetched.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .logs import get_logger

DEFAULT_HOME = Path("/var/lib/nlcl")


def _researcher():
    """The REAL ladder, exactly as the language path uses it."""
    from .language_path.core.autonomy.webresearch import WebResearcher
    return WebResearcher()


def _semantic(home: Path):
    from .brain.semantic_memory import SemanticMemory
    p = home / "research" / "memory.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return SemanticMemory(p)


# --------------------------------------------------------------- evidence
@dataclass
class Citation:
    source: str            # wikipedia | wiktionary | dictionaryapi | ...
    kind: str              # definition | snippet | page | cache | offline
    text: str
    url: str = ""
    grade: str = "E2"       # E1 definition | E2 snippet | E3 page text | E4 cache

    def to_dict(self) -> dict:
        return {"source": self.source, "kind": self.kind, "text": self.text,
                "url": self.url, "grade": self.grade}


@dataclass
class ResearchCard:
    query: str
    started: float
    online: bool = False
    words: list[dict] = field(default_factory=list)      # per-word meanings
    citations: list[dict] = field(default_factory=list)
    key_findings: list[str] = field(default_factory=list)
    confidence: float = 0.0
    indexed_memories: int = 0
    wall_s: float = 0.0
    topic: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query, "online": self.online, "topic": self.topic,
            "words": self.words, "citations": self.citations,
            "key_findings": self.key_findings,
            "confidence": round(self.confidence, 3),
            "indexed_memories": self.indexed_memories,
            "wall_s": round(self.wall_s, 2),
            "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def lines(self) -> list[str]:
        out = [f"research: '{self.query}'  online={self.online} "
               f"confidence={self.confidence:.2f}  "
               f"citations={len(self.citations)}"]
        for f in self.key_findings[:6]:
            out.append("  * " + f[:100])
        for c in self.citations[:4]:
            tag = f"[{c['source']}/{c['grade']}]" + (f" {c['url']}" if c["url"] else "")
            out.append(f"  {tag} {c['text'][:90]}")
        if not self.citations:
            out.append("  (no online evidence — offline recall only)")
        return out


# --------------------------------------------------------------- the plane
class ResearchPlane:
    """Agenda-driven real web research, wired into the OS."""

    def __init__(self, home: Path | str = DEFAULT_HOME, log_dir=None):
        self.home = Path(home)
        (self.home / "research").mkdir(parents=True, exist_ok=True)
        self.agenda = self.home / "research" / "agenda.txt"
        self.history = self.home / "research" / "history.jsonl"
        if not self.agenda.exists():
            self.agenda.write_text(
                "# NLCL research agenda — one topic per line.\n"
                "# The daemon researches these when online and idle.\n"
                "operating system kernel design\n"
                "mixture of experts machine learning\n")
        self.log = get_logger("research", log_dir)
        self.mem = _semantic(self.home)

    # ------------------------------------------------------------ one run
    def research(self, query: str, *, deep: bool = True) -> ResearchCard:
        card = ResearchCard(query=query, started=time.time(),
                            topic=query[:80])
        r = _researcher()
        words = [w.strip().lower() for w in
                 query.replace(",", " ").split() if len(w.strip()) > 2][:6]
        if not words:
            words = [query.strip().lower()[:32] or "topic"]
        for w in words:
            hit = r.research(w)
            if hit is None:
                card.words.append({"word": w, "source": "none"})
                continue
            card.online = card.online or hit.source not in ("offline", "cache")
            m0 = hit.meanings[0] if hit.meanings else {}
            card.words.append({
                "word": w, "source": hit.source,
                "pos": m0.get("pos", ""), "defs": m0.get("defs", [])[:3],
                "syns": m0.get("syns", [])[:6]})
            grade = ("E1" if hit.source in ("dictionaryapi", "wiktionary",
                                            "wikipedia", "datamuse")
                     else "E4" if hit.source in ("offline", "cache") else "E2")
            url = ""
            if hit.source == "wikipedia":
                url = f"https://en.wikipedia.org/wiki/{w.replace(' ', '_')}"
            elif hit.source == "wiktionary":
                url = f"https://en.wiktionary.org/wiki/{w.replace(' ', '_')}"
            for d in m0.get("defs", [])[:2]:
                if d.strip():
                    card.citations.append(Citation(
                        source=hit.source, kind="definition", text=d.strip(),
                        url=url, grade=grade).to_dict())
                    card.key_findings.append(f"{w}: {d.strip()}")
        # a deep fetch of the best encyclopedia-grade page (L4 evidence)
        if deep and card.online:
            for w in words:
                page = ""
                url = ""
                try:
                    r2 = _researcher()
                    r2.offline = False
                    data = r2._get(r2.endpoints["wikipedia"].format(
                        w=w.replace(" ", "%20"))) or {}
                    if isinstance(data, dict) and data.get("extract"):
                        page = data.get("extract", "")
                        url = (data.get("content_urls") or {}).get(
                            "desktop", {}).get("page", "")
                    if not page:
                        data = r2._get(r2.endpoints["wikipedia_search"].format(
                            w=w.replace(" ", "+"))) or {}
                        hits = (data.get("query") or {}).get("search") or []
                        if hits:
                            t = hits[0].get("title", "")
                            page = r2.deep_fetch(
                                f"https://en.wikipedia.org/wiki/"
                                f"{t.replace(' ', '_')}")
                            url = f"https://en.wikipedia.org/wiki/" \
                                  f"{t.replace(' ', '_')}"
                except Exception:                              # noqa: BLE001
                    page = ""
                if page:
                    card.citations.append(Citation(
                        source="wikipedia", kind="page", text=page[:1200],
                        url=url, grade="E3").to_dict())
                    card.key_findings.append(
                        f"{w} (page): " + " ".join(page.split())[:140])
                    break
        # distil into the vector store (real index, offline recall later)
        n0 = len(self.mem)
        self.mem.insert("research-query",
                        query + " " + " ".join(card.key_findings)[:2000],
                        meta={"topic": card.topic,
                              "at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                  time.gmtime())})
        for c in card.citations:
            self.mem.insert("research-citation",
                            c["source"] + " " + c["text"][:400],
                            meta={"url": c.get("url", ""), "grade": c["grade"],
                                  "topic": card.topic})
        card.indexed_memories = len(self.mem) - n0
        n_ev = sum(1 for c in card.citations if c["grade"] in ("E1", "E3"))
        n_e2 = sum(1 for c in card.citations if c["grade"] == "E2")
        card.confidence = min(1.0, 0.25 * n_ev + 0.1 * n_e2 + (0.15 if card.online else 0.0))
        card.wall_s = time.time() - card.started
        self._record(card)
        return card

    # ------------------------------------------------------------ agenda
    def pop_agenda_topic(self) -> str | None:
        try:
            lines = [ln.strip() for ln in
                     self.agenda.read_text(encoding="utf-8").splitlines()]
        except OSError:
            return None
        topics = [ln for ln in lines if ln and not ln.startswith("#")]
        if not topics:
            return None
        return topics[0]

    def agenda_size(self) -> int:
        try:
            lines = [ln.strip() for ln in
                     self.agenda.read_text(encoding="utf-8").splitlines()]
            return len([ln for ln in lines if ln and not ln.startswith("#")])
        except OSError:
            return 0

    # ------------------------------------------------------------ recall
    def recall(self, query: str, k: int = 5) -> list[dict]:
        """Offline associative recall — declared as what it is."""
        return self.mem.search(query, k=k)

    # ------------------------------------------------------------ records
    def _record(self, card: ResearchCard) -> None:
        d = card.to_dict()
        self.log.info("run", {"query": d["query"], "online": d["online"],
                              "citations": len(d["citations"]),
                              "confidence": d["confidence"],
                              "memories": d["indexed_memories"],
                              "wall_s": d["wall_s"]}, where="events")
        try:
            with self.history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
        except OSError:
            pass

    def status(self) -> dict:
        return {"agenda": self.agenda_size(),
                "memories": len(self.mem),
                "history": self._history_len()}

    def _history_len(self) -> int:
        try:
            return sum(1 for _ in self.history.open("r", encoding="utf-8"))
        except OSError:
            return 0


def run_one(query: str, home: Path | str = DEFAULT_HOME,
            log_dir=None) -> ResearchCard:
    return ResearchPlane(home, log_dir).research(query)
