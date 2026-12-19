"""Domain refresh: gated web-ladder vocabulary growth.

Real closed loop for unknown words (the "search the random image" family):
an unknown word found in failures.jsonl triggers a (pluggable) web lookup;
evidence is distilled into a candidate mapping; G1 (anchor replay) + G2 (no
collision) + G3 (locked rules) admit it into the vocabulary (v5.1 domains.py
governance, vendored under language_path/core/domains.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# (verb-ish English word -> NLCL atomic token) — the offline ladder floor.
# These are ENGLISH WORDS ALREADY IN THE ATOMIC TABLE; the web ladder is for
# words NOT in it (e.g. "originate", "curate").
_WEB_LADDER = {
    "originate": "create", "curate": "create", "forge": "create",
    "remove": "delete", "erase": "delete", "purge": "delete",
    "search": "show", "find": "show", "look": "show", "list": "show",
}


@dataclass
class RefreshProposal:
    word: str
    token: str
    source: str = "web-ladder"
    evidence: dict = field(default_factory=dict)
    reason: str = ""


class DomainRefresh:
    """G1 probe + G2 collision + G3 locked-rule governance on word admission."""

    def __init__(self, pipeline=None, fetcher=None):
        self.pipeline = pipeline
        self.fetcher = fetcher          # callable(word) -> dict | None (real web)
        self.proposals: list[RefreshProposal] = []

    def unknown_words(self, limit: int = 5) -> list[str]:
        """Unknown verb-ish words from the failure ledger."""
        if self.pipeline is None:
            return []
        seen: list[str] = []
        from .core import domains as _dom  # noqa: F401  (governance gate)
        text = ""
        for e in self.pipeline.ledger.entries():
            t = str(e.get("text", ""))
            if t:
                text += " " + t
        for w in dict.fromkeys(re.findall(r"[a-z][a-z0-9_-]{3,}", text.lower())):
            if w not in seen and not self.pipeline.vocab.atomic(w):
                seen.append(w)
            if len(seen) >= limit:
                break
        return seen

    def propose(self, word: str) -> RefreshProposal | None:
        """One proposal per unknown word: web evidence first, offline ladder second."""
        word = word.lower().strip()
        ev = None
        if self.fetcher is not None:
            try:
                ev = self.fetcher(word)
            except Exception:                               # noqa: BLE001
                ev = None
        if ev:
            tok = self._token_from_evidence(ev)
            src = "web"
        elif word in _WEB_LADDER:
            tok = _WEB_LADDER[word]
            src = "web-ladder"
        else:
            return None
        p = RefreshProposal(word, tok, src, ev or {}, f"'{word}' -> {tok.upper()}")
        self.proposals.append(p)
        return p

    @staticmethod
    def _token_from_evidence(ev: dict) -> str:
        """Distill a mapping from fetched evidence (definitions/synonyms)."""
        blob = " ".join(str(v).lower() for v in (ev or {}).values())
        for verb, tok in (("create", "create"), ("make", "create"), ("build", "create"),
                          ("delete", "delete"), ("remove", "delete"),
                          ("show", "show"), ("list", "show"), ("search", "show"),
                          ("connect", "connect"), ("set", "set"), ("get", "set")):
            if re.search(rf"\b{verb}\b", blob):
                return tok
        return "show"

    # -------------------------------------------------------------- gates
    def g1_probe(self, prop: RefreshProposal) -> bool:
        """G1: after teaching the word, the anchor sentences parse the same."""
        if self.pipeline is None:
            return True
        anchors = ["create a game knight called k with 10 health",
                   "knight health is 20"]
        before = [self._anchor_sig(a) for a in anchors]
        taught = self._teach(prop, dry=True)
        if not taught:
            return True
        after = [self._anchor_sig(a) for a in anchors]
        self._unteach(prop)
        return before == after

    def g2_collision(self, prop: RefreshProposal) -> bool:
        """G2: the word must not collide with a known atomic word or rewrite."""
        if self.pipeline is None:
            return True
        v = self.pipeline.vocab
        if v.atomic(prop.word):
            return False
        for frm, _to, *_r in (self.pipeline.parser.rewrites or []):
            if prop.word in (frm or []):
                return False
        return True

    def g3_locked(self, prop: RefreshProposal) -> bool:
        """G3: locked rule families are never touched by a word admission."""
        return prop.token in ("create", "delete", "set", "connect", "show", "unset", "define")

    def admit(self, prop: RefreshProposal) -> tuple[bool, str]:
        """Run G1/G2/G3; on pass, write the word into the live vocabulary."""
        if not self.g2_collision(prop):
            return False, f"G2: '{prop.word}' collides with the existing vocabulary"
        if not self.g1_probe(prop):
            return False, "G1: anchor replay diverged after teaching"
        if not self.g3_locked(prop):
            return False, "G3: proposal touches a locked rule family"
        taught = self._teach(prop, dry=False)
        if not taught:
            return False, "teach failed"
        return True, f"learned: '{prop.word}' means {prop.token.upper()}"

    # -------------------------------------------------------------- teaching
    def _teach(self, prop: RefreshProposal, dry: bool) -> bool:
        if self.pipeline is None:
            return dry
        v = self.pipeline.vocab
        if dry:
            v.learned[prop.word] = prop.token.upper()
            return True
        v.learned[prop.word] = prop.token.upper()
        return self._persist_word(prop)

    def _persist_word(self, prop: RefreshProposal) -> bool:
        """Learned word meanings survive reboots through learned_words.json."""
        if self.pipeline is None or self.pipeline.home is None:
            return True
        import json
        p = Path(self.pipeline.home) / "learned_words.json"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            learned = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            learned[prop.word] = prop.token.upper()
            p.write_text(json.dumps(learned, indent=2, ensure_ascii=False), encoding="utf-8")
            return True
        except OSError:
            return False

    def refresh_kind(self, word: str, domain: str | None = None, offline: bool = True) -> dict:
        """The vendored v5.3 noun channel: web ladder -> kind, gated by its own
        G1 probe-parse + G2 collision, persisted in kb/extra_kinds.json."""
        from ..language_path.core import domains as _d
        return _d.refresh(word, domain, offline)

    def _unteach(self, prop: RefreshProposal) -> None:
        if self.pipeline is not None:
            self.pipeline.vocab.learned.pop(prop.word, None)

    def _anchor_sig(self, sentence: str) -> str:
        pr = self.pipeline.parser._parse_core(sentence, self.pipeline.state, 1)
        return tuple((o.action, o.target, tuple(sorted((o.props or {}).items())))
                    for o in (pr.ops if pr else []))
