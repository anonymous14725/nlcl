"""Ring 1 — Autonomous Planning & Metacognition (`planner.py`).

Decides HOW to search before anything leaves the machine:

* hypothesis generation from morphology (suffix priors) and the context
  sentence (determiner before the word -> noun; sentence-initial before a
  determiner -> verb; after is/seems -> adjective; ...), with every failed
  hypothesis remembered in meta_memory DEMOTED
* metacognitive routing: which domain bucket the word lives in, and the
  per-source reliability the memory has learned for that bucket
* dynamic query expansion: headword, "define X", "X <domain> definition",
  compound windows around the word
* budget allocation: how many API calls this hypothesis may spend
"""
from __future__ import annotations

import re

from .models import Hypothesis

_STOP = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "by", "or",
         "and", "is", "are", "be", "was", "were", "it", "its", "as", "at",
         "into", "from", "not", "but", "can", "may", "will", "must", "should",
         "could", "would", "this", "that", "every", "each", "called", "named"}

# morphology priors: suffix -> (pos, weight)
_SUFFIXES = [
    ("tion", "noun", 2.0), ("sion", "noun", 2.0), ("ment", "noun", 2.0),
    ("ness", "noun", 2.0), ("ity", "noun", 1.8), ("ship", "noun", 1.8),
    ("ance", "noun", 1.8), ("ence", "noun", 1.8), ("ism", "noun", 1.6),
    ("ery", "noun", 1.6), ("logy", "noun", 2.0), ("graphy", "noun", 2.0),
    ("scope", "noun", 1.6), ("meter", "noun", 1.6),
    ("ize", "verb", 2.0), ("ise", "verb", 2.0), ("ate", "verb", 1.8),
    ("ify", "verb", 2.0), ("ed", "verb", 1.2), ("ing", "verb", 1.2),
    ("ous", "adjective", 2.0), ("ful", "adjective", 2.0),
    ("ive", "adjective", 1.8), ("ish", "adjective", 1.8),
    ("able", "adjective", 1.8), ("ible", "adjective", 1.8),
    ("less", "adjective", 1.8), ("ic", "adjective", 1.6),
    ("al", "adjective", 1.4), ("y", "adjective", 1.0),
]

_DETERMINERS = {"a", "an", "the", "every", "each", "this", "that", "these", "those"}
_MODALS = {"can", "could", "will", "would", "should", "must", "may", "might"}
_LINKING = {"is", "was", "are", "were", "seems", "seem", "looks", "look", "becomes"}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z][a-z_-]*", (text or "").lower())
            if t not in _STOP and len(t) > 2]


def infer_bucket(word: str, sentence: str, modules: dict) -> str:
    """Which domain bucket does this research belong to?

    Uses the context sentence tokens (+ the word itself) against the live
    module vocabulary and the distilled domain hints — the same knowledge
    the distiller will score with, so routing and judging stay consistent.
    """
    from ..webresearch import DOMAIN_HINTS
    toks = _tokens(sentence) + [word.lower()]
    best, best_score = "general", 0.0
    for name in list(modules) + list(DOMAIN_HINTS):
        hints = DOMAIN_HINTS.get(name, {})
        mod = modules.get(name)
        vocab = set()
        if mod is not None:
            vocab |= {str(k).lower() for k in getattr(mod, "kinds", [])}
            vocab |= {str(k).lower() for k in getattr(mod, "keywords", [])}
            vocab |= {str(k).lower() for k in getattr(mod, "aliases", [])}
        score = 0.0
        for t in toks:
            if t in hints:
                score += hints[t]
            elif t in vocab:
                score += 1.0
        if score > best_score:
            best, best_score = name, score
    return best


class Planner:
    """Ring 1: turn one unknown word + its context into a search plan."""

    ATTEMPT_BONUS = 2          # extra API calls a retry may spend

    def __init__(self, metacognition, modules):
        self.meta = metacognition
        self.modules = modules

    # -------------------------------------------------------- hypotheses
    def generate_hypotheses(self, word: str, sentence: str, attempt: int = 1,
                             phrases: list[str] | None = None) -> list[Hypothesis]:
        """Ranked POS hypotheses for the word, best first.

        attempt>1 rotates: the reflexive loop asks the planner again after
        demoting whatever hypothesis just died on a gate.
        """
        scores = {"noun": 1.0, "verb": 0.6, "adjective": 0.4}   # headword prior
        reasons = {"noun": "dictionary headwords are usually nouns",
                   "verb": "", "adjective": ""}
        # morphology
        w = word.lower()
        for suf, pos, weight in _SUFFIXES:
            if w.endswith(suf) and len(w) > len(suf) + 1:
                scores[pos] += weight
                reasons[pos] = (reasons[pos] + f"; -{suf} suffix").lstrip(";")
        # context cues
        ctx = self._context_cues(w, sentence)
        for pos, weight, why in ctx:
            scores[pos] += weight
            reasons[pos] = (reasons[pos] + f"; {why}").lstrip(";")
        # metacognitive demotion: hypotheses that already failed a gate
        failed = self.meta.failed_for(w)
        for pos in scores:
            n_failed = sum(1 for f in failed if f.startswith(f"{pos}_"))
            if n_failed:
                scores[pos] -= 3.0 * n_failed
                reasons[pos] += f"; {n_failed} failed attempt(s) remembered"
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        hyps = []
        for pos, score in ranked:
            # dead hypotheses (score < -1.5: they failed a gate) STAY in the
            # list, ranked last — the distiller then kills them with a -4.0
            # prior so evidence alone cannot revive what already failed
            bucket = infer_bucket(w, sentence, self.modules)
            hyps.append(Hypothesis(
                pos=pos, score=round(score, 2),
                reason=reasons[pos] or "prior",
                queries=self.expand_queries(w, bucket, sentence, phrases or []),
                source_order=self.route_sources(bucket),
                budget=self.allocate_budget(score, attempt)))
        return hyps

    @staticmethod
    def _context_cues(word: str, sentence: str):
        """POS evidence from the position of the word in the user sentence."""
        toks = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z_-]*", sentence or "")]
        cues = []
        if not toks:
            return cues
        idxs = [i for i, t in enumerate(toks) if t == word]
        for i in idxs:
            prev = toks[i - 1] if i > 0 else ""
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if i == 0 and nxt in _DETERMINERS:
                cues.append(("verb", 1.6, "sentence-initial before a determiner (imperative)"))
            if prev in _DETERMINERS:
                cues.append(("noun", 1.8, "after a determiner"))
            if prev in _MODALS or prev == "to":
                cues.append(("verb", 1.6, f"after '{prev}'"))
            if prev in _LINKING:
                cues.append(("adjective", 1.8, f"after the linking verb '{prev}'"))
            if prev in ("with", "has", "have", "and") and nxt.isdigit():
                cues.append(("noun", 1.4, "property position 'with <word> <number>'"))
        return cues

    # ------------------------------------------------------------- routing
    def route_sources(self, bucket: str) -> list[str]:
        """Metacognitive routing: all sources of the tier matrix, ordered by
        learned reliability for this bucket (tiers keep their L1->L4 order
        as the failover backbone; within a tier the memory decides)."""
        from .retriever import SOURCE_TIERS
        ordered: list[str] = []
        for tier in ("L1", "L2", "L3", "L4"):
            ordered += self.meta.order_sources(bucket, SOURCE_TIERS[tier])
        return ordered

    # ------------------------------------------------------------- queries
    def expand_queries(self, word: str, bucket: str, sentence: str,
                       phrases: list[str]) -> list[str]:
        """Dynamic query expansion for the open-web tiers."""
        queries = [word]
        queries.append(f"define {word}")
        if bucket and bucket != "general":
            queries.append(f"{word} {bucket} definition")
        for phrase in phrases[:2]:
            queries.append(phrase)             # e.g. 'space shuttle'
        return queries[:4]

    # ------------------------------------------------------------- budget
    @staticmethod
    def allocate_budget(hypothesis_score: float, attempt: int) -> int:
        """Autonomous budget: confident hypotheses spend fewer calls;
        retries may spend more (they are second chances)."""
        base = 5 if hypothesis_score >= 1.0 else 6
        return base + (attempt - 1) * Planner.ATTEMPT_BONUS
