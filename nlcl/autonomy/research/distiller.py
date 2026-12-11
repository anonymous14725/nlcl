"""Ring 3 — Evidence Distillation & Self-Correction (`distiller.py`).

Does not just grade the evidence; it resolves conflicts autonomously:

* E1-E4 grading (direct / corroborated / weak / unresolved)
* vector-based conflict resolution: when sources disagree (one says noun,
  one says verb), every candidate definition is projected into NLCL's own
  semantic space — the token-weight vectors of the live module registry —
  and the definition whose vector has the highest cosine similarity to a
  target domain centroid wins
* domain projection by semantic similarity, not keyword matching

No embedding model is downloaded: the domain centroids ARE the live module
vocabularies (kinds > keywords > aliases), the same tensor coordinates the
rest of NLCL scores with — deterministic, offline, explainable.
"""
from __future__ import annotations

import math
import re

from .models import E1, E2, E3, E4, Evidence, Hypothesis, Outcome

_STOP = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "by", "or",
         "and", "is", "are", "be", "been", "being", "which", "that", "who",
         "its", "it", "as", "at", "into", "from", "not", "but", "can", "may",
         "especially", "usually", "etc", "eg", "ie", "very", "some", "any",
         "one", "thing", "things", "part", "parts", "water", "called", "named"}

_TIER_WEIGHT = {"L1": 3.0, "offline": 3.0, "cache": 3.0, "L2": 2.0,
                "L3": 1.0, "L4": 1.0}


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z_-]*", (text or "").lower())
            if w not in _STOP and len(w) > 2]


def _singular(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _module_vocab(mod) -> dict[str, float]:
    """token -> weight for one domain (kinds > keywords > aliases)."""
    scores: dict[str, float] = {}
    for k in getattr(mod, "kinds", {}):
        if str(k).lower() == "object":
            continue
        scores[str(k).lower()] = max(scores.get(str(k).lower(), 0.0), 3.0)
    for k in getattr(mod, "keywords", []):
        scores[str(k).lower()] = max(scores.get(str(k).lower(), 0.0), 2.5)
    for k in (mod.name, getattr(mod, "title", ""), *getattr(mod, "aliases", [])):
        for t in _tokens(str(k)) or [str(k).lower()]:
            scores[t] = max(scores.get(t, 0.0), 2.0)
    return scores


class Distiller:
    """Ring 3: grade the evidence, resolve the conflicts, pick a POS."""

    CONFIDENCE = {E1: 0.90, E2: 0.80, E3: 0.60, E4: 0.30}

    def __init__(self, modules: dict, out=None):
        self.modules = modules
        self.out = out or (lambda *_: None)

    # ---------------------------------------------------------------- api
    def process(self, word: str, hypothesis: Hypothesis,
                evidence: list[Evidence],
                hypotheses: list[Hypothesis] | None = None) -> Outcome:
        """Distill one word's evidence into an Outcome (rings 1-3 result).

        `hypotheses` is the full Ring-1 ranking for this attempt: demoted
        hypotheses contribute NEGATIVE priors, so a POS that already died on
        a gate loses even when its raw evidence looks stronger.
        """
        out = Outcome(word=word, hypothesis=hypothesis, evidence=evidence)
        answered = [e for e in evidence if e.answered]
        out.sources = [e.source for e in answered]
        out.source_urls = [u for e in answered for u in e.urls()]
        if not answered:
            out.grade = E4
            out.why_not = "no source answered"
            return out
        out.grade = self.grade(evidence)
        out.confidence = min(1.0, self.CONFIDENCE.get(out.grade, 0.3)
                             + 0.05 * max(0, len(answered) - 1))
        hyps = hypotheses or [hypothesis]
        poses = self._pos_scores(answered, hyps)
        out.why_not = ""
        # ---- vector-based conflict resolution (noun vs verb vs adjective)
        top, second = self._top_two(poses)
        if second and top and (top[1] - second[1]) < 0.5 and top[1] > 0:
            resolved = self._resolve_conflict(word, answered, [top, second])
            if resolved is not None and resolved[0] != top[0]:
                poses = {resolved[0]: max(top[1], second[1])}
                out.why_not = (f"conflict {top[0]}/{second[0]} resolved by "
                                f"vector cosine -> {resolved[0]}")
        chosen = self._chosen_pos(poses, hypothesis.pos)
        out.gloss = self._gloss(answered, chosen)
        out.hypothesis = Hypothesis(pos=chosen,
                                    score=hypothesis.score, reason=hypothesis.reason,
                                    queries=hypothesis.queries,
                                    source_order=hypothesis.source_order,
                                    budget=hypothesis.budget)
        return out

    # ------------------------------------------------------------ grading
    @staticmethod
    def grade(evidence: list[Evidence]) -> str:
        answered = [e for e in evidence if e.answered]
        l1 = [e for e in answered if e.tier in ("L1", "offline", "cache")]
        l2 = [e for e in answered if e.tier == "L2"]
        l3l4 = [e for e in answered if e.tier in ("L3", "L4")]
        if l1:
            return E1                       # direct: authoritative lexicon
        if len({e.source for e in l2}) >= 2:
            return E2                       # strong: two independent L2 sources
        if l2 or l3l4:
            return E3                       # weak: single corroborated/weak source
        return E4

    # ------------------------------------------------------------ scoring
    def _pos_scores(self, answered: list[Evidence],
                    hypotheses: list[Hypothesis]) -> dict[str, float]:
        """Per-POS support: what the sources SAY, blended with the Ring-1
        hypothesis priors — including the NEGATIVE priors of hypotheses that
        already failed a gate (the metacognitive demotion)."""
        scores: dict[str, float] = {}
        for ev in answered:
            for m in ev.meanings:
                pos = (m.get("pos") or "").lower()
                if not pos:
                    continue
                if pos in ("adverb", "conjunction", "preposition", "pronoun"):
                    continue
                n_defs = len([d for d in m.get("defs", []) if d.strip()])
                scores[pos] = scores.get(pos, 0.0) + \
                    _TIER_WEIGHT.get(ev.tier, 1.0) * (0.5 + 0.5 * min(n_defs, 3))
        for h in hypotheses:
            if h.score < -1.5:
                # a hypothesis the planner already buried (it failed a gate):
                # dead hypotheses stay dead — evidence must not revive them
                scores[h.pos] = scores.get(h.pos, 0.0) - 4.0
            else:
                scores[h.pos] = scores.get(h.pos, 0.0) + 0.8 * min(1.0, h.score)
        return scores

    @staticmethod
    def _top_two(scores: dict[str, float]):
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if not ranked:
            return None, None
        return ranked[0], (ranked[1] if len(ranked) > 1 else None)

    def _chosen_pos(self, poses: dict[str, float], planner_pos: str) -> str:
        if not poses:
            return planner_pos
        ranked = sorted(poses.items(), key=lambda kv: -kv[1])
        return ranked[0][0]

    # ------------------------------------------------- conflict resolution
    def _resolve_conflict(self, word: str, answered: list[Evidence],
                          candidates) -> tuple[str, float] | None:
        """Project each candidate's best definition onto the domain
        centroids; the highest-cosine POS wins the conflict."""
        best = None
        for pos, _score in candidates:
            gloss = self._gloss(answered, pos)
            if not gloss:
                continue
            cos, _dom = self.domain_cosine(gloss, word)
            if best is None or cos > best[1]:
                best = (pos, cos)
            self.out(f"[research] {word}: vector resolution {pos} "
                     f"cos={cos:.2f}")
        return best if best is not None else None

    def domain_cosine(self, gloss: str, word: str) -> tuple[float, str]:
        """Cosine similarity between a definition's token vector and every
        domain centroid of the live module registry (module vocabulary +
        the distilled web hints — the same coordinates the noun proposer
        scores with)."""
        from ..webresearch import DOMAIN_HINTS
        toks = [word.lower()] + _tokens(gloss)
        best, best_dom = 0.0, ""
        for name, mod in self.modules.items():
            vocab = _module_vocab(mod)
            vocab.update(DOMAIN_HINTS.get(name, {}))
            if not vocab:
                continue
            a = {t: 1.0 for t in dict.fromkeys([_singular(t) for t in toks])}
            na = math.sqrt(len(a))
            nb = math.sqrt(sum(v * v for v in vocab.values()))
            if na == 0 or nb == 0:
                continue
            dot = sum(vocab.get(t, 0.0) for t in a)
            cos = dot / (na * nb)
            if cos > best:
                best, best_dom = cos, name
        return best, best_dom

    # ---------------------------------------------------------------- gloss
    @staticmethod
    def _gloss(answered: list[Evidence], pos: str) -> str:
        for ev in answered:                    # best source order first
            for m in ev.meanings:
                if (m.get("pos") or "").lower() == pos:
                    for d in m.get("defs", []):
                        if d.strip():
                            return d.strip()
        return ""
