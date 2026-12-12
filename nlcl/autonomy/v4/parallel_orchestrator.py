"""The Parallel Reasoning Orchestrator (PRO, v4.0) — `parallel_orchestrator.py`.

"Thinking" in NLCL v4.0 is the simultaneous evaluation of PARALLEL TENSOR
TRAJECTORIES.  When the TBSM flags a buffer as off-pattern (it carries an
unknown word), the PRO spawns one branch per POS hypothesis and thinks in
ALL of them at once:

    branch = hypothesis -> concurrent retrieval (L1-L4) -> distillation
             -> proposal  (each branch independent, all in one pool)

    while the branches run, the tiers inside each retrieval ALSO run
    concurrently (the v3.1 retriever already pools within a tier) — so the
    whole matrix of hypotheses x sources is in flight together

    when the branches land: the BEST branch (highest confidence * grade)
    is selected, the losing branches are PRUNED with the reason recorded,
    and the winner is committed through the SAME shadow-stack gates G1-G4
    (v4.0 parallelizes the thinking, NEVER the safety)

Sequential fallback: on a `low` hardware profile the branches collapse into
the v3.1 sequential loop unchanged (parallel_branches=False in the tuning),
so weak machines keep the exact v3.1 behavior.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .models import BranchTrace, ThinkingReport


class ParallelReasoningOrchestrator:
    """Runs the ARL rings as parallel thinking branches (v4.0)."""

    def __init__(self, growth, tbsm=None, tuning: dict | None = None,
                 out=None, bus=None):
        """
        `growth`  the live RuleGrowth (v3.1 plumbing: rings, gates, ledger)
        `tbsm`    the fitted TensorBufferEngine (anomaly localization)
        `tuning`  the hardware profile's tuning dict (max_workers, ...)
        `bus`     optional ThinkEventBus (v4.1): when given, every step of
                   the parallel thinking is published as a structured event
                   (terminal live view and the browser page subscribe to it)
        """
        self.growth = growth
        self.tbsm = tbsm
        self.tuning = tuning or {}
        self.out = out or (lambda *_: None)
        self.bus = bus
        self.parallel = self.tuning.get("parallel_branches", True)
        self.max_workers = max(1, int(self.tuning.get("max_workers", 4)))
        self.max_hypotheses = max(1, int(self.tuning.get("max_hypotheses", 3)))

    def _emit(self, kind: str, word: str, **payload) -> None:
        """Publish one observable step (a viewer must never break thinking)."""
        if self.bus is None:
            return
        try:
            self.bus.emit(kind, word, **payload)
        except Exception:
            pass

    # ---------------------------------------------------------------- api
    def localize(self, sentence: str, known: set[str]):
        """TBSM pass: WHICH buffers went off-pattern, and which words."""
        if self.tbsm is None:
            return None
        try:
            return self.tbsm.analyze(sentence, known)
        except Exception:
            return None

    def think(self, word: str, sentence: str = "",
              phrases: list[str] | None = None) -> ThinkingReport:
        """Think about ONE word in parallel branches; the gates still decide.

        Returns a ThinkingReport; `committed` proposals already went through
        the shadow-stack gates via the v3.1 plumbing (the honest path).
        """
        w = (word or "").strip().lower()
        report = ThinkingReport(word=w, sentence=sentence)
        lines: list[str] = []
        t0 = time.time()
        g = self.growth
        from ..webresearch import _phrase_candidates
        phrases_map = {w: phrases or []}
        if sentence:
            phrases_map = _phrase_candidates(sentence, [w]) if w in sentence \
                else phrases_map
        # ---- Ring 1: the hypothesis set this thinking pass will branch on
        try:
            hyps = g.loop.planner.generate_hypotheses(
                w, sentence, 1, phrases_map.get(w) or [])[:self.max_hypotheses]
        except Exception:
            hyps = []
        if not hyps:
            report.lines.append(f"   [think] '{w}': no hypothesis could be "
                                "generated")
            self._emit("think_start", w, hypotheses=[], mode="aborted")
            return report
        self._emit("think_start", w, hypotheses=[h.pos for h in hyps],
                   mode="parallel" if self.parallel else "sequential")
        seq_est = sum(max(1, h.budget) for h in hyps) or 1
        # ---- the parallel branches (or the sequential fallback on low HW)
        if self.parallel and len(hyps) > 1:
            branches = self._run_branches(w, sentence, hyps, phrases_map)
        else:
            branches = self._run_sequential(w, sentence, hyps, phrases_map)
        # ---- pruning: keep the best branch per POS, then select the winner
        for br in branches:
            if br.proposal is not None and not br.selected:
                br.pruned_because = "another branch ranked higher"
        ranked = sorted([b for b in branches if b.proposal is not None],
                        key=lambda b: (-b.confidence, b.hypothesis))
        winner = ranked[0] if ranked else None
        for br in branches:
            br.selected = br is winner
            if not br.selected:
                self._emit("prune", w, hypothesis=br.hypothesis,
                           confidence=br.confidence,
                           reason=br.pruned_because or "lost the ranking")
        if winner is not None:
            self._emit("select", w, hypothesis=winner.hypothesis,
                       confidence=winner.confidence)
        wall = time.time() - t0
        report.branches = branches
        report.parallel_speedup = round(seq_est / max(wall, 1e-6), 2) \
            if wall > 0 else 0.0
        # ---- the winner goes through the v3.1 gate plumbing (G1-G4)
        if winner is not None and winner.proposal is not None:
            report.selected = winner.hypothesis
            try:
                grew, glines, words, _rw = g.grow(
                    [w], sentence or _trigger_sentence(w, winner.hypothesis),
                    force=False, phrases=phrases_map)
                report.grew = grew
                report.words = words
                report.committed = grew
                report.rewritten = _rw
                lines += glines
                self._emit("gate", w, committed=grew, words=list(words or []))
            except Exception as e:
                lines.append(f"   [think] gate path failed internally "
                             f"({type(e).__name__}) — nothing committed")
                self._emit("gate", w, committed=False,
                           note=f"internal {type(e).__name__}")
        else:
            report.selected = ""
            lines.append(f"   [think] '{w}': every branch was pruned "
                         "(no branch distilled a usable proposal)")
            self._emit("gate", w, committed=False,
                       note="every branch was pruned")
        # ---- the narrative
        names = " | ".join(
            f"{b.hypothesis}: {b.grade or '-'} conf={b.confidence:.2f}"
            + (f" [{','.join(b.sources[:2])}]" if b.sources else "")
            + (" *SELECTED*" if b.selected else
               (f" (pruned: {b.pruned_because})" if b.pruned_because else ""))
            for b in branches)
        mode = f"parallel x{len(branches)}" if len(branches) > 1 else "single"
        lines.append(f"   [think] '{w}' {mode} branches: {names}")
        if self.parallel and len(branches) > 1:
            lines.append(f"   [think] parallel wall {wall:.2f}s "
                         f"(sequential estimate {seq_est} API-budget units, "
                         f"speedup ~{report.parallel_speedup}x)")
        report.lines = lines
        self._emit("done", w, wall=round(wall, 2), branches=len(branches),
                   kept=len(ranked), speedup=round(report.parallel_speedup, 2))
        return report

    # ------------------------------------------------------------ branches
    def _branch(self, word: str, sentence: str, hyp, phrases_map: dict) -> BranchTrace:
        """One thinking branch: hypothesis -> retrieve -> distill -> proposal."""
        from ..webresearch import (WordHit, _pos_tokens, _propose_adjective,
                                   _propose_noun, _propose_verb)
        t0 = time.time()
        g = self.growth
        br = BranchTrace(hypothesis=hyp.pos, queries=list(hyp.queries or []))
        self._emit("spawn", word, hypothesis=hyp.pos,
                   queries=list(hyp.queries or [])[:3])
        try:
            from ..research.planner import infer_bucket
            bucket = infer_bucket(word, sentence, g.modules)
            evidence = g.loop.retriever.execute(word, hyp, bucket,
                                                phrases_map.get(word) or [])[:6]
            outcome = g.loop.distiller.process(word, hyp, evidence, [hyp])
        except Exception:
            outcome = None
        if outcome is not None and outcome.sources:
            br.sources = list(outcome.sources)
            br.grade = outcome.grade
            br.confidence = round(outcome.confidence, 2)
            br.gloss = outcome.gloss
            pos = outcome.hypothesis.pos if outcome.hypothesis else hyp.pos
            # ---- POS support: does the evidence actually contain a sense of
            # the BRANCH's own hypothesis?  A noun branch riding on verb-only
            # evidence (or vice versa) is a weak branch and must rank below a
            # branch whose POS the sources actually support.
            senses = [m for e in outcome.evidence if e.answered
                      for m in e.meanings
                      if (m.get("pos") or "").lower() == hyp.pos]
            chosen_is_branch = (pos == hyp.pos)
            if not senses:
                br.confidence = round(br.confidence * 0.25, 2)
            elif chosen_is_branch:
                br.confidence = round(min(1.0, br.confidence + 0.05), 2)
            else:
                br.confidence = round(br.confidence * 0.6, 2)
            meanings = []
            for e in outcome.evidence:
                if e.answered:
                    meanings.extend(e.meanings)
            hit = (WordHit(word, outcome.sources[0], meanings[:8])
                   if meanings else None)
            toks = _pos_tokens(hit, pos) if hit is not None else []
            pos_hit = self._pos_hit(hit, pos) if hit is not None else None
            prop = None
            if toks and pos_hit is not None:
                prop = (_propose_noun(pos_hit, toks, g.modules) if pos == "noun"
                        else _propose_verb(pos_hit, toks) if pos == "verb"
                        else _propose_adjective(pos_hit, toks))
            if not senses and prop is not None:
                # the branch built a proposal on borrowed evidence (its POS
                # has no sense in the sources) — honest pruning
                prop = None
                br.pruned_because = (f"the sources have no {hyp.pos} sense "
                                     "of this word")
            if prop is None and not br.pruned_because:
                br.pruned_because = "the POS maps to no NLCL rule"
            elif prop is not None and not g._rows_safe(prop):
                prop = None
                br.pruned_because = "would rewrite a locked rule (G3)"
            br.proposal = prop
        else:
            br.pruned_because = "no source answered this hypothesis"
        br.seconds = round(time.time() - t0, 3)
        self._emit("evidence", word, hypothesis=br.hypothesis,
                   sources=list(br.sources), grade=br.grade,
                   confidence=br.confidence, seconds=br.seconds,
                   note=br.pruned_because or "")
        return br

    @staticmethod
    def _pos_hit(hit, pos: str):
        keep = [m for m in hit.meanings if (m.get("pos") or "").lower() == pos]
        if not keep or keep == hit.meanings:
            return hit
        from ..webresearch import WordHit
        return WordHit(hit.word, hit.source, keep)

    def _run_branches(self, word, sentence, hyps, phrases_map) -> list[BranchTrace]:
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(hyps))) as ex:
            futs = [ex.submit(self._branch, word, sentence, h, phrases_map)
                    for h in hyps]
            return [f.result() for f in futs]

    def _run_sequential(self, word, sentence, hyps, phrases_map) -> list[BranchTrace]:
        return [self._branch(word, sentence, h, phrases_map) for h in hyps]

    # ------------------------------------------------------------- status
    def status_lines(self) -> list[str]:
        mode = "parallel" if self.parallel else "sequential (low hardware profile)"
        return [f"   PRO: {mode} branches, workers={self.max_workers}, "
                f"max hypotheses/word={self.max_hypotheses}"]


def _trigger_sentence(word: str, pos: str) -> str:
    """A minimal sentence that exercises the word in its hypothesized role."""
    return {"noun": f"create a {word} called x",
            "verb": f"{word} the thing",
            "adjective": f"the {word} thing"}.get(pos, f"create a {word} called x")
