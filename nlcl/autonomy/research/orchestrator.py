"""The Autonomous Research Loop orchestrator (ARL, v3.1).

Runs the four rings around every unknown word and commits only what the
invariance gates accept, on a SHADOW STACK:

    1  check the negative cache (a word proven unlearnable is skipped)
    2  Ring 1  plan       hypotheses, metacognitive routing, queries, budget
    3  Ring 2  retrieve   the L1-L4 source matrix, failover, deep fetch
    4  Ring 3  distill    E1-E4 grading, vector conflict resolution
    5  shadow-stack gate test:  G3 locked rules -> tentative apply on the
       snapshot -> G4 utility (must parse the triggering sentence) ->
       G1 anchor replay + G2 model integrity on the refit candidate
    6  commit atomically (ledger + provenance + gate results) — or Ring 4
       diagnoses the failure, self-heals (new hypothesis / parse-level
       downgrade) and retries; after MAX_ATTEMPTS the word is a negative
       sample and future encounters skip research entirely

Every step is appended to the research log (research_log.jsonl) — queries,
URLs, evidence, conflicts, verdicts — so a growth is always explainable.
Sandbox mode runs the whole loop but blocks the final commit to the live
state (`:sandbox on`, `NLCL_SANDBOX=1`, `python -m nlcl --sandbox`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .distiller import Distiller
from .metacognition import MetacognitiveMemory
from .models import ABORT, DOWNGRADE, E4, RETRY, GateReport, Outcome
from .planner import Planner, infer_bucket
from .reflexive_loop import diagnose_failure
from .retriever import AdaptiveRetriever


class ResearchLog:
    """The audit trail: every query, answer, conflict and verdict, on disk."""

    MAX_LINES = 1500

    def __init__(self, path: str | Path | None = None):
        if path is None:
            path = os.environ.get("NLCL_RESEARCH_FILE") \
                or str(Path.home() / ".nlcl" / "research_log.jsonl")
        self.path = Path(path)

    def append(self, entry: dict) -> None:
        entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if self.path.stat().st_size > 400_000:
                self.trim()
        except Exception:
            pass

    def trim(self) -> None:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            self.path.write_text("\n".join(lines[-self.MAX_LINES:]) + "\n",
                                 encoding="utf-8")
        except Exception:
            pass

    def entries(self, word: str | None = None, limit: int = 5) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return []
        out = []
        for ln in reversed(lines):
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if word and rec.get("word") != word:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out


class ShadowStack:
    """A snapshot of the LIVE rule state; gates run against it, and it is
    merged back only on success — a refused growth never touched the session.

    Snapshots: grown lexicon rows, every module's registered kinds, the
    session's active rewrite table, and the operator/token models (which the
    refit candidate replaces only after passing G1/G2 anyway).
    """

    def __init__(self, growth):
        self.growth = growth
        self._snap: tuple | None = None

    def enter(self) -> None:
        from nlcl.lexicon import GROWN
        g = self.growth
        rules = getattr(g.ctrl.session, "rules", None)
        self._snap = (
            list(GROWN),
            {name: dict(m.kinds) for name, m in g.modules.items()},
            list(getattr(rules, "rewrites", []) or []),
            g.ctrl.models,
            g.ctrl.token,
            dict(g.current_metrics),
        )

    def restore(self) -> None:
        from nlcl.lexicon import GROWN
        if self._snap is None:
            return
        g = self.growth
        grown, kinds, rewrites, models, token, metrics = self._snap
        GROWN[:] = grown
        mods = g.modules
        for name, saved in kinds.items():
            if name in mods:
                mods[name].kinds.clear()
                mods[name].kinds.update(saved)
        rules = getattr(g.ctrl.session, "rules", None)
        if rules is not None:
            rules.rewrites = list(rewrites)
        g.ctrl.models, g.ctrl.token = models, token
        g.current_metrics = dict(metrics)
        g._refresh_session_rewrites()
        self._snap = None


class AutonomousResearchLoop:
    """The 4-ring driver; `RuleGrowth.grow()` delegates here (v3.1)."""

    MAX_ATTEMPTS = 3          # reflexive retries before a negative sample

    def __init__(self, growth):
        self.growth = growth
        self.out = growth.out
        self.meta = MetacognitiveMemory()
        self.planner = Planner(self.meta, growth.modules)
        self.retriever = AdaptiveRetriever(growth.researcher, self.meta, self.out)
        self.distiller = Distiller(growth.modules, self.out)
        self.audit = ResearchLog()
        growth.stats.update(retries=0, reflexive=0, sandbox_blocks=0)

    # ---------------------------------------------------------------- api
    def run(self, words: list[str], sentence: str, force: bool = False,
            phrases: dict[str, list[str]] | None = None):
        """Research the words, grow through the gates, retry reflexively.

        Same contract as the v2.9 `RuleGrowth.grow`:
        returns (grew, lines, words, rewritten).
        """
        g = self.growth
        words = [w.lower() for w in (words or [])][:4]
        phrases = phrases or {}
        lines: list[str] = []
        committed: list[str] = []
        sandboxed: list[str] = []
        rewritten = None
        saved_refit = g.refit
        outcomes: dict[str, Outcome] = {}
        try:
            for attempt in range(1, self.MAX_ATTEMPTS + 1):
                outcomes = {}
                for w in words:
                    if w in committed or w in sandboxed:
                        continue
                    try:
                        outcomes[w] = self._research_word(
                            w, sentence, phrases, attempt, lines)
                    except Exception as e:
                        outcomes[w] = Outcome(word=w,
                                              why_not=f"internal: {type(e).__name__}")
                props = [outcomes[w].prop for w in words
                         if w in outcomes and outcomes[w].prop is not None]
                if not props:
                    break
                report = self._gate_and_commit(props, outcomes, sentence,
                                              force, lines, attempt)
                if report.success:
                    committed = [p.word for p in props]
                    rewritten = report.rewritten
                    break
                if report.sandbox_blocked:
                    sandboxed = [p.word for p in props]
                    break                     # gates passed; commit blocked
                # ---- Ring 4: diagnose and self-heal
                diag = diagnose_failure(report, list(outcomes.values()),
                                        self.MAX_ATTEMPTS - attempt)
                g.stats["reflexive"] += 1
                lines.append(f"   [research] ring4: {diag.reason}")
                if diag.action == ABORT:
                    break
                if diag.action == DOWNGRADE:
                    # parse-level growth only: the PROPOSAL was fine, the
                    # model rebuild was not — the hypotheses stay alive
                    g.refit = False
                else:
                    # RETRY (G4): the POS hypothesis itself was wrong —
                    # demote it so Ring 1 re-plans around it
                    for w in diag.retry_words:
                        oc = outcomes.get(w)
                        pos = oc.prop.pos if oc is not None and oc.prop is not None \
                            else (oc.hypothesis.pos if oc is not None and oc.hypothesis else "")
                        if pos:
                            self.meta.fail_hypothesis(w, pos, diag.failed_gate or "gate")
                g.stats["retries"] += 1
            # ---- final bookkeeping for the words that never committed
            for w in words:
                if w not in committed and w not in sandboxed:
                    self._refusal_line(w, outcomes.get(w), lines)
        finally:
            g.refit = saved_refit
        if committed:
            return True, lines, committed, rewritten
        return False, lines, [], None

    # ------------------------------------------------------------ ring 1-3
    def _research_word(self, w: str, sentence: str, phrases: dict,
                       attempt: int, lines: list[str]) -> Outcome:
        """Rings 1-3 for one word on one attempt (planner -> retriever ->
        distiller -> proposal); the gate test happens per batch afterwards."""
        from ..webresearch import (WordHit, _pos_tokens, _propose_adjective,
                                   _propose_noun, _propose_verb)
        g = self.growth
        if self.meta.is_known_negative(w):
            lines.append(f"   [research] '{w}': negative sample "
                         f"({self.meta.negative_reason(w)}) — research skipped")
            return Outcome(word=w, why_not="negative sample")
        bucket = infer_bucket(w, sentence, g.modules)
        hyps = self.planner.generate_hypotheses(w, sentence, attempt,
                                               phrases.get(w) or [])
        if not hyps:
            return Outcome(word=w, why_not="no hypothesis could be generated")
        top = hyps[0]
        evidence = self.retriever.execute(w, top, bucket, phrases.get(w, [])[:2])
        outcome = self.distiller.process(w, top, evidence, hyps)
        if not outcome.sources:
            # nothing anywhere — an honest research step is STILL logged to the
            # audit trail (blueprint 5.4: every query and every silence is part
            # of the provenance; `:audit <word>` replays it)
            self.audit.append({"word": w, "attempt": attempt, "bucket": bucket,
                               "hypotheses": [h.pos for h in hyps],
                               "grade": outcome.grade, "sources": [],
                               "outcome": "no_source_answered",
                               "why_not": outcome.why_not or "no source answered",
                               "queries": (top.queries or [])[:4],
                               "phase": "researched"})
            return outcome                   # nothing anywhere; may retry
        # ---- build the proposal for the candidate POS order of this attempt
        hit = WordHit(w, outcome.sources[0], self._merged_meanings(outcome))
        chosen = outcome.hypothesis.pos if outcome.hypothesis else top.pos
        # the chosen POS first (the distiller already ranked, demoting any POS
        # that died on a gate); every remaining hypothesis stays in the list as
        # a FALLBACK — if the evidence only supports a demoted POS the builder
        # still gets to propose it and the GATES refuse it (the honest path),
        # instead of the word silently mapping to no rule at all
        order = [chosen] + [h.pos for h in hyps if h.pos != chosen]
        for pos in dict.fromkeys(order):
            toks = _pos_tokens(hit, pos)
            if not toks:
                continue
            pos_hit = self._pos_hit(hit, pos)   # gloss/pos of THIS sense
            prop = (_propose_noun(pos_hit, toks, g.modules) if pos == "noun"
                    else _propose_verb(pos_hit, toks) if pos == "verb"
                    else _propose_adjective(pos_hit, toks))
            if prop is None:
                continue
            if not g._rows_safe(prop):       # G3: locked rules are sacred
                outcome.why_not = "would rewrite a locked rule"
                continue
            outcome.prop = prop
            break
        self.audit.append({"word": w, "attempt": attempt, "bucket": bucket,
                           "hypotheses": [h.pos for h in hyps],
                           "chosen_pos": chosen,
                           "grade": outcome.grade,
                           "confidence": round(outcome.confidence, 2),
                           "gloss": outcome.gloss[:160],
                           "sources": outcome.sources[:4],
                           "urls": outcome.source_urls[:4],
                           "prop": bool(outcome.prop),
                           "queries": (top.queries or [])[:4],
                           "phase": "researched"})
        return outcome

    @staticmethod
    def _merged_meanings(outcome: Outcome) -> list[dict]:
        merged: list[dict] = []
        for ev in outcome.evidence:
            if ev.answered:
                merged.extend(ev.meanings)
        return merged[:8]

    @staticmethod
    def _pos_hit(hit, pos: str):
        """A hit scoped to ONE sense: a verb proposal must carry the verb's
        gloss ('To produce a loud, siren-like wail.'), not the noun's, when
        the builder cascades from the distiller's noun choice to the verb."""
        keep = [m for m in hit.meanings if (m.get("pos") or "").lower() == pos]
        if not keep or keep == hit.meanings:
            return hit
        from ..webresearch import WordHit
        return WordHit(hit.word, hit.source, keep)

    # ------------------------------------------------------ rings + gates
    def _gate_and_commit(self, props, outcomes: dict, sentence: str,
                         force: bool, lines: list[str],
                         attempt: int) -> GateReport:
        """Shadow-stack gate test (G3 -> G4 -> G1/G2) and the atomic commit."""
        g = self.growth
        attempts_left = self.MAX_ATTEMPTS - attempt
        shadow = ShadowStack(g)
        shadow.enter()
        undo = g._apply(props)
        rewritten = g._rewrite_sentence(sentence, props)
        report = GateReport(success=False, rewritten=rewritten)
        try:
            # ---- G3 was pre-checked per proposal (rows safe); the batch is safe
            report.g3_locked_rules = True
            # ---- G4: the grown rules must parse the triggering sentence
            ops = g._reinterpret(rewritten or sentence) if not force else ["forced"]
            if not ops:
                g._rollback(undo)
                shadow.restore()
                report.failed_gate = "G4"
                report.g4_utility = False
                lines.append("   [research] growth refused: the learned rules "
                             "still do not parse the sentence (G4)")
                return report
            report.g4_utility = True
            # ---- G1/G2: rebuild the models with the synthesized pairs
            tier2, met2 = None, {}
            d_cos, d_mse, anchor_ok, note = None, None, None, ""
            if g.refit and any(p.examples for p in props):
                tier2, met2 = g._refit(props)
                if tier2 is not None:
                    d_cos = round(g.current_metrics.get("test_cosine", 1.0)
                                  - met2.get("test_cosine", 0.0), 4)
                    d_mse = round(met2.get("test_mse", 0.0)
                                  - g.current_metrics.get("test_mse", 0.0), 4)
                    if d_cos > g.COS_TOL or d_mse > g.MSE_TOL:
                        report.g2_model_integrity = False
                        report.failed_gate = "G2"
                        note = (f"model rebuild refused (G2: Δcos={d_cos:+.4f}, "
                                f"Δmse={d_mse:+.4f} over tolerance)")
                    else:
                        report.g2_model_integrity = True
                        base_v = g._anchor_verdicts(g.ctrl.models, g.ctrl.token)
                        cand_v = g._anchor_verdicts(tier2[0], tier2[1])
                        anchor_ok = base_v == cand_v
                        report.g1_anchor_replay = anchor_ok
                        if not anchor_ok:
                            report.failed_gate = "G1"
                            note = ("model rebuild refused (G1: anchor replay "
                                    "verdicts changed)")
                    # a refused REBUILD is reflexive-retry-worthy while
                    # attempts remain; on the last attempt the growth
                    # degrades to parse-level (the v2.9 behavior)
                    if report.failed_gate in ("G1", "G2"):
                        if attempts_left > 0:
                            g._rollback(undo)
                            shadow.restore()
                            lines.append(f"   [research] {note} — reflexive "
                                          f"downgrade, retrying parse-level")
                            return report
                        tier2, note = None, (note + " — parse-level only")
            if tier2 is None and anchor_ok is None and not g.refit:
                anchor_ok = True               # refit disabled: parse-level only
            # ---- SANDBOX: everything passed, but the live commit is blocked
            if g.sandbox:
                g._rollback(undo)
                shadow.restore()
                g.stats["sandbox_blocks"] += 1
                lines.append("   [research] SANDBOX: gates passed but the commit "
                             "is blocked — live state untouched, proposal logged")
                for p in props:
                    oc = outcomes.get(p.word)
                    self.audit.append({"word": p.word, "outcome": "sandbox_blocked",
                                       "grade": (oc.grade if oc else ""),
                                       "gates": {k: v for k, v in report.gates.items()
                                                 if v is not None},
                                       "mapping": p.mapping(), "phase": "gates"})
                report.sandbox_blocked = True
                report.g1_anchor_replay = True if report.g1_anchor_replay is None \
                    else report.g1_anchor_replay
                return report
            # ---- atomic commit
            if tier2 is not None:
                g.ctrl.models, g.ctrl.token = tier2
                g.current_metrics = met2
                g.stats["refits"] += 1
                report.refit_committed = True
            report.g1_anchor_replay = True if report.g1_anchor_replay is None \
                else report.g1_anchor_replay
            report.g2_model_integrity = True if report.g2_model_integrity is None \
                else report.g2_model_integrity
            report.success = True
            report.d_cos = d_cos
            report.anchor_ok = anchor_ok
            # ledger + provenance + gate results (blueprint 6.3)
            hits = {p.word: self._hit_for(outcomes.get(p.word), p) for p in props}
            evidence = {p.word: self._provenance_for(outcomes.get(p.word), report)
                        for p in props}
            g.ledger.record(props, hits, evidence=evidence)
            g._refresh_session_rewrites()
            g.stats["events"] += 1
            g.stats["words"] += [p.word for p in props]
            g.stats["anchor_ok"] = anchor_ok if anchor_ok is not None else True
            g.stats["d_cos"] = d_cos
            for p in props:
                lines.append(f"   [research] '{p.word}': {p.source} says {p.pos} — "
                             f"\"{p.gloss[:64]}\"")
                lines.append(f"   [research] rules grew: {p.mapping()}")
            if tier2 is not None:
                lines.append(f"   [research] stack rebuilt (operator families + "
                             f"token model, +{sum(len(p.examples) for p in props)} "
                             f"pairs): anchor replay "
                             f"{'OK' if anchor_ok else 'CHANGED'}, held-out cos "
                             f"Δ={d_cos:+.4f} (tol {g.COS_TOL}) — COMMITTED")
            elif note:
                lines.append(f"   [research] {note}")
            else:
                lines.append("   [research] parse-level commit (models "
                             "untouched) — COMMITTED")
            for p in props:
                oc = outcomes.get(p.word)
                n_src = len(oc.sources) if oc else 1
                grade = oc.grade if oc else ""
                conf = round(oc.confidence, 2) if oc else None
                lines.append(f"   [research] ARL '{p.word}': {grade} evidence, "
                             f"{n_src} source(s), confidence {conf}, gates "
                             f"G1={report.g1_anchor_replay} "
                             f"G2={report.g2_model_integrity} "
                             f"G3={report.g3_locked_rules} "
                             f"G4={report.g4_utility} — COMMITTED")
                self.audit.append({"word": p.word, "outcome": "committed",
                                   "grade": grade, "confidence": conf,
                                   "sources": (oc.sources[:4] if oc else []),
                                   "urls": (oc.source_urls[:4] if oc else []),
                                   "gates": {k: v for k, v in report.gates.items()
                                             if v is not None},
                                   "mapping": p.mapping(), "phase": "commit"})
            return report
        except Exception as e:                 # a broken growth must never leak
            g._rollback(undo)
            shadow.restore()
            lines.append(f"   [research] growth refused (internal error: "
                         f"{type(e).__name__}: {e}) — live state restored")
            report.failed_gate = report.failed_gate or "internal"
            return report

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _hit_for(outcome: Outcome | None, prop):
        """The WordHit the ledger caches for future boots."""
        from ..webresearch import WordHit
        if outcome is not None and outcome.evidence:
            meanings = []
            for ev in outcome.evidence:
                if ev.answered:
                    meanings.extend(ev.meanings)
            if meanings:
                return WordHit(prop.word,
                               outcome.sources[0] if outcome.sources else prop.source,
                               meanings[:8])
        return WordHit(prop.word, prop.source,
                       [{"pos": prop.pos, "defs": [prop.gloss], "syns": []}])

    @staticmethod
    def _provenance_for(outcome: Outcome | None, report: GateReport) -> dict:
        oc = outcome
        return {
            "grade": (oc.grade if oc else "E4"),
            "extracted_definition": ((oc.gloss if oc else "") or "")[:200],
            "corroboration_count": (len(oc.sources) if oc else 1),
            "source_urls": ((oc.source_urls if oc else []) or [])[:6],
            "sources": ((oc.sources if oc else []) or [])[:6],
            "confidence": (round(oc.confidence, 2) if oc else None),
            "gate_results": {k: v for k, v in report.gates.items()
                             if v is not None},
        }

    def _refusal_line(self, w: str, outcome: Outcome | None,
                      lines: list[str]) -> None:
        """One honest line per word that did not make it, plus the strike."""
        g = self.growth
        if outcome is not None and outcome.why_not == "negative sample":
            return                     # already negative: no new refusal, no strike
        if outcome is not None and outcome.sources and outcome.prop is None:
            gloss = (outcome.gloss or "")[:58]
            pos = (outcome.hypothesis.pos if outcome.hypothesis else "noun")
            why = outcome.why_not or "maps to no NLCL rule"
            lines.append(f"   [research] '{w}': {outcome.sources[0]} knows it "
                         f"({pos}: \"{gloss}\") but {why} — skipped")
        elif outcome is not None and not outcome.sources:
            lines.append(f"   [research] '{w}': no source knows this word — "
                         "rules unchanged")
        g.stats["refusals"] += 1
        self.meta.log_negative(w, (outcome.why_not if outcome
                                   else "no evidence") or "unlearnable")

    # ------------------------------------------------------------ status
    def status_lines(self) -> list[str]:
        g = self.growth
        out = [f"   ARL: attempts<={self.MAX_ATTEMPTS}, "
               f"retries={g.stats.get('retries', 0)}, reflexive diagnoses="
               f"{g.stats.get('reflexive', 0)}, sandbox blocks="
               f"{g.stats.get('sandbox_blocks', 0)}"]
        out += self.meta.status_lines()
        return out
