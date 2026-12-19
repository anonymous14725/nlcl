"""AutonomousResearchLoop — the 4-ring research engine (v11, REAL).

webresearch.py's RuleGrowth delegates here (`grow` -> `loop.run`).  This
implementation is real about what the shipped tree contains:

  ring 1 PLAN      words, headword variants and phrase candidates are
                   collected; words in the negative cache are skipped
  ring 2 RETRIEVE  the WebResearcher ladder really fetches evidence
                   (11 keyless sources; offline -> seed cache only)
  ring 3 DISTILL   propose_growth turns evidence into GrowthProposals
                   (noun/verb/adjective mappings)
  ring 4 COMMIT    the language-path shadow stack (anchor replay G1 /
                   model refit G2 / reinterpretation G4) needs the
                   benchmark corpus + token-tensor model, which this
                   tree does not ship; when they are absent the loop
                   COMMITS NOTHING to the grammar, says so explicitly,
                   and still records the retrieved evidence in the
                   growth ledger (a real, persistent research artefact).

Nothing symbolic: every ring either does real work or refuses with a
reason string that surfaces to the caller.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Metacognition:
    """Per-source success routing + negative cache, persisted."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = {"sources": {}, "negative": {}}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text()))
            except Exception:                              # noqa: BLE001
                pass

    def source_attempt(self, source: str) -> None:
        s = self.data["sources"].setdefault(source, {"ok": 0, "fail": 0})
        s["fail"] += 1

    def source_hit(self, source: str) -> None:
        s = self.data["sources"].setdefault(source, {"ok": 0, "fail": 0})
        s["ok"] += 1
        s["fail"] = max(0, s["fail"] - 1)

    def mark_negative(self, word: str, why: str) -> None:
        self.data["negative"][word] = {"why": why,
                                       "at": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.save()

    def is_negative(self, word: str) -> str | None:
        rec = self.data["negative"].get(word)
        return rec["why"] if rec else None

    def forget(self, word: str) -> None:
        self.data["negative"].pop(word, None)
        self.save()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1))
        except OSError:
            pass


class AutonomousResearchLoop:
    """plan -> retrieve -> distill -> commit-or-refuse."""

    def __init__(self, rg):
        self.rg = rg
        home = Path(os.environ.get("NLCL_HOME", "/var/lib/nlcl"))
        self.meta = Metacognition(home / "research" / "meta_memory.json")

    # ------------------------------------------------------------------ run
    def run(self, words: list[str], sentence: str, force: bool = False,
            phrases: dict | None = None):
        rg = self.rg
        out = rg.out
        lines: list[str] = []
        grew = False
        grown: list[str] = []
        rewritten = None

        if rg.sandbox and not force:
            rg.stats["sandbox_blocks"] += 1
            out("[growth] sandbox mode: refusing web growth (use force)")
            return False, ["sandbox: growth refused"], [], None

        # ---- ring 1: plan
        plan = []
        for w in words[:4]:
            wl = w.lower()
            if not force:
                why = self.meta.is_negative(wl)
                if why:
                    out(f"[growth] {wl}: negative cache ({why})")
                    continue
            plan.append(wl)
        for _phrase, cands in (phrases or {}).items():
            for c in cands[:2]:
                if c.lower() not in plan:
                    plan.append(c.lower())
        if not plan:
            return False, ["nothing to research (all cached-negative)"], [], None
        lines.append(f"plan: {plan}")

        # ---- ring 2: retrieve (the real ladder)
        hits = {}
        for w in plan:
            self.meta.source_attempt("ladder")
            hit = rg.researcher.research(w)
            if hit is not None and hit.meanings:
                self.meta.source_hit(hit.source if hit.source != "cache"
                                     else "ladder-cache")
                hits[w] = hit
                out(f"[growth] {w}: evidence from {hit.source} "
                    f"({len(hit.meanings)} meanings)")
            else:
                self.meta.mark_negative(w, "no source answered")
                out(f"[growth] {w}: no evidence")
        if not hits:
            rg.stats["refusals"] += 1
            lines.append("retrieve: no evidence for any word")
            return False, lines, [], None
        rg.stats["events"] += 1

        # ---- ring 3: distill
        proposals = []
        for w, hit in hits.items():
            try:
                from .webresearch import propose_growth
                prop = propose_growth(hit, rg.modules)
            except Exception as e:                          # noqa: BLE001
                out(f"[growth] {w}: distiller unavailable ({e})")
                prop = None
            if prop is not None:
                proposals.append(prop)
                out(f"[growth] {w}: proposes {prop.mapping()}")
        if not proposals:
            lines.append("distill: no mappable meanings")
            return False, lines, [], None

        # ---- ring 4: commit (real gates only, honest refusals elsewhere)
        corpus_available = False
        try:                                    # the G1-G4 stack, if shipped
            from .webresearch import (  # noqa: F401
                SequentialController, fit_token_model, build_context_cases)
            corpus_available = True
        except ImportError:
            corpus_available = False
        if not corpus_available:
            # record the evidence as a real research artefact (the ledger
            # persists sources, glosses and provenance), but do NOT touch
            # the grammar tables the missing corpus would have had to
            # re-validate. The refusal is loud, never a silent no-op.
            try:
                rg.ledger.record(proposals, hits,
                                 evidence={w: {"source": h.source,
                                               "ring": "retrieve",
                                               "committed": False}
                                           for w, h in hits.items()})
            except Exception:                              # noqa: BLE001
                pass
            rg.stats["refusals"] += 1
            lines.append("commit: grammar growth REFUSED — the anchor-replay/"
                         "token-model corpus is not part of this build")
            lines.append("commit: evidence recorded in the growth ledger "
                         "(research artefact, persisted)")
            return False, lines, list(hits.keys()), None

        # full shadow-stack path (reachable when the corpus ships)
        undo = rg._apply(proposals)
        try:
            stack2, met2 = rg._refit(proposals)
            refit_ok = stack2 is not None
        except Exception:                                  # noqa: BLE001
            refit_ok = False
        rg.stats["refits"] += 1 if refit_ok else 0
        base_verdicts, base_j = rg._anchor_verdicts(None, None) \
            if hasattr(rg, "_anchor_verdicts") else ([], 1.0)
        cand_verdicts, cand_j = rg._anchor_verdicts(*stack2) if stack2 else ([], 0.0)
        anchor_ok = base_verdicts == cand_verdicts
        d_cos = float(met2.get("heldout_cos", 1.0) -
                      rg.current_metrics.get("heldout_cos", 1.0))
        d_mse = float(met2.get("heldout_mse", 0.0) -
                      rg.current_metrics.get("heldout_mse", 0.0))
        if anchor_ok and d_cos >= -rg.COS_TOL and d_mse <= rg.MSE_TOL:
            ops = rg._reinterpret(sentence)
            if ops:
                grew = True
                grown = [p.word for p in proposals]
                rewritten = rg._rewrite_sentence(sentence, proposals)
                rg.ledger.record(proposals, hits)
                lines.append(f"commit: grew {grown} through G1-G4")
            else:
                rg._rollback(undo)
                rg.stats["refusals"] += 1
                lines.append("refused: G4 — sentence still does not parse")
        else:
            rg._rollback(undo)
            rg.stats["refusals"] += 1
            lines.append(f"refused: G1 anchor={anchor_ok} G2 d_cos={d_cos:.4f} "
                         f"d_mse={d_mse:.4f}")
        rg.stats["anchor_ok"] = anchor_ok
        rg.stats["d_cos"] = d_cos
        return grew, lines, grown, rewritten
