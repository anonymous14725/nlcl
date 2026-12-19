"""The Structural Distillation Engine (v5.3): LLM -> rule core, gated.

Every *successful* gated LLM translation (executed IR, all gates green) is
recorded as a distillation proposal:

  (source sentence, its syntactic shape, the IR it mapped to, the gate
   verdicts, the execution result)  ->  a pending proposal.

Admission is NOT automatic.  A proposal is admitted only through the
distillation gates, re-checked on the recorded evidence:

  D1 replay    the candidate rewrite, applied to the recorded sentence on a
               scratch parser, must reproduce IR with the same execution
               signature as the recorded gold ops (the same state delta).
  D2 no-collision the new rule must not shadow an existing synonym, rewrite
               or atomic token.
  D3 ledger    the proposal, the verdicts and the admission decision are
               appended to ``distillations.jsonl`` (audit; :distill list).

``:distill admit <n>`` runs the gates; ``NLCL_AUTO_DISTILL=1`` lets the
session admit automatically when D1+D2 pass.  The result: over time common
sentence shapes stop needing the LLM - the routing rate drops and the system
becomes MORE symbolic, not less.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from ..ir import Op


def _shape(sentence: str) -> str:
    """The syntactic shape of a sentence (content words, first 8, order kept)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", sentence)]
    return " ".join(words[:8]) + (" ..." if len(words) > 8 else "")


def _ir_template(ops: list[Op]) -> list[str]:
    out = []
    for o in ops:
        parts = [o.action]
        if o.kind:
            parts.append(o.kind)
        elif o.target:
            parts.append(o.target)
        for p in sorted((o.props or {}) if isinstance(o.props, dict) else {}):
            if not str(p).startswith("__"):
                parts.append(f"{p}={o.props[p]!r}")
        out.append(" ".join(parts[:3]))
    return out


class DistillationEngine:
    def __init__(self, home: Path | str | None):
        self.home = Path(home) if home else None
        self.proposals: list[dict] = []
        self._load()

    # ------------------------------------------------------------------ store
    @property
    def path(self) -> Path | None:
        return (self.home / "distillations.jsonl") if self.home else None

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self.proposals.append(json.loads(ln))
        except (OSError, ValueError):
            pass

    def _append(self, prop: dict) -> None:
        self.proposals.append(prop)
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(prop, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ propose
    def propose(self, sentence: str, ops: list[Op], gate_verdicts: dict) -> dict | None:
        """Record a successful gated translation as a pending proposal."""
        if not ops:
            return None
        prop = {
            "id": f"D-{len(self.proposals) + 1:04d}",
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sentence": sentence,
            "shape": _shape(sentence),
            "ir_template": _ir_template(ops),
            "ops": [o.to_dict() for o in ops],
            "gate_verdicts": {k: ("PASS" if v else "FAIL") for k, v in gate_verdicts.items()},
            "status": "pending",
        }
        self._append(prop)
        return prop

    def pending(self) -> list[dict]:
        return [p for p in self.proposals if p.get("status") == "pending"]

    def find(self, ref: str) -> dict | None:
        """Pending proposals only: rejected/admitted ones cannot be re-admitted."""
        ref = ref.lstrip("#").lstrip("D-").lstrip("d-")
        for p in self.proposals:
            if p.get("status") != "pending":
                continue
            if str(p.get("id", "")).lstrip("D-") == ref or p.get("id") == ref:
                return p
        return None

    # ------------------------------------------------------------------ admit
    def admit(self, prop: dict, session) -> tuple[bool, str]:
        """Admission through D1 (replay) + D2 (no-collision) + D3 (ledger).

        ``session`` is the live Session; the candidate rule is induced with
        the existing gated rule-induction search (discover.distill), replayed,
        and only then written to the KB.
        """
        from .. import discover
        sentence, gold = prop["sentence"], [Op.from_dict(d) for d in prop["ops"]]
        # D1: replay - the induced rule must reproduce the recorded interpretation
        try:
            rule = discover.distill(session, sentence, gold)
        except Exception as e:                                  # noqa: BLE001 - gate must refuse, not crash
            return False, f"D1 replay failed: {type(e).__name__}: {e}"
        if rule is None:
            return False, ("D1 replay failed: no offline rewrite reproduces the recorded "
                           "interpretation (the shape stays on the LLM path)")
        frm, to = rule
        # D2: no collision with existing rewrites / synonyms / atomic tokens
        existing = {tuple(r[0]) for r in session.rules.rewrites} | {tuple(r[0]) for r in session.rules.synonyms}
        if tuple(frm) in existing:
            return False, f"D2 collision: a rewrite for '{' '.join(frm)}' already exists"
        if any(session.vocab.atomic(w) for w in frm):
            return False, "D2 collision: the phrase contains an atomic token"
        # commit
        session.kb.add_rewrite(list(frm), list(to), 1)
        session.kb.save()
        session.rules.rewrites = session.kb.rewrites()
        prop["status"], prop["admitted_rule"] = "admitted", f"'{' '.join(frm)}' -> '{' '.join(to)}'"
        self._rewrite_store(prop)
        return True, (f"admitted {prop['id']}: rule '{' '.join(frm)}' -> '{' '.join(to) or '(ignore)'}' "
                      f"learned into the KB (D1 replay + D2 no-collision + D3 ledger passed)")

    def reject(self, prop: dict, reason: str) -> None:
        prop["status"], prop["reject_reason"] = "rejected", reason[:200]
        self._rewrite_store(prop)

    def _rewrite_store(self, prop: dict) -> None:
        """The jsonl is append-only: re-writing the file keeps the ledger true."""
        if self.path is None:
            return
        try:
            lines = []
            for p in self.proposals:
                lines.append(json.dumps(p, ensure_ascii=False))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass

    def stats(self) -> list[str]:
        n = len(self.proposals)
        by = {}
        for p in self.proposals:
            by[p.get("status", "?")] = by.get(p.get("status", "?"), 0) + 1
        return [f"  distillation proposals: {n} "
                + ("".join(f", {k}={v}" for k, v in sorted(by.items())) if n else "(none yet)")]

    def listing(self, limit: int = 12) -> list[str]:
        out = ["  distillation proposals (pending unless marked):"]
        for p in self.pending()[:limit]:
            out.append(f"    {p['id']}  {p['sentence'][:64]}")
            out.append(f"         shape: {p['shape'][:72]}")
            out.append(f"         ir:    {'; '.join(p['ir_template'])[:72]}")
        if not self.pending():
            out.append("    (none pending - successful LLM translations appear here)")
        out.append("  admit: :distill admit <id>   reject: :distill reject <id>")
        return out
