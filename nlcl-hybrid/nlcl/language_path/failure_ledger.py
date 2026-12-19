"""failure_ledger — every refusal/failure is recorded as training evidence.

v5.1/v5.3 wrote ``failures.jsonl`` from the runtime; the hybrid language path
owns the ledger here. ``:train`` (or ``nlcl train``) replays each record as a
must-not-execute guard, and the Governance Plane reads the same file for the
LG4 failure-ledger gate and the failure-ledger-search (D3) of distillation.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path


class FailureLedger:
    def __init__(self, home: Path | str | None):
        self.home = Path(home) if home else None

    @property
    def path(self) -> Path | None:
        return (self.home / "failures.jsonl") if self.home else None

    def record(self, text: str, error: str, routing: str | None = None,
               llm: dict | None = None) -> dict | None:
        """Append one failure record; returns it (or None when disabled)."""
        if self.path is None:
            return None
        rec = {"text": text, "error": str(error)[:300],
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        if routing:
            rec["routing"] = routing
        if llm is not None:
            rec["llm"] = {k: v for k, v in llm.items() if k != "raw"} \
                if isinstance(llm, dict) else str(llm)[:200]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            return None
        return rec

    def entries(self) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        out = []
        try:
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        continue
        except OSError:
            return []
        return out

    def guards(self) -> list[dict]:
        """Records suitable as must-not-execute guards (``:train``)."""
        guards = []
        for e in self.entries():
            t = str(e.get("text", "")).strip()
            err = str(e.get("error", ""))
            # only refusals of natural sentence shapes; not LLM transport noise
            if t and not t.startswith(":") and len(t.split()) >= 2 and err \
                    and "HTTP" not in err and "timeout" not in err.lower():
                guards.append({"text": t, "reason": err[:160]})
        return guards

    def contains(self, text: str) -> bool:
        needle = re.sub(r"\s+", " ", text.strip().lower())
        return any(re.sub(r"\s+", " ", str(e.get("text", "")).strip().lower()) == needle
                   for e in self.entries())

    def stats(self) -> dict:
        es = self.entries()
        by = {}
        for e in es:
            by[e.get("routing", "rule")] = by.get(e.get("routing", "rule"), 0) + 1
        return {"total": len(es), "by_routing": by}
