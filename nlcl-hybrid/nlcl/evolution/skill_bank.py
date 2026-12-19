"""Skill bank: admitted refinements become first-class skills with tokens."""
from __future__ import annotations

import json
import time
from pathlib import Path


class SkillBank:
    """Admitted candidates land here: a versioned, reviewable list of skills
    (word meanings, gate tunings, macros). The language path and the quorum
    both read this file; nothing enters outside governance."""

    def __init__(self, home: Path | str | None):
        self.home = Path(home) if home else None

    @property
    def path(self) -> Path | None:
        return (self.home / "skills.jsonl") if self.home else None

    def add(self, skill: dict) -> dict | None:
        if self.path is None:
            return None
        rec = dict(skill)
        rec["admitted_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            return None
        return rec

    def skills(self) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        out = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    continue
        return out

    def has(self, word: str) -> bool:
        return any(s.get("word") == word for s in self.skills())

    def stats(self) -> dict:
        ss = self.skills()
        by = {}
        for s in ss:
            by[s.get("kind", "?")] = by.get(s.get("kind", "?"), 0) + 1
        return {"total": len(ss), "by_kind": by}
