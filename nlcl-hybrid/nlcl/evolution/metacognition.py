"""Metacognition of the evolution plane: learn from rejections and rollbacks."""
from __future__ import annotations


class Metacognition:
    """A bounded memory of what governance refused and why, so the swarm
    stops proposing the same rejected shape (v5.3's learn_from_rejection)."""

    def __init__(self, max_entries: int = 128):
        self.entries: list[dict] = []
        self.max_entries = max_entries

    def learn_from_rejection(self, diagnosis: str) -> None:
        self.entries.append({"kind": "rejection", "diagnosis": str(diagnosis)[:200]})
        self._trim()

    def learn_from_rollback(self, candidate: dict) -> None:
        self.entries.append({"kind": "rollback", "candidate": str(candidate.get("kind", "?")),
                             "digest": candidate.get("digest", "")})
        self._trim()

    def _trim(self) -> None:
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def seen_rejection(self, diagnosis: str) -> bool:
        needle = str(diagnosis)[:80]
        return any(needle in str(e["diagnosis"]) or str(e["diagnosis"])[:80] in needle
                   for e in self.entries if e["kind"] == "rejection")

    def stats(self) -> dict:
        return {"rejections": sum(1 for e in self.entries if e["kind"] == "rejection"),
                "rollbacks": sum(1 for e in self.entries if e["kind"] == "rollback")}
