"""Data governance: what may be persisted, where, and for how long."""
from __future__ import annotations

RETENTION_DAYS = {
    "failures.jsonl": 90, "distillations.jsonl": 365, "skills.jsonl": 365,
    "audit.jsonl": None,          # the audit chain is never auto-deleted
    "learned_words.json": 365, "examples.jsonl": 90, "hybrid_metrics.json": 90,
}


class DataGovernance:
    def __init__(self, home):
        from pathlib import Path
        self.home = Path(home) if home else None

    def classify(self, name: str) -> str:
        if name.startswith("audit"):
            return "immutable-ledger"
        if name in ("failures.jsonl", "examples.jsonl"):
            return "pii-possible"          # user sentences; retention applies
        return "internal"

    def retention_days(self, name: str) -> int | None:
        for key, days in RETENTION_DAYS.items():
            if name.startswith(key):
                return days
        return 30

    def sweep(self) -> list[str]:
        """Delete expired files per the retention table (audit never)."""
        import time
        removed = []
        if not self.home or not self.home.exists():
            return removed
        for p in self.home.iterdir():
            days = self.retention_days(p.name)
            if days is None:
                continue
            age = time.time() - p.stat().st_mtime
            if age > days * 86400:
                p.unlink()
                removed.append(p.name)
        return removed
