"""Evolution trace viewer: `:evolve-live` shows what the loop did and why."""
from __future__ import annotations

import time


class EvolutionTraceViewer:
    def __init__(self, max_entries: int = 256):
        self.entries: list[dict] = []
        self.max_entries = max_entries

    def record(self, kind: str, detail: dict) -> None:
        self.entries.append({"ts": time.strftime("%H:%M:%S"), "kind": kind, **detail})
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def render(self, limit: int = 12) -> list[str]:
        out = ["  evolution trace (most recent first):"]
        for e in reversed(self.entries[-limit:]):
            out.append(f"    [{e['ts']}] {e['kind']}: {e.get('detail', '')}")
        if not self.entries:
            out.append("    (no evolution cycles yet)")
        return out
