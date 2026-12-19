"""Emergent behavior monitor: flags statistically unusual patterns."""
from __future__ import annotations

from collections import Counter, deque


class EmergentBehaviorMonitor:
    def __init__(self, window: int = 200, sigma: float = 3.0):
        self.window = deque(maxlen=window)
        self.sigma = sigma
        self.alerts: list[dict] = []

    def record(self, kind: str, detail: dict | None = None) -> None:
        self.window.append((kind, detail or {}))
        if self._burst(kind):
            self.alerts.append({"kind": kind, "reason": "rate anomaly",
                                 "count": self._count(kind)})

    def _count(self, kind: str) -> int:
        return sum(1 for k, _ in self.window if k == kind)

    def _burst(self, kind: str) -> bool:
        n = self._count(kind)
        total = max(len(self.window), 1)
        # a kind occupying more than a third of the window is anomalous
        return n > total / 3 and n >= 12

    def report(self) -> dict:
        kinds = Counter(k for k, _ in self.window)
        return {"window": len(self.window), "kinds": dict(kinds),
                "alerts": self.alerts[-5:]}
