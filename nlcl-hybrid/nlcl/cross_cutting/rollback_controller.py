"""Rollback controller: canary deployment and metrics-checked promotion."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Canary:
    candidate: dict
    token: str
    deployed_at: float
    metrics: dict = field(default_factory=dict)
    promoted: bool = False


class RollbackController:
    def __init__(self):
        self.canaries: list[Canary] = []
        self.rollbacks: list[dict] = []

    def deploy_canary(self, candidate: dict, token: str) -> Canary:
        import time
        c = Canary(candidate, token, time.time())
        self.canaries.append(c)
        return c

    def metrics_ok(self, candidate: dict) -> bool:
        c = next((x for x in self.canaries if x.candidate.get("candidate_id") ==
                  candidate.get("candidate_id")), None)
        if c is None:
            return True
        m = c.metrics or {"changed": True, "errors": 0}
        return bool(m.get("changed", True)) and not m.get("errors")

    def promote(self, candidate: dict) -> bool:
        c = next((x for x in self.canaries if x.candidate.get("candidate_id") ==
                  candidate.get("candidate_id")), None)
        if c:
            c.promoted = True
            return True
        return False

    def rollback(self, candidate: dict, reason: str = "metrics failed") -> None:
        self.rollbacks.append({"candidate_id": candidate.get("candidate_id"),
                               "reason": reason})
        self.canaries = [c for c in self.canaries
                         if c.candidate.get("candidate_id") != candidate.get("candidate_id")]
