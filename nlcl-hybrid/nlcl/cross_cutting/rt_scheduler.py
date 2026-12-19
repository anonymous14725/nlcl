"""RT scheduler (§10.14): admission control for latency-bound work.

Honest scope: rate-monotonic admission test only (utilization bound for
classic RM). The actual preemptive scheduler is the OS's job.
"""
from __future__ import annotations

import math


class RtScheduler:
    def __init__(self):
        self.tasks: list[dict] = []

    def add(self, name: str, period_ms: int, budget_ms: int) -> None:
        self.tasks.append({"name": name, "period": period_ms, "budget": budget_ms})

    def utilization(self) -> float:
        return sum(t["budget"] / t["period"] for t in self.tasks)

    def schedulable(self) -> tuple[bool, str]:
        n = len(self.tasks)
        if n == 0:
            return True, "no tasks"
        u = self.utilization()
        bound = n * (2 ** (1 / n) - 1)
        if u <= bound:
            return True, f"RM-admissible (U={u:.3f} <= {bound:.3f})"
        return False, f"utilization {u:.3f} exceeds RM bound {bound:.3f}"
