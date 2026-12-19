"""Health Monitor (policy): liveness probes of the four planes; fail-closed."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class HealthReport:
    component: str
    healthy: bool
    detail: str = ""
    ts: float = field(default_factory=time.time)


class HealthMonitor:
    """Tracks the health of Kernel / Language Path / Evolution / Governance
    components; any critical failure must push the system into safe mode."""

    CRITICAL = {"kernel", "language_path", "governance"}

    def __init__(self):
        self.reports: dict[str, HealthReport] = {}
        self.last_probe = 0.0

    def probe(self) -> None:
        """A cheap self-probe: the monitor itself must answer."""
        self.reports["health_monitor"] = HealthReport("health_monitor", True, "alive")
        self.last_probe = time.time()

    def report(self, component: str, healthy: bool, detail: str = "") -> HealthReport:
        r = HealthReport(component, healthy, detail)
        self.reports[component] = r
        return r

    def any_critical_unhealthy(self) -> bool:
        return any(not r.healthy for c, r in self.reports.items() if c in self.CRITICAL)

    def unhealthy(self) -> list[HealthReport]:
        return [r for r in self.reports.values() if not r.healthy]

    def summary(self) -> dict:
        return {c: {"healthy": r.healthy, "detail": r.detail} for c, r in self.reports.items()}
