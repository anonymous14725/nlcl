"""Observability analyzer (Python policy over Rust-recorded traces)."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class TraceStats:
    events: int = 0
    by_kind: dict = field(default_factory=dict)
    anomalies: list = field(default_factory=list)


class ObservabilityAnalyzer:
    """Consumes trace events (from the message bus / debug bus), keeps a
    bounded window, and flags anomalies for the UDA orchestrator."""

    def __init__(self, window: int = 512):
        self.window = deque(maxlen=window)
        self.anomaly_threshold = 0.1

    def record(self, event: dict) -> None:
        self.window.append(event)
        if str(event.get("event_type", "")).lower() in ("anomaly", "error"):
            self.notify_anomaly(event)

    def notify_anomaly(self, event: dict) -> dict:
        return {"event_id": event.get("event_id"),
                "kind": "anomaly", "component": event.get("component"),
                "detail": event.get("payload")}

    def stats(self) -> TraceStats:
        kinds = Counter(e.get("event_type", "info") for e in self.window)
        anomalies = [e for e in self.window if e.get("event_type") in ("anomaly", "error")]
        return TraceStats(len(self.window), dict(kinds), anomalies)

    def monitor_window(self, candidate: dict) -> dict:
        """Watch a freshly-spliced candidate for the canary window."""
        return {"candidate": candidate.get("id", "?"), "watching": True}
