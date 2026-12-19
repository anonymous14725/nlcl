"""Domain lifecycle: module domains born, quarantined, retired."""
from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class DomainEvent:
    domain: str
    kind: str          # born | quarantined | retired | refreshed
    detail: str = ""
    ts: float = field(default_factory=time.time)


class DomainLifecycle:
    def __init__(self, registry: dict | None = None):
        self.registry = registry if registry is not None else {}
        self.events: list[DomainEvent] = []

    def born(self, domain: str) -> None:
        self.events.append(DomainEvent(domain, "born"))
        self.registry[domain] = {"since": time.time(), "state": "active"}

    def refresh(self, domain: str) -> None:
        self.events.append(DomainEvent(domain, "refreshed"))

    def quarantine(self, domain: str, reason: str) -> None:
        self.events.append(DomainEvent(domain, "quarantined", reason))
        if domain in self.registry:
            self.registry[domain]["state"] = "quarantined"

    def retire(self, domain: str) -> None:
        self.events.append(DomainEvent(domain, "retired"))
        self.registry.pop(domain, None)

    def active(self) -> list[str]:
        return [d for d, v in self.registry.items() if v["state"] == "active"]
