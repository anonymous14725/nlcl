"""UDA — Debug Trace Bus: thin Python wrapper over the Rust debug bus
(``PyDebugBus``/``PyDebugSubscription``), with layer routing helpers."""
from __future__ import annotations

from ..kernel._rust import rust

LAYERS = ("kernel", "language", "evolution", "governance")


class TraceBusWrapper:
    def __init__(self, buffer: int = 256):
        self.bus = rust().PyDebugBus(buffer)
        # standing subscriptions per layer, created up front so no early
        # event is lost before the orchestrator starts
        self.subscriptions = self.subscribe_all()

    def emit(self, layer: str, component: str, event_type: str, payload: dict,
             tenant: str = "default") -> None:
        self.bus.emit({"event_type": event_type, "component": component,
                      "payload": payload, "layer": layer, "tenant_id": tenant,
                      "signed_by": "trace_bus"})

    def subscribe(self, tenant: str = "default", layer: str = "kernel"):
        sub = self.bus.subscribe(tenant, layer)
        self.subscriptions[layer] = sub
        return sub

    def subscribe_all(self):
        """A subscription per layer (the orchestrator's view)."""
        return {layer: self.bus.subscribe("default", layer) for layer in LAYERS}

    def channels(self) -> list[str]:
        return self.bus.channels()


def events_from(sub) -> list[dict]:
    """Drain a subscription non-blockingly."""
    out = []
    while True:
        ev = sub.try_recv()
        if ev is None:
            return out
        out.append(ev)
