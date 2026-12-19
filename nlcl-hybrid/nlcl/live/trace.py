"""TraceHub: the workbench's typed, ordered, replayable event stream.

The Rust debug bus stays the kernel's internal trace; the workbench needs a
simple fan-out hub every plane (dispatcher, vault, swap, watcher, boot) can
emit to without holding a lock.  Every event gets a sequence number —
subscribers (SSE streams) receive events in emit order, and late joiners can
replay the ring buffer.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass


@dataclass
class TraceEvent:
    seq: int
    at: float
    layer: str          # boot|language|tools|vault|swap|governance|security
    kind: str           # step name: classify, resolve, vault_write, ...
    payload: dict

    def to_dict(self) -> dict:
        return {"seq": self.seq, "at": self.at, "layer": self.layer,
                "kind": self.kind, "payload": self.payload}

    def sse(self) -> str:
        return f"data: {json.dumps(self.to_dict(), ensure_ascii=False)}\n\n"


class TraceHub:
    def __init__(self, ring: int = 512):
        self.ring: list[TraceEvent] = []
        self.ring_size = ring
        self._subs: list["queue.Queue[TraceEvent]"] = []
        self._seq = 0
        self._lock = threading.Lock()

    def emit(self, layer: str, kind: str, payload: dict | None = None):
        with self._lock:
            self._seq += 1
            ev = TraceEvent(self._seq, time.time(), layer, kind,
                            dict(payload or {}))
            self.ring.append(ev)
            if len(self.ring) > self.ring_size:
                self.ring.pop(0)
            subs = list(self._subs)
        for q in subs:
            q.put_nowait(ev)                 # never block the emitter

    # -------------------------------------------------------------- subscribers
    def subscribe(self, replay: int = 0) -> "queue.Queue[TraceEvent]":
        q: "queue.Queue[TraceEvent]" = queue.Queue()
        with self._lock:
            for ev in self.ring[-replay:] if replay else []:
                q.put_nowait(ev)
            self._subs.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def snapshot(self, n: int = 50) -> list[dict]:
        with self._lock:
            return [e.to_dict() for e in self.ring[-n:]]

    # ------------------------------------------------------------------ helper
    def sink(self, layer: str):
        """A callable sink: hub.sink('tools') -> fn(event_dict)."""
        def _sink(event: dict):
            kind = str(event.pop("step", event.get("type", "event")))
            self.emit(layer, kind, event)
        return _sink
