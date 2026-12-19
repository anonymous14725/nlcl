"""Fallback debug trace bus: per-(tenant, layer) broadcast queues."""
from __future__ import annotations

import queue
import threading
import time
import uuid


class PyDebugSubscription:
    def __init__(self, q: "queue.Queue[dict]"):
        self._q = q

    def try_recv(self):
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def recv(self, timeout: float | None = None):
        try:
            return self._q.get(timeout=timeout) if timeout else self._q.get()
        except queue.Empty:
            return None


class PyDebugBus:
    def __init__(self, buffer: int = 256):
        self._channels: dict[str, "queue.Queue[dict]"] = {}
        self._buffer = max(int(buffer), 1)
        self._lock = threading.Lock()

    @staticmethod
    def _key(tenant: str, layer: str) -> str:
        return f"{tenant}:{layer}".lower()

    def subscribe(self, tenant: str, layer: str) -> PyDebugSubscription:
        with self._lock:
            q = self._channels.setdefault(self._key(tenant, layer),
                                         queue.Queue(maxsize=self._buffer))
        return PyDebugSubscription(q)

    def emit(self, event: dict) -> None:
        e = dict(event)
        layer = str(e.get("layer", "kernel")).lower()
        with self._lock:
            q = self._channels.get(self._key(str(e.get("tenant_id", "default")), layer))
        if q is None:
            return
        rec = {"event_id": e.get("event_id") or str(uuid.uuid4()),
               "layer": layer, "component": e.get("component", "unknown"),
               "event_type": e.get("event_type", "info"), "payload": e.get("payload"),
               "tenant_id": e.get("tenant_id", "default"),
               "timestamp": e.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ"),
               "signed_by": e.get("signed_by", "debug_bus")}
        try:
            q.put_nowait(rec)
        except queue.Full:
            pass

    def channels(self) -> list:
        with self._lock:
            return list(self._channels)
