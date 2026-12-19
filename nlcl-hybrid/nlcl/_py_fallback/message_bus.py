"""Fallback message bus: signed envelopes, dispatch, dead-letter, request/response.

Mirrors ``py_message_bus.rs``: publishes must be signed by a REGISTERED
sender, unknown senders and invalid signatures go to the dead letter queue,
messages with no subscribers are dead-lettered, and Response envelopes route
back by parent_span_id.
"""
from __future__ import annotations

import queue
import threading
import uuid

from . import verify_ed25519

_MAX_PAYLOAD = 4 * 1024 * 1024


def _canonical(env: dict) -> bytes:
    import json
    e = dict(env)
    e["signature"] = []
    return json.dumps(e, sort_keys=True, separators=(",", ":")).encode()


class PyBusSubscription:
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


class PyMessageBus:
    def __init__(self, seed_hex: str | None = None):
        from . import seed_key
        # a per-process random seed unless the caller pins one — a bus
        # must never sign with a repo-shipped key (review finding #1)
        import secrets as _secrets
        self._seed = seed_hex or _secrets.token_bytes(32).hex()
        self._sk = seed_key(self._seed)
        self._started = False
        self._verifiers: dict[str, str] = {}
        self._subs: dict[str, queue.Queue] = {}
        self._pending: dict[str, queue.Queue] = {}
        self._dead: list[tuple[str, dict, str]] = []
        self._lock = threading.Lock()

    @staticmethod
    def from_seed(seed_hex: str) -> "PyMessageBus":
        return PyMessageBus(seed_hex)

    def start(self) -> None:
        self.register_verifier("python", self.verifying_key_hex())
        self._started = True

    def shutdown(self) -> None:
        self._started = False

    def verifying_key_hex(self) -> str:
        return self._sk.verify_key.encode().hex()

    def register_verifier(self, sender_id: str, vk_hex: str) -> None:
        self._verifiers[sender_id] = vk_hex

    def publish(self, topic: str, payload: dict, layer: str = "kernel") -> None:
        import json
        if not self._started:
            raise RuntimeError("bus not started")
        body = json.dumps(payload)
        if len(body) > _MAX_PAYLOAD:
            raise RuntimeError("payload too large")
        env = {
            "event_id": str(uuid.uuid4()), "trace_id": str(uuid.uuid4()),
            "span_id": str(uuid.uuid4()), "parent_span_id": None,
            "layer": layer, "component": "python", "topic": topic,
            "payload": {"kind": "event", "name": topic, "body": payload},
            "tenant_id": "default", "sender_id": "python",
        }
        sig = self._sk.sign(_canonical(env)).signature
        self._dispatch(topic, env, sig)

    def _dispatch(self, topic: str, env: dict, sig: bytes) -> None:
        vk = self._verifiers.get(env.get("sender_id", ""))
        if not vk:
            self._dead_letter(topic, env, "unknown_sender")
            return
        if not verify_ed25519(vk, _canonical(env), sig):
            self._dead_letter(topic, env, "invalid_signature")
            return
        if env["payload"].get("kind") == "response":
            q = self._pending.pop(env.get("parent_span_id") or "", None)
            if q is not None:
                q.put(env)
                return
        sub = self._subs.get(topic)
        if sub is None:
            self._dead_letter(topic, env, "no_subscription")
            return
        sub.put(self._to_record(env))

    def _dead_letter(self, topic: str, env: dict, reason: str) -> None:
        with self._lock:
            if len(self._dead) >= 4096:
                self._dead.pop(0)
            self._dead.append((topic, env, reason))

    def subscribe(self, topic: str) -> PyBusSubscription:
        q = self._subs.setdefault(topic, queue.Queue(maxsize=1024))
        return PyBusSubscription(q)

    def request(self, topic: str, method: str, args: dict, timeout_ms: int = 100) -> dict:
        import json
        if not self._started:
            raise RuntimeError("bus not started")
        rid = str(uuid.uuid4())
        env = {
            "event_id": rid, "trace_id": rid, "span_id": rid, "parent_span_id": None,
            "layer": "kernel", "component": "python", "topic": topic,
            "payload": {"kind": "request", "method": method, "args": args},
            "tenant_id": "default", "sender_id": "python",
        }
        sig = self._sk.sign(_canonical(env)).signature
        # a responder must subscribe and reply with parent_span_id = event_id
        q: queue.Queue = queue.Queue(maxsize=1)
        self._pending[rid] = q
        self._dispatch(topic, env, sig)
        try:
            resp = q.get(timeout=max(timeout_ms, 1) / 1000.0)
        except queue.Empty:
            self._pending.pop(rid, None)
            raise RuntimeError(f"request timeout ({timeout_ms} ms)")
        p = resp["payload"]
        if p.get("kind") == "response":
            return {"ok": bool(p.get("ok")), "body": p.get("body")}
        return {"ok": False, "body": p.get("reason", "no response")}

    def dead_letter_count(self) -> int:
        with self._lock:
            return len(self._dead)

    def dead_letter_reasons(self) -> list[str]:
        with self._lock:
            return [r for _, _, r in self._dead]

    def topics(self) -> list[str]:
        return list(self._subs)

    @staticmethod
    def _to_record(env: dict) -> dict:
        return {
            "event_id": env["event_id"], "topic": env["topic"],
            "sender_id": env["sender_id"], "layer": env["layer"],
            "component": env["component"], "payload": env["payload"],
        }
