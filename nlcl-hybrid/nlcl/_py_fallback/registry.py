"""Fallback service registry: consistent-hash ring (blake2b) + health-aware lookup."""
from __future__ import annotations

import uuid as _uuid

from . import blake3_like


def _h64(key: str) -> int:
    return int.from_bytes(blake3_like(key.encode())[:8], "little")


class PyServiceRegistry:
    def __init__(self):
        self._entries: dict[str, list[dict]] = {}
        self._ring: dict[int, tuple[str, str]] = {}
        self._vnode = 0

    def register(self, entry: dict) -> None:
        e = dict(entry)
        if isinstance(e.get("agent_id"), str):
            e["agent_id"] = e["agent_id"]
        self._entries.setdefault(e["capability"], []).append(e)
        for _ in range(16):
            k = f"{e['capability']}:{e['agent_id']}:{self._vnode}"
            self._vnode += 1
            self._ring[_h64(k)] = (e["capability"], e["agent_id"])

    def unregister(self, agent_id: str) -> None:
        self._entries = {c: [e for e in v if e["agent_id"] != agent_id]
                         for c, v in self._entries.items()}
        self._entries = {c: v for c, v in self._entries.items() if v}
        self._ring = {h: v for h, v in self._ring.items() if v[1] != agent_id}

    def lookup(self, capability: str, tenant: str) -> dict:
        cands = self._entries.get(capability)
        if not cands:
            raise LookupError(f"registry error: unknown capability {capability}")
        healthy = [e for e in cands if e.get("tenant_id") == tenant and e.get("health", True)]
        if not healthy:
            raise LookupError(f"registry error: no healthy {capability} for tenant {tenant}")
        return dict(min(healthy, key=lambda e: float(e.get("load", 0.0))))

    def lookup_ring(self, key: str):
        if not self._ring:
            return None
        k = _h64(key)
        hit = next((h for h in sorted(self._ring) if h >= k), sorted(self._ring)[0])
        cap, aid = self._ring[hit]
        return {"capability": cap, "agent_id": aid}

    def mark_unhealthy(self, agent_id: str) -> None:
        for v in self._entries.values():
            for e in v:
                if e["agent_id"] == agent_id:
                    e["health"] = False

    def capabilities(self) -> list:
        return list(self._entries)
