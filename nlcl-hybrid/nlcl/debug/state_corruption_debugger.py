"""UDA debugger: content-hash mismatch in a state stream, or a torn write."""
from __future__ import annotations


class StateCorruptionDebugger:
    layers = ['kernel']
    components = []

    def diagnose(self, event: dict) -> dict:
        """One structured finding for an anomaly event of this domain."""
        payload = event.get("payload", {}) or {}
        return {
            "debugger": "StateCorruptionDebugger",
            "root_cause": self.root_cause(payload, event),
            "repair": self._repair_hint(payload, event),
            "severity": "critical" if str(event.get("event_type")) == "error" else "warning",
        }

    def root_cause(self, payload: dict, event: dict) -> str:
        c = event.get("component", "unknown")
        detail = payload.get("detail") or payload.get("reason") or str(payload)[:120]
        return f"[{c}] {detail}"

    def _repair_hint(self, payload: dict, event: dict) -> str:
        return "route a repair goal to the evolution plane; replay the failing case as a guard"

    def _repair_hint(self, payload, event):
        return "roll the stream back to the last verified entry; re-derive from the audit chain (cold start)"
