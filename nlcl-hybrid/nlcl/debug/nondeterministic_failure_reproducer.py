"""UDA debugger: a failure that appears only under some PYTHONHASHSEED values."""
from __future__ import annotations


class NondeterministicFailureReproducer:
    layers = ['language', 'evolution']
    components = []

    def diagnose(self, event: dict) -> dict:
        """One structured finding for an anomaly event of this domain."""
        payload = event.get("payload", {}) or {}
        return {
            "debugger": "NondeterministicFailureReproducer",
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
        return "pin PYTHONHASHSEED 0..4 and re-run; the divergent seed names the ordering dependency"
