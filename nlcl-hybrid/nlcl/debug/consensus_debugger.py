"""UDA debugger: quorum did not converge, split-brain, or a forged vote was seen."""
from __future__ import annotations


class ConsensusDebugger:
    layers = ['governance']
    components = []

    def diagnose(self, event: dict) -> dict:
        """One structured finding for an anomaly event of this domain."""
        payload = event.get("payload", {}) or {}
        return {
            "debugger": "ConsensusDebugger",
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
        return "re-run the vote with fresh keys; a forged signer must stay refused (Byzantine tolerance)"
