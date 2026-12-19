"""UDA — Debug Orchestrator (blueprint §6.6).

Subscribes to the debug trace bus; on anomaly/error, dispatches the matching
debugger(s) in parallel, correlates findings, submits a DebugCase routed to
the Evolution Plane (repair goal), Governance (Risk C), or a human.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

from .trace_bus import TraceBusWrapper

log = logging.getLogger(__name__)


class DebugOrchestrator:
    def __init__(self, trace_bus: TraceBusWrapper, debuggers: dict):
        self.trace_bus = trace_bus
        self.debuggers = debuggers          # name -> debugger instance
        self.cases: list[dict] = []

    async def run(self, max_events: int | None = None):
        """Consume events; dispatch matching debuggers; submit DebugCases."""
        # the standing subscriptions were created before any emit; poll those
        subs = self.trace_bus.subscriptions
        seen = 0
        while True:
            for layer, sub in subs.items():
                ev = sub.try_recv()
                if ev is None:
                    continue
                seen += 1
                if str(ev.get("event_type")) not in ("anomaly", "error"):
                    if max_events is not None and seen >= max_events:
                        return len(self.cases)
                    continue
                if max_events is not None and seen >= max_events:
                    await self._handle(ev)
                    return len(self.cases)
                await self._handle(ev)
            if max_events is not None and seen >= max_events:
                return len(self.cases)
            await asyncio.sleep(0.01)

    async def _handle(self, event: dict) -> dict:
        layer = event.get("layer", "kernel")
        component = event.get("component", "")
        matching = [d for d in self.debuggers.values()
                    if layer in getattr(d, "layers", []) or component in getattr(d, "components", [])]
        if not matching:
            log.warning("no debugger for %s/%s", layer, component)
            return {}
        results = await asyncio.gather(*(self._safe(d, event) for d in matching),
                                        return_exceptions=True)
        case = self._correlate(event, results)
        await self._submit(case)
        return case

    @staticmethod
    async def _safe(debugger, event):
        return debugger.diagnose(event)

    def _correlate(self, event, results):
        findings = [r for r in results if isinstance(r, dict)]
        errors = [str(r) for r in results if isinstance(r, Exception)]
        routing = "governance" if any(f.get("severity") == "critical" for f in findings) else "evolution"
        return {
            "case_id": str(uuid.uuid4())[:8],
            "event": {"event_id": event.get("event_id"), "layer": event.get("layer"),
                      "component": event.get("component"), "event_type": event.get("event_type")},
            "debuggers": findings,
            "errors": errors,
            "routing": routing,
        }

    async def _submit(self, case):
        log.info("debug case submitted: %s (routing=%s)", case["case_id"], case["routing"])
        self.cases.append(case)
