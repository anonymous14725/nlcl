"""test_debug_uda — trace bus, orchestrator dispatch, debugger findings."""
from __future__ import annotations

import asyncio

import pytest

from nlcl.debug import (
    TraceBusWrapper, DebugOrchestrator, events_from,
    GovernanceSelfDebugger, KernelComponentDebugger, ConsensusDebugger,
    PerformanceRegressionDebugger, ChaosEngineer, InteractiveDebugSession,
    PostMortemEngine, AuditChainDebugger, ModelDriftDetector,
    TenantIsolationDebugger, NondeterministicFailureReproducer,
    SafeModeDebugger, StateCorruptionDebugger, SwarmQualityDebugger,
    MessageBusDebugger,
)


def test_trace_bus_routes_by_layer():
    bus = TraceBusWrapper(64)
    bus.emit("governance", "gate_service", "anomaly", {"detail": "verdict inconsistent"})
    evs = events_from(bus.subscriptions["governance"])
    assert len(evs) == 1 and evs[0]["component"] == "gate_service"


def test_debugger_finding_shape():
    d = AuditChainDebugger()
    f = d.diagnose({"event_type": "error", "component": "audit_chain",
                    "payload": {"reason": "chain broken at leaf X"}})
    assert f["debugger"] == "AuditChainDebugger"
    assert f["severity"] == "critical"
    assert "audit_chain" in f["root_cause"]


def test_all_fifteen_debuggers_produce_findings():
    debuggers = [GovernanceSelfDebugger(), KernelComponentDebugger(), ConsensusDebugger(),
                 PerformanceRegressionDebugger(), ChaosEngineer(), InteractiveDebugSession(),
                 PostMortemEngine(), AuditChainDebugger(), ModelDriftDetector(),
                 TenantIsolationDebugger(), NondeterministicFailureReproducer(),
                 SafeModeDebugger(), StateCorruptionDebugger(), SwarmQualityDebugger(),
                 MessageBusDebugger()]
    assert len(debuggers) == 15
    for d in debuggers:
        f = d.diagnose({"event_type": "anomaly", "component": "x", "payload": {}})
        assert set(f) >= {"debugger", "root_cause", "repair", "severity"}


def test_orchestrator_dispatches_matching_debugger():
    bus = TraceBusWrapper(64)
    orch = DebugOrchestrator(bus, {"gov": GovernanceSelfDebugger(),
                                   "kernel": KernelComponentDebugger()})
    bus.emit("governance", "gate_service", "anomaly", {"detail": "verdict inconsistent"})
    bus.emit("kernel", "lifecycle", "error", {"reason": "spawn refused"})
    n = asyncio.run(asyncio.wait_for(orch.run(max_events=2), timeout=5))
    assert n == 2 and len(orch.cases) == 2
    kinds = {c["debuggers"][0]["debugger"] for c in orch.cases}
    assert kinds == {"GovernanceSelfDebugger", "KernelComponentDebugger"}


def test_orchestrator_routes_critical_to_governance():
    bus = TraceBusWrapper(64)
    orch = DebugOrchestrator(bus, {"gov": GovernanceSelfDebugger()})
    bus.emit("governance", "gate_service", "error", {"detail": "bypass suspected"})
    asyncio.run(asyncio.wait_for(orch.run(max_events=1), timeout=5))
    assert orch.cases[0]["routing"] == "governance"


def test_orchestrator_correlates_errors():
    bus = TraceBusWrapper(64)

    class Exploding:
        layers = ["kernel"]

        def diagnose(self, event):
            raise RuntimeError("boom")

    orch = DebugOrchestrator(bus, {"good": KernelComponentDebugger(), "bad": Exploding()})
    bus.emit("kernel", "lifecycle", "anomaly", {"detail": "x"})
    asyncio.run(asyncio.wait_for(orch.run(max_events=1), timeout=5))
    c = orch.cases[0]
    assert len(c["debuggers"]) == 1 and c["errors"] == ["boom"]
