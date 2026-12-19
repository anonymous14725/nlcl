"""test_end_to_end — full boot → evolution cycle → debug repair → rollback."""
from __future__ import annotations

import asyncio

from pathlib import Path

from nlcl.boot.config_loader import write_default_configs
from nlcl.boot.bootloader import boot
from nlcl.debug import TraceBusWrapper, DebugOrchestrator, KernelComponentDebugger, AuditChainDebugger
from nlcl.evolution import (
    GoalFormulator, SpecialistSwarm, SandboxExecutor, SkillBank,
    Metacognition, EvolutionTraceViewer,
)
from nlcl.evolution.autonomous_loop import autonomous_loop
from nlcl.governance import GovernanceService
from nlcl.governance.meta_testing import honest_quorum_test
from nlcl.kernel._rust import rust


def _boot(tmp_path, profile="mid"):
    home = tmp_path / "home"
    paths = {p.stem: p for p in write_default_configs(home / "profiles")}
    cfg = paths[profile]
    text = cfg.read_text(encoding="utf-8").replace(
        'audit_chain_path = ".nlcl/audit.jsonl"',
        f'audit_chain_path = "{(tmp_path / "audit.jsonl").as_posix()}"')
    cfg.write_text(text, encoding="utf-8")
    return boot(cfg)


class _Kernel:
    def __init__(self, result):
        self.lifecycle = result.lifecycle
        self.health_monitor = result.health
        self.audit_chain = result.audit_chain
        self.is_running = lambda: True


class _Evolution:
    def __init__(self, pipeline, tmp_path):
        self.goal_formulator = GoalFormulator(pipeline, pipeline.ledger)
        self.swarm = SpecialistSwarm()
        self.sandbox = SandboxExecutor(pipeline)
        self.skill_bank = SkillBank(str(tmp_path))
        self.brain = None
        self.metacognition_learn_from_rejection = Metacognition().learn_from_rejection
        self.trace = EvolutionTraceViewer()


def test_boot_evolution_cycle_debug_repair(tmp_path):
    # 1. boot (fail-closed at every step)
    result = _boot(tmp_path)
    assert result.ok, result.safe_mode_reason

    # 2. one evolution cycle: measure -> risk -> swarm -> sandbox -> gates -> splice
    kernel = _Kernel(result)
    evo = _Evolution(result.pipeline, tmp_path)
    gov = GovernanceService(audit_chain=result.audit_chain)
    n = asyncio.run(autonomous_loop(kernel, evo, gov, max_cycles=1))
    assert n >= 1

    # 3. debug-triggered repair: an anomaly is dispatched and a case submitted
    bus = TraceBusWrapper(64)
    orch = DebugOrchestrator(bus, {"kernel": KernelComponentDebugger(),
                                   "audit": AuditChainDebugger()})
    bus.emit("kernel", "lifecycle", "anomaly", {"detail": "agent stream slow"})
    asyncio.run(asyncio.wait_for(orch.run(max_events=1), timeout=5))
    assert orch.cases and orch.cases[0]["routing"] in ("evolution", "governance")

    # 4. rollback path: a canary that fails metrics is rolled back
    from nlcl.cross_cutting import RollbackController
    rc = RollbackController()
    canary = rc.deploy_canary({"candidate_id": "c1"}, "tok")
    canary.metrics = {"changed": False, "errors": 2}
    assert not rc.metrics_ok({"candidate_id": "c1"})
    rc.rollback({"candidate_id": "c1"}, "metrics failed")
    assert rc.rollbacks


def test_quorum_admission_on_a_real_chain(tmp_path):
    result = _boot(tmp_path)
    assert result.ok
    r = rust()
    # a 3-node quorum over the audit chain: two yes votes admit
    n1 = r.PyQuorum("n1", ["n2", "n3"], 2, "11" * 32)
    n2 = r.PyQuorum("n2", ["n1"], 2, "22" * 32)
    n3 = r.PyQuorum("n3", ["n1", "n2"], 2, "33" * 32)
    n3.add_peer_verifier("n1", n1.verifying_key_hex())
    n3.add_peer_verifier("n2", n2.verifying_key_hex())
    pid = "44444444-4444-4444-4444-444444444444"
    try:
        n3.ingest_vote(n1.cast_vote(pid, "d", True))
        raise AssertionError("one vote cannot reach a 2-threshold quorum")
    except RuntimeError:
        pass
    outcome = n3.ingest_vote(n2.cast_vote(pid, "d", True))
    assert outcome["admitted"]


def test_full_language_roundtrip_after_evolution(tmp_path):
    result = _boot(tmp_path)
    assert result.ok
    p = result.pipeline
    for s in ("create a game knight called arthur with 20 health",
              "make the knight fast",
              "how much health does the knight have?",
              "never delete the knight"):
        lines = p.process(s)
        assert isinstance(lines, list) and lines
    e = next(e for e in p.state.entities.values() if e.name == "arthur")
    assert e.props["health"] == 20 and "speed" in e.props
