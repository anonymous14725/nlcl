"""test_live — the Self: loader gates, isolated agents, canary swap, rollback.

Implements the LSME §22 test table: static+unit+gates+shadow, canary routes
5%, promotion after the window, automatic rollback on regression, agents do
not share globals, the router never returns zero routes.
"""
from __future__ import annotations

import textwrap
import time
from pathlib import Path

import pytest

from nlcl.language_path.core.ir import SystemState
from nlcl.live.environment import LiveEnvironment
from nlcl.live.loader import ModuleLoader
from nlcl.live.router import CanaryRouter
from nlcl.live.runtime import LiveAgentRuntime
from nlcl.live.supervisor import AgentSupervisor
from nlcl.live.swap import SwapManager
from nlcl.live.vault import CodeVault

GOOD_MODULE = '''
def selftest():
    return "ok"

def add(a, b):
    return a + b

def run(state):
    return {"touched": True}
'''

GOOD_TESTS = '''
def test_add():
    from {import_name} import add
    assert add(2, 3) == 5
'''


def _vault(tmp_path, allow=True):
    return CodeVault(tmp_path / "evolved",
                     capability_checker=lambda *a: allow)


def _loader(tmp_path, checker_allow=True):
    v = _vault(tmp_path, checker_allow)
    st = SystemState("test")
    return v, ModuleLoader(v, st, tmp_path)


def _write_good(v: CodeVault, name="tools/calc.py"):
    v.write_file(name, GOOD_MODULE, "evolution/developer", "fast math")
    test_name = f"test_{Path(name).stem}.py"
    target = v.path_of(name).with_name(test_name)
    target.write_text(GOOD_TESTS.format(
        import_name=Path(name).stem), encoding="utf-8")
    return name


# ------------------------------------------------------------------ loader
def test_loader_static_check_catches_forbidden(tmp_path):
    v, loader = _loader(tmp_path)
    bad = "import subprocess\nsubprocess.run(['ls'])\n"
    v.write_file("tools/evil.py", bad, "dev", "evil")
    res = loader.validate("tools/evil.py")
    assert not res.passed
    assert any("static" in c.name and not c.passed for c in res.checks)


def test_loader_requires_shipped_tests(tmp_path):
    v, loader = _loader(tmp_path)
    v.write_file("tools/notested.py", GOOD_MODULE, "dev", "no tests")
    res = loader.validate("tools/notested.py")
    assert not res.passed
    assert any(c.name == "unit.tests" and not c.passed for c in res.checks)


def test_loader_full_pipeline_pass(tmp_path):
    v, loader = _loader(tmp_path)
    name = _write_good(v)
    res = loader.validate(name)
    assert res.passed, res.lines()
    names = {c.name for c in res.checks}
    assert {"static", "unit.tests", "G1.anchor_replay", "G2.manifest_integrity",
            "G3.locked_rules", "G4.utility", "LG1.silent_error",
            "LG2.selftest_present", "LG3.determinism", "shadow.exec"} <= names
    assert v.list()[0]["status"] == "passed"


def test_loader_shadow_exec_runs_on_clone(tmp_path):
    v, loader = _loader(tmp_path)
    name = _write_good(v, "tools/clone_me.py")
    res = loader.validate(name)
    shadow = [c for c in res.checks if c.name == "shadow.exec"][0]
    assert shadow.passed and "touched" in shadow.detail


# ------------------------------------------------------------------ runtime
def _agent_module(tmp_path, body="GLOBAL = []\n") -> Path:
    p = tmp_path / "agents" / f"agent_{time.time_ns()}.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{body}\n\ndef selftest():\n    return 'ok'\n",
                 encoding="utf-8")
    return p


def test_agent_runtime_isolated_processes(tmp_path):
    """Agents don't share globals: each is its own interpreter process."""
    code = _agent_module(
        tmp_path,
        body="GLOBAL = []\n\ndef push(x):\n    GLOBAL.append(x)\n"
             "    return len(GLOBAL)\n")
    a = LiveAgentRuntime("a1", code, 1, "alpha")
    b = LiveAgentRuntime("b2", code, 1, "beta")
    try:
        assert a.status == "running" and b.status == "running"
        assert a.call("push", "one") == 1
        assert a.call("push", "two") == 2
        # agent b has its OWN globals: b never saw a's pushes
        assert b.call("push", "one") == 1
    finally:
        a.destroy(); b.destroy()
    assert a.status == "destroyed"


def test_agent_fatal_import_detected(tmp_path):
    bad = tmp_path / "agents" / "broken.py"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("import does_not_exist_anywhere\n", encoding="utf-8")
    rt = LiveAgentRuntime("x", bad, 1, "broken")
    assert rt.status == "destroyed"
    assert rt.fatal
    assert not rt.selftest()[0]


# ------------------------------------------------------------------ router
def test_canary_router_5_percent(tmp_path):
    r = CanaryRouter(seed=7)
    r.register("parser", 1)
    r.set_canary("parser", 1, 2, 0.05)
    hits = sum(1 for _ in range(4000) if r.route("parser") == 2)
    assert 120 <= hits <= 280            # ~5% +- slack: deterministic seed


def test_router_promote_and_never_empty(tmp_path):
    r = CanaryRouter()
    r.register("parser", 1)
    r.set_canary("parser", 1, 2, 0.05)
    r.promote("parser", 2)
    assert all(r.route("parser") == 2 for _ in range(50))
    r.rollback("parser", 1)
    assert all(r.route("parser") == 1 for _ in range(50))


# ------------------------------------------------------------------ swap
def _env_with_agent(tmp_path, window=0.3):
    v = _vault(tmp_path)
    sup = AgentSupervisor()
    router = CanaryRouter()
    swap = SwapManager(sup, router, v)
    st = SystemState("test")
    code = tmp_path / "agents" / "parser.py"
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_text(GOOD_MODULE, encoding="utf-8")
    sup.spawn("parser", code)
    router.register("parser", sup.current("parser").version)
    return v, sup, router, swap, st


def test_swap_canary_then_promote(tmp_path):
    v, sup, router, swap, st = _env_with_agent(tmp_path)
    name = _write_good(v, "parsers/parser_v2.py")
    p = swap.propose_swap(name, agent_name="parser",
                          monitoring_window_s=0.2)
    assert p is not None
    assert router.route("parser") in (1, 2)
    assert p.proposal_id in swap.pending
    # fast-forward past the monitoring window
    deadline = time.time() + 5
    while p.proposal_id in swap.pending and time.time() < deadline:
        swap.tick()
        time.sleep(0.05)
    assert p.status == "promoted"
    assert router.route("parser") == 2
    assert sup.current("parser").version == 2
    sup.shutdown()


def test_swap_selftest_failure_never_canaries(tmp_path):
    v, sup, router, swap, st = _env_with_agent(tmp_path)
    bad = tmp_path / "agents" / "broken_v2.py"
    bad.write_text("raise RuntimeError('i am broken at import')\n",
                   encoding="utf-8")
    v.write_file("parsers/bad_v2.py", bad.read_text(encoding="utf-8"),
                 "dev", "will fail")
    # bypass the loader: direct propose to test the swap manager's own guard
    p = swap.propose_swap("parsers/bad_v2.py", agent_name="parser",
                          monitoring_window_s=0.2)
    assert p is None                       # self-test refused it
    assert swap.pending == {}
    sup.shutdown()


def test_swap_automatic_rollback_on_regression(tmp_path):
    v, sup, router, swap, st = _env_with_agent(tmp_path)
    name = _write_good(v, "parsers/regressing.py")
    swap.metrics = lambda agent, f, t: {"regressed": True, "why": "p95 +40%"}
    p = swap.propose_swap(name, agent_name="parser",
                          monitoring_window_s=5.0)
    assert p is not None
    events = swap.tick()
    assert any("rolled back" in e for e in events)
    assert p.status == "rolled_back"
    assert router.route("parser") == 1          # old version serves 100%
    assert sup.current("parser").version == 1
    sup.shutdown()


# ------------------------------------------------------- whole environment
def test_live_environment_end_to_end(tmp_path):
    """vault write -> gates -> canary -> window -> promoted, all witnessed."""
    env = LiveEnvironment(tmp_path / "home", SystemState("test"),
                          capability_checker=lambda *a: True,
                          monitoring_window_s=0.2, watch=False)
    try:
        rec, res = env.evolve_write(
            "tools/greeter.py", GOOD_MODULE, "evolution/developer",
            "say hi faster")
        # module without shipped tests cannot pass the gates
        if not res.passed:
            target = env.vault.path_of(rec.path).with_name(
                f"test_{Path(rec.path).stem}.py")
            target.write_text(GOOD_TESTS.format(
                import_name=Path(rec.path).stem), encoding="utf-8")
            rec, res = env.evolve_write(rec.path, GOOD_MODULE,
                                        "evolution/developer", "retry")
        assert res.passed
        assert env.swap.pending or env.swap.history
        for _ in range(40):
            env.tick()
            if not env.swap.pending:
                break
            time.sleep(0.05)
        assert env.swap.history.get("tool")
        st = env.status()
        assert st["vault"] and st["agents"]
    finally:
        env.shutdown()
