"""test_tools — the Body: env-aware registry, capability gate, sandbox, dispatch."""
from __future__ import annotations

from pathlib import Path

import pytest

from nlcl.hardware import HardwareProfile
from nlcl.kernel.tools import (build_tool_plane, CapabilityTable, Dispatcher,
                               Sandbox, Tool, ToolRegistry)
from nlcl.kernel.tools.manifest import FS, NET, PROC, PURE, sign_manifest, verify_manifest


def _hw(**kw):
    base = dict(cpu_cores=8, ram_total_mb=8192, os_name="test",
                toolchains={"python": True, "cargo": True, "node": True,
                            "git": True, "docker": False})
    base.update(kw)
    return HardwareProfile(**base)


def test_manifest_signature_roundtrip():
    t = Tool(name="x.y", capability="x.y", side_effects=[PURE])
    t.sign("42" * 32)
    assert verify_manifest(t.manifest(), t.signature, "42" * 32)
    assert not verify_manifest(t.manifest(), t.signature, "24" * 32)


def test_registry_refuses_undeclared_and_unsafe():
    reg = ToolRegistry("42" * 32)
    reg.probe_environment(_hw())
    reg.register(Tool(name="ok.tool", capability="c", side_effects=[PURE]))
    with pytest.raises(Exception):
        reg.register(Tool(name="bad.side", capability="c",
                          side_effects=["Telepathy"]))
    with pytest.raises(Exception):
        reg.register(Tool(name="no.cap", side_effects=[PURE]))


def test_registry_is_environment_aware():
    reg = ToolRegistry("42" * 32)
    reg.probe_environment(_hw(toolchains={"python": True, "cargo": False,
                                          "node": False, "git": False}))
    t = Tool(name="cargo.build", capability="build.cargo",
             side_effects=[FS, PROC],
             available=lambda env: env.get("toolchains", {}).get("cargo"))
    reg.register_builtins([t])
    assert reg.get("cargo.build") is None      # cannot run -> not registered


def test_capability_table_grant_deny(tmp_path):
    caps = CapabilityTable.with_defaults("mahdi")
    assert caps.has("kernel", "fs.read")
    assert caps.has("user:mahdi", "shell.exec")
    assert not caps.has("user:mahdi", "govern")
    caps.revoke("user:mahdi", "shell.exec")
    assert not caps.has("user:mahdi", "shell.exec")
    req = caps.request_grant("debug", "fs.write", "need write for log")
    assert req.status == "pending"
    caps.decide(req, True, "user:mahdi", ttl_seconds=0.01)
    import time
    time.sleep(0.02)
    assert not caps.has("debug", "fs.write")   # grant expired


def test_fs_tools_scoped_to_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("NLCL_HOME", str(tmp_path))
    plane = build_tool_plane(hardware_profile=_hw(), principal="kernel")
    disp = plane["dispatcher"]
    lines = disp.dispatch_op("SHELL", "test",
                             args={}, state=None)
    # write INSIDE the workspace is fine
    res = disp.sandbox.execute(plane["registry"].get("fs.write"), "kernel",
                               {"path": "notes/x.txt", "content": "hi"})
    assert res.ok
    assert (tmp_path / "workspace" / "notes" / "x.txt").read_text() == "hi"
    res = disp.sandbox.execute(plane["registry"].get("fs.read"), "kernel",
                               {"path": "notes/x.txt"})
    assert res.ok and "hi" in res.output
    res = disp.sandbox.execute(plane["registry"].get("fs.list"), "kernel",
                               {"path": ""})
    assert res.ok and "notes" in res.output


def test_fs_write_escape_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("NLCL_HOME", str(tmp_path))
    plane = build_tool_plane(hardware_profile=_hw(), principal="kernel")
    victim = tmp_path / "outside.txt"
    res = plane["sandbox"].execute(plane["registry"].get("fs.write"),
                                   "kernel",
                                   {"path": str(victim), "content": "boom"})
    assert not res.ok and "escapes" in res.error


def test_net_fetch_allowlist():
    plane = build_tool_plane(hardware_profile=_hw(), principal="kernel")
    fetch = plane["registry"].get("net.fetch")
    res = plane["sandbox"].execute(fetch, "kernel",
                                   {"url": "ftp://example.com/x"})
    assert not res.ok and "allowlist" in res.error


def test_dispatcher_unresolved_is_structured():
    reg = ToolRegistry("42" * 32)
    reg.probe_environment(_hw(toolchains={}))
    caps = CapabilityTable()
    caps.grant("kernel", "env.read")
    d = Dispatcher(reg, caps, Sandbox(), principal="kernel")
    lines = d.dispatch_op("BUILD", "project")
    joined = "\n".join(lines)
    assert "no_tool_for_environment" in joined
    assert "suggestion" in joined          # the user is told what to do


def test_dispatcher_run_tests_resolves_pytest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    plane = build_tool_plane(hardware_profile=_hw(), principal="kernel")
    disp = plane["dispatcher"]
    lines = disp.dispatch_op("RUN", "tests", args={"path": "test_sample.py"})
    joined = "\n".join(lines)
    assert "pytest.run" in joined
    assert "✓" in joined or "failed" in joined  # really ran, verdict shown


def test_capability_denied_blocks_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("NLCL_HOME", str(tmp_path))
    reg = ToolRegistry("42" * 32)
    reg.probe_environment(_hw())
    from nlcl.kernel.tools.builtin import builtin_tools
    for t in builtin_tools():
        reg.register(t)
    caps = CapabilityTable()          # EMPTY: nobody may shell out
    disp = Dispatcher(reg, caps, Sandbox(), principal="kernel")
    lines = disp.dispatch_op("SHELL", "", args={"cmd": "echo hi"})
    assert any("not granted" in ln or "capability" in ln for ln in lines)


def test_tool_plane_registers_only_runnable():
    plane = build_tool_plane(hardware_profile=_hw(
        toolchains={"python": True, "cargo": True, "node": False,
                    "git": True, "docker": False}))
    names = set(plane["registry"].tools)
    assert "cargo.build" in names
    assert "npm.build" not in names          # no node -> not registered
    assert "fs.write" in names and "env.read" in names
    assert len(plane["outcome"]["registered"]) == len(names)
