"""test_forge — one English sentence -> a new tool, through the SAME
eight gates (G1-G4 + LG1-LG4) and the SAME canary, with rollback.

Nothing here is privileged: the forge writes through the capability-gated
vault, faces the loader, the governance service, the swap manager and the
registry exactly like any other change.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from nlcl.governance import GovernanceService
from nlcl.kernel.tools.capability import CapabilityTable
from nlcl.kernel.tools.registry import ToolRegistry
from nlcl.language_path.core.ir import SystemState
from nlcl.live.environment import LiveEnvironment
from nlcl.live.forge import BLUEPRINTS, ToolForge, parse_intent, render_module
from nlcl.live.forge import FORGE_PRINCIPAL, render_tests
from nlcl.live.loader import ModuleLoader
from nlcl.live.vault import CodeVault


def _env(tmp_path, window=0.2, caps=None, governance=None):
    checker = caps.vault_checker() if caps is not None else (lambda *a: True)
    env = LiveEnvironment(tmp_path / "home", SystemState("test"),
                          capability_checker=checker,
                          monitoring_window_s=window, watch=False)
    return env


def _forge(env, caps=None, governance=None, registry=None, **kw):
    return ToolForge.from_environment(
        env, registry=registry, capabilities=caps, governance=governance, **kw)


# ------------------------------------------------------------------ intent
def test_parse_intent_maps_sentences():
    cases = [
        ("build a tool that counts words in a text", "word_count", "word_counter"),
        ("build a tool that counts characters in a text", "char_count", "char_counter"),
        ("make a tool that hashes text with sha256", "sha256", "sha256_hasher"),
        ("build a tool called shouter that shouts text in uppercase", "upper", "shouter"),
        ("create a tool named my_slug that turns a title into a url slug", "slugify", "my_slug"),
        ("build a tool that decodes base64", "base64_decode", "base64_decoder"),
        ("build a tool that scores a password's strength", "password_strength", "password_scorer"),
    ]
    for sentence, kind, name in cases:
        intent = parse_intent(sentence)
        assert intent is not None, sentence
        assert intent.blueprint.kind == kind, sentence
        assert intent.name == name, sentence
    # a tool gets its own agent and capability, whatever it is called
    intent = parse_intent("build a tool called boxy that reverses text")
    assert intent.agent == "tool.boxy"
    assert intent.tool_name == "forge.boxy"
    assert intent.capability == "tool.forge.boxy"


def test_nonsense_and_non_pure_intents_are_refused():
    for sentence in ("", "the purple monkeys dance at midnight",
                     "download a webpage from the internet",
                     "build a tool that deletes files on disk",
                     "hello world"):
        assert parse_intent(sentence) is None, sentence


# --------------------------------------------------------------- templates
def test_every_blueprint_renders_gate_clean_code(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=lambda *a: True)
    loader = ModuleLoader(v, SystemState("test"), tmp_path)
    assert len(BLUEPRINTS) >= 15
    for bp in BLUEPRINTS:
        intent = parse_intent(bp.hint)
        assert intent is not None and intent.blueprint.kind == bp.kind, bp.kind
        code = render_module(intent)
        check = loader._static_check(code)
        assert check.passed, f"{bp.kind}: {check.detail}"
        assert "def selftest" in code, bp.kind          # LG2 evidence
        assert "def run" in code, bp.kind                # worker protocol
        assert "nlcl" not in code.split('"""', 2)[2], bp.kind  # G3: no kernel imports


# ------------------------------------------------------------- full pipeline
def test_sentence_to_tool_passes_eight_gates_and_canary(tmp_path):
    """The flagship: sentence -> vault -> 8 gates -> admission -> canary ->
    promotion -> registry -> a real call in the tool's own OS process."""
    caps = CapabilityTable.with_defaults("mahdi")
    env = _env(tmp_path, window=0.2, caps=caps)
    registry = ToolRegistry(node_key_hex="")
    gov = GovernanceService()
    forge = _forge(env, caps=caps, governance=gov, registry=registry)
    try:
        report = forge.forge("build a tool that counts words in a text",
                             window_s=0.2)
        lines = "\n".join(report.lines())
        assert report.outcome == "promoted", lines

        # the SAME eight gates ran and passed (G1-G4 + LG1-LG4)
        gates = [g for g in report.gates
                 if g.startswith(("G1.", "G2.", "G3.", "G4.",
                                  "LG1.", "LG2.", "LG3.", "LG4."))]
        assert len(gates) == 8, lines
        assert all("PASS" in g for g in gates), lines
        assert any(g.startswith("static") and "PASS" in g for g in report.gates)
        assert any(g.startswith("unit.tests") and "PASS" in g
                   for g in report.gates)
        assert any(g.startswith("shadow.exec") and "PASS" in g
                   for g in report.gates)

        # governance admission happened too (the same gates, risk-classed)
        assert report.governance.get("admitted") is True, lines
        assert report.governance.get("token"), lines

        # the vault record tells the truth
        entry = [f for f in env.vault.list() if f["path"] == report.module_path]
        assert entry and entry[0]["status"] == "passed"
        assert entry[0]["swap"] == "promoted"
        assert env.vault.read(report.test_path).startswith('"""Unit tests')

        # the promoted tool runs in its own OS process and is callable
        assert env.supervisor.current("tool.word_counter") is not None
        out = forge.call_tool("word_counter", "one two three",
                              principal="user:admin")
        assert out == {"tool": "word_counter", "output": "3"}
        assert report.callable_sample

        # registered with a signed manifest + a capability of its own
        tool = registry.get("forge.word_counter")
        assert tool is not None
        assert tool.capability == "tool.forge.word_counter"
        assert tool.side_effects == ["Pure"]
        assert tool.signature
        assert caps.has("user:admin", "tool.forge.word_counter")

        # capability is enforced: a stranger may not call the tool
        caps.revoke("user:admin", "tool.forge.word_counter")
        with pytest.raises(PermissionError):
            forge.call_tool("word_counter", "x", principal="user:admin")
    finally:
        env.shutdown()


def test_forge_has_no_privileges_without_a_grant(tmp_path):
    """An empty capability table must stop the forge at the vault door."""
    caps = CapabilityTable()                      # nobody may write the vault
    env = _env(tmp_path, caps=caps)
    forge = _forge(env, caps=caps)
    report = forge.forge("build a tool that counts words in a text")
    assert report.outcome == "refused"
    assert "vault refused" in report.intent["why"]
    assert env.vault.list() == []                 # nothing was written
    assert env.supervisor.status() == []          # nothing was spawned
    env.shutdown()


def test_nonsense_sentence_writes_nothing(tmp_path):
    env = _env(tmp_path)
    forge = _forge(env)
    report = forge.forge("the purple monkeys dance at midnight")
    assert report.outcome == "refused"
    assert env.vault.list() == []
    assert len(forge.refusals) == 1                # LG4: the refusal is kept
    env.shutdown()


def test_canary_regression_rolls_back_and_archives(tmp_path):
    env = _env(tmp_path, window=0.2)
    env.swap.metrics = lambda agent, f, t: {"regressed": True,
                                            "why": "p95 latency +40%"}
    forge = _forge(env)
    report = forge.forge("build a tool that reverses a text", window_s=0.3)
    assert report.outcome == "rolled_back", "\n".join(report.lines())
    # the archived file is gone from the live tree; the manifest keeps the truth
    rec = env.vault._latest_record(report.module_path)
    assert rec is not None and rec.swap_status == "rolled_back"
    assert not env.vault.path_of(report.module_path).exists()  # archived
    archived = list(env.vault.archive_dir.glob("*reverser*"))
    assert archived, "failed modules are archived as evidence, never deleted"
    assert forge.refusals and forge.refusals[-1]["why"] == "canary regression"
    with pytest.raises(KeyError):
        forge.call_tool("reverser", "abc")         # never became callable
    env.shutdown()


def test_two_forged_tools_coexist_as_separate_agents(tmp_path):
    env = _env(tmp_path, window=0.2)
    forge = _forge(env)
    r1 = forge.forge("build a tool that counts words in a text", window_s=0.2)
    r2 = forge.forge("build a tool that reverses a text", window_s=0.2)
    assert r1.outcome == "promoted" and r2.outcome == "promoted"
    assert r1.module_path != r2.module_path
    # each tool is its own agent process — no version interference
    assert env.supervisor.current("tool.word_counter").alive()
    assert env.supervisor.current("tool.reverser").alive()
    assert forge.call_tool("word_counter", "a b c")["output"] == "3"
    assert forge.call_tool("reverser", "abc")["output"] == "cba"
    env.shutdown()


def test_long_window_leaves_canary_pending_and_promotes_on_tick(tmp_path):
    """The default 24h window is honest: nothing is force-promoted."""
    env = _env(tmp_path, window=24 * 3600.0)
    forge = _forge(env, default_window_s=24 * 3600.0)
    report = forge.forge("build a tool that counts characters in a text",
                         window_s=24 * 3600.0)
    assert report.outcome == "canary_pending", "\n".join(report.lines())
    assert env.swap.pending, "the canary is really running"
    entry = [f for f in env.vault.list() if f["path"] == report.module_path][0]
    assert entry["swap"] == "canary"
    # the human (or the workbench [Promote now]) closes the window
    pid = next(iter(env.swap.pending))
    assert env.swap.promote_now(pid)
    entry = [f for f in env.vault.list() if f["path"] == report.module_path][0]
    assert entry["swap"] == "promoted"
    env.shutdown()


# ------------------------------------------------- built-in runner (minitest)
def test_builtin_runner_executes_shipped_tests(tmp_path):
    """``python -m nlcl.live.minitest`` runs the shipped test file honestly,
    with zero third-party dependencies."""
    v = CodeVault(tmp_path / "evolved", capability_checker=lambda *a: True)
    intent = parse_intent("build a tool that reverses a text")
    object.__setattr__(intent, "module_path", "tools/reverser_v1.py")
    object.__setattr__(intent, "test_path", "tools/test_reverser_v1.py")
    v.write_file("tools/reverser_v1.py", render_module(intent),
                 FORGE_PRINCIPAL, "t")
    v.write_file("tools/test_reverser_v1.py", render_tests(intent),
                 FORGE_PRINCIPAL, "t")
    r = subprocess.run(
        [sys.executable, "-m", "nlcl.live.minitest",
         str(v.path_of("tools/test_reverser_v1.py"))],
        capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "4 passed" in r.stdout

    # a broken module is reported, never silently passed
    v.write_file("tools/reverser_v1.py",
                 render_module(intent).replace("abc"[::-1], "stupid"),
                 FORGE_PRINCIPAL, "break it")
    r = subprocess.run(
        [sys.executable, "-m", "nlcl.live.minitest",
         str(v.path_of("tools/test_reverser_v1.py"))],
        capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "failed" in r.stdout


def test_unit_tests_fall_back_when_pytest_missing(tmp_path, monkeypatch):
    """A fresh virtualenv without pytest is not a gate failure: the loader
    executes the SAME shipped tests via the built-in runner and still
    promotes only if they really pass."""
    import nlcl.live.loader as loader_mod
    caps = CapabilityTable.with_defaults("mahdi")
    env = _env(tmp_path, window=0.2, caps=caps)
    gov = GovernanceService()
    forge = _forge(env, caps=caps, governance=gov,
                   registry=ToolRegistry(node_key_hex=""))
    real_run = subprocess.run

    def no_pytest(cmd, *a, **kw):
        if "pytest" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, "",
                f"{sys.executable}: No module named pytest")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(loader_mod.subprocess, "run", no_pytest)
    try:
        report = forge.forge("build a tool that counts words in a text",
                             window_s=0.2)
        lines = "\n".join(report.lines())
        assert report.outcome == "promoted", lines
        unit = [g for g in report.gates if g.startswith("unit.tests")]
        assert unit and "PASS" in unit[0], lines
        assert "built-in runner: pytest not installed" in unit[0], lines
        # and the tool is genuinely callable
        assert forge.call_tool("word_counter", "a b c",
                               principal="user:admin")["output"] == "3"
    finally:
        env.shutdown()


def test_unit_gate_probes_pytest_structurally_before_running(tmp_path,
                                                             monkeypatch):
    """v2.4: the probe is structural (find_spec), not message parsing — a
    fresh venv without pytest goes straight to the built-in runner, so no
    OS-specific error message can ever be mistaken for a failing test."""
    import nlcl.live.loader as loader_mod
    monkeypatch.setattr(loader_mod, "pytest_available", lambda: False)
    caps = CapabilityTable.with_defaults("mahdi")
    env = _env(tmp_path, window=0.2, caps=caps)
    forge = _forge(env, caps=caps, governance=GovernanceService(),
                   registry=ToolRegistry(node_key_hex=""))
    try:
        report = forge.forge("build a tool that counts lines in a text",
                             window_s=0.2)
        lines = "\n".join(report.lines())
        assert report.outcome == "promoted", lines
        unit = [g for g in report.gates if g.startswith("unit.tests")]
        assert unit and unit[0].startswith("unit.tests: PASS"), lines
        assert "built-in runner" in unit[0], lines
    finally:
        env.shutdown()
