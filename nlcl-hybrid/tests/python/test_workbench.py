"""test_workbench — the Face: login, command dispatch, SSE trace order."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from nlcl.hardware import HardwareProfile
from nlcl.kernel.tools import build_tool_plane
from nlcl.language_path import SentencePipeline
from nlcl.live.environment import LiveEnvironment
from nlcl.live.trace import TraceHub
from nlcl.live.workbench.server import WorkbenchState, serve
from nlcl.security.accounts import UserStore
from nlcl.security.session import SessionManager


@pytest.fixture()
def server(tmp_path):
    users = UserStore(tmp_path)
    users.create_user("mahdi", "correct-horse-battery", role="admin")
    users.create_user("eve", "eve-password-123", role="user")
    sessions = SessionManager()
    hub = TraceHub()
    pipeline = SentencePipeline(tmp_path / "nlcl", tier="mid")
    hw = HardwareProfile(cpu_cores=4, ram_total_mb=4096, os_name="test",
                         toolchains={"python": True, "cargo": False,
                                     "node": False, "git": False})
    plane = build_tool_plane(hardware_profile=hw,
                             modules=pipeline.modules, state=pipeline.state,
                             home=tmp_path / "nlcl", username="mahdi",
                             audit_sink=lambda e: hub.emit(
                                 "tools", e.get("type", "event"), e),
                             trace_sink=hub.sink("tools"),
                             principal="kernel")
    pipeline.attach_tools(plane, hub)
    live = LiveEnvironment(tmp_path / "nlcl", pipeline.state,
                           capability_checker=plane["capabilities"].vault_checker(),
                           audit_sink=lambda e: hub.emit(
                               "vault", e.get("type", "event"), e),
                           hub=hub, watch=False)
    state = WorkbenchState(pipeline, live, plane, hub, users, sessions, hw,
                           "mid", "mahdi")
    srv = serve(state, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{port}", state
    srv.shutdown()
    srv.server_close()
    live.shutdown()


def _post(base, path, payload):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def test_login_required_for_commands(server):
    base, _ = server
    code, j = _post(base, "/api/command", {"text": "show the state"})
    assert code == 403                     # no token: the gate holds


def test_login_and_command_roundtrip(server):
    base, _ = server
    code, j = _post(base, "/api/login", {"username": "mahdi",
                                         "password": "correct-horse-battery"})
    assert code == 200 and j["token"]
    token = j["token"]
    code, j = _post(base, "/api/command",
                   {"token": token, "text": "create a knight hero"})
    assert code == 200
    assert any("created" in ln for ln in j["lines"])
    code, j = _post(base, "/api/command",
                   {"token": token, "text": "show the state"})
    assert any("hero" in ln for ln in j["lines"])


def test_wrong_password_refused(server):
    base, _ = server
    code, j = _post(base, "/api/login", {"username": "mahdi",
                                         "password": "wrong"})
    assert code == 403


def test_hw_and_state_endpoints(server):
    base, _ = server
    code, j = _get(base, "/api/hw")
    assert j["hardware"]["cpu_cores"] == 4
    assert "fs.write" in [t["name"] for t in j["tools"]]
    code, j = _get(base, "/api/state")
    assert "entities" in j
    code, j = _get(base, "/api/vault")
    assert "agents" in j and "vault" in j


def test_trace_stream_ordered(server):
    """SSE events arrive in seq order; the replay buffer serves late joiners."""
    base, state = server
    q = state.hub.subscribe(replay=10)
    state.hub.emit("test", "one", {"n": 1})
    state.hub.emit("test", "two", {"n": 2})
    state.hub.emit("test", "three", {"n": 3})
    seqs = [q.get(timeout=2).seq for _ in range(13)]      # 10 replay + 3 live
    assert seqs == sorted(seqs)
    snap = state.hub.snapshot(3)
    assert [e["kind"] for e in snap[-3:]] == ["one", "two", "three"]


# ------------------------------------------------------------- forge on the web
def test_forge_requires_login(server):
    base, _ = server
    code, j = _post(base, "/api/forge",
                    {"sentence": "build a tool that counts words in a text"})
    assert code == 403                     # the same gate as every mutation
    code, j = _post(base, "/api/forge/call", {"tool": "word_counter"})
    assert code == 403


def test_forge_sentence_to_tool_over_http(server):
    """The flagship, over HTTP: login -> blueprint hints -> forge -> 8 gates
    -> canary -> promotion -> the logged-in owner calls the tool."""
    base, st = server
    code, j = _post(base, "/api/login", {"username": "mahdi",
                                         "password": "correct-horse-battery"})
    assert code == 200
    token = j["token"]

    code, j = _get(base, "/api/forge/blueprints")
    assert code == 200
    assert any(bp["kind"] == "word_count" for bp in j["blueprints"])
    assert j["built"] == {}

    code, j = _post(base, "/api/forge", {
        "token": token,
        "sentence": "build a tool that counts words in a text",
        "now": True})
    assert code == 200
    assert j["outcome"] == "promoted", j.get("lines")
    gates = [g for g in j["gates"]
             if g.startswith(("G1.", "G2.", "G3.", "G4.",
                              "LG1.", "LG2.", "LG3.", "LG4."))]
    assert len(gates) == 8 and all("PASS" in g for g in gates), j["lines"]
    assert j["governance"].get("admitted") is True
    assert j["registered"] is True
    assert j["user"] == "user:mahdi"

    # the logged-in owner (not user:admin) may call what they built
    code, j = _post(base, "/api/forge/call",
                    {"token": token, "tool": "word_counter",
                     "text": "one two three"})
    assert code == 200 and j["ok"]
    assert j["result"] == {"tool": "word_counter", "output": "3"}

    # a non-admin user is refused: grants went to the admins only
    code, j = _post(base, "/api/login", {"username": "eve",
                                         "password": "eve-password-123"})
    assert code == 200
    code, j = _post(base, "/api/forge/call",
                    {"token": j["token"], "tool": "word_counter",
                     "text": "x"})
    assert code == 403 and j["ok"] is False

    # back as the owner for the remaining checks
    code, j = _post(base, "/api/login", {"username": "mahdi",
                                         "password": "correct-horse-battery"})
    token = j["token"]

    # unknown tools are refused with a clean message, not a crash
    code, j = _post(base, "/api/forge/call",
                    {"token": token, "tool": "no_such_tool", "text": "x"})
    assert code == 200 and j["ok"] is False

    # the blueprints endpoint now lists the built tool
    code, j = _get(base, "/api/forge/blueprints")
    assert "word_counter" in j["built"]

    # the vault shows the truth too
    code, j = _get(base, "/api/vault")
    paths = [f["path"] for f in j["vault"]]
    assert any("word_counter" in p for p in paths)


# -------------------------------------------------- the Blueprint Agent (v2.4)
def test_agent_endpoints_require_login(server):
    base, _ = server
    code, j = _post(base, "/api/agent/run", {})
    assert code == 403                        # the same gate as every mutation
    code, j = _post(base, "/api/agent/approve", {"verdict": "like"})
    assert code == 403


def test_agent_works_and_the_human_decides_over_http(server):
    """The v2.4 flagship over HTTP: the agent picks its own goal, builds
    through the SAME 8 gates + canary, shows the report, and the human
    likes / dislikes; dislike really rolls the work back."""
    base, st = server
    code, j = _post(base, "/api/login", {"username": "mahdi",
                                         "password": "correct-horse-battery"})
    assert code == 200
    token = j["token"]

    code, j = _get(base, "/api/agent/status")
    assert code == 200 and j["verdicts"] == 0
    assert j["candidates"] and j["candidates"][0]["why"]

    code, j = _post(base, "/api/agent/run", {"token": token, "now": True})
    assert code == 200
    assert j["state"] == "awaiting_approval", j["lines"]
    assert j["user"] == "user:mahdi"
    first_kind = j["goal"]["kind"]
    name = j["goal"]["name"]
    forge_steps = [s for s in j["steps"] if s["action"] == "forge"]
    assert forge_steps[0]["outcome"] == "promoted"
    gates = [g for g in forge_steps[0]["gates"]
             if g.split(".")[0] in ("G1", "G2", "G3", "G4",
                                    "LG1", "LG2", "LG3", "LG4")]
    assert len(gates) == 8 and all("PASS" in g for g in gates), j["lines"]
    assert j["plan"]["digest"]
    verify = [s for s in j["steps"] if s["action"] == "verify"]
    assert verify and verify[0]["outcome"] == "ok"
    agent_name = forge_steps[0]["agent"]

    # the human dislikes it: the work is rolled back, honestly
    code, j = _post(base, "/api/agent/approve",
                    {"token": token, "verdict": "dislike",
                     "feedback": "not what I wanted"})
    assert code == 200 and j["ok"]
    assert j["state"] == "disliked_rolled_back"
    assert agent_name in j["rolled_back"]
    code, j = _post(base, "/api/forge/call",
                    {"token": token, "tool": name, "text": "x"})
    assert code == 200 and j["ok"] is False        # really gone
    code, j = _get(base, "/api/agent/status")
    assert j["verdicts"] == 1

    # a second run: the disliked family is stepped away from
    code, j = _post(base, "/api/agent/run", {"token": token, "now": True})
    assert code == 200 and j["state"] == "awaiting_approval", j["lines"]
    assert j["goal"]["kind"] != first_kind

    # the human likes it: the family is reinforced and remembered
    code, j = _post(base, "/api/agent/approve",
                    {"token": token, "verdict": "like", "feedback": "nice"})
    assert code == 200 and j["state"] == "liked"
    code, j = _get(base, "/api/agent/status")
    assert j["verdicts"] == 2
    assert j["families"] and j["current"]["state"] == "liked"
