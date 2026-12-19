"""test_agent — the Blueprint Agent (v2.4): creative autonomy with zero
bypass power, transparent blueprints, and the human as the ninth gate.

Everything here runs the REAL planes: the forge writes through the
capability-gated vault, the loader runs the eight gates, the swap manager
runs the canary, and dislike rolls the work back through the rollback
controller.  The agent is never mocked — only its world (state/history)
is seeded, exactly like the workbench seeds it.
"""
from __future__ import annotations

import json

import pytest

from nlcl.governance import GovernanceService
from nlcl.language_path.core.ir import SystemState
from nlcl.live.agent import (CONFIDENCE_FLOOR, ApprovalLedger,
                             BlueprintAgent)
from nlcl.live.environment import LiveEnvironment
from nlcl.live.forge import BLUEPRINTS, ToolForge


@pytest.fixture()
def stack(tmp_path):
    """env + forge + agent, wired exactly like the workbench builds them."""
    env = LiveEnvironment(tmp_path / "home", SystemState("test"),
                          capability_checker=lambda *a: True,
                          monitoring_window_s=0.2, watch=False)
    forge = ToolForge.from_environment(env, governance=GovernanceService())
    agent = BlueprintAgent(forge, state=env.state, live=env,
                           home=tmp_path / "home")
    yield env, forge, agent, tmp_path
    env.shutdown()


class _Thing:
    """A minimal entity the agent's world-reader understands (kind + name)."""

    def __init__(self, kind, name):
        self.kind, self.name = kind, name


class _World:
    """A minimal stand-in for SystemState: what the agent is allowed to see."""

    def __init__(self, entities=(), history=()):
        self.entities = {f"e{i}": _Thing("robot", n)
                         for i, n in enumerate(entities)}
        self.links: dict = {}
        self.history = list(history)


# ------------------------------------------------------------- formulation
def test_goals_are_deterministic_with_written_reasons(stack):
    _, _, agent, _ = stack
    g1 = agent.formulate_goals()
    g2 = agent.formulate_goals()
    assert g1, "a fresh system must offer candidates"
    assert [g.sentence for g in g1] == [g.sentence for g in g2]   # no dice
    assert len({g.kind for g in g1}) == len(g1)                    # no dup families
    top = g1[0]
    assert top.confidence >= CONFIDENCE_FLOOR
    assert top.why, "every goal must carry its reason in writing"
    assert all(g.confidence <= 0.95 for g in g1)     # never overconfident


def test_the_world_and_history_shape_the_goals(stack):
    _, _, agent, _ = stack
    agent.state = _World(entities=["hero", "coin", "boss"],
                         history=["create a hero",
                                  "please help me with my password"])
    goals = agent.formulate_goals()
    assert goals[0].kind == "password_strength"   # the human talked about it
    assert "password" in goals[0].why
    texty = {g.kind for g in goals if "entit" in g.why}
    assert texty <= {"word_count", "char_count", "line_count",
                     "word_frequency", "title_case", "slugify",
                     "strip_spaces", "extract_numbers"}


# ------------------------------------------------------------- the run loop
def test_autonomous_run_reports_and_awaits_the_ninth_gate(stack):
    """Flagship: the agent decides alone, builds through the real gates,
    verifies live, and ends awaiting the human's like/dislike."""
    env, forge, agent, _ = stack
    rep = agent.run()                                  # no goal: it decides
    assert rep.state == "awaiting_approval", rep.lines
    assert rep.goal["kind"] and rep.goal["sentence"]
    assert rep.plan["steps"] and rep.plan["digest"]    # the blueprint was written
    assert rep.plan["verification"].startswith("static")
    steps = [s for s in rep.steps if s["action"] == "forge"]
    assert steps and steps[0]["outcome"] == "promoted"
    gate_lines = [g for g in steps[0]["gates"]
                  if g.split(":")[0].split(".")[0] in
                  ("G1", "G2", "G3", "G4", "LG1", "LG2", "LG3", "LG4")]
    assert len(gate_lines) == 8 and all("PASS" in g for g in gate_lines)
    verify = [s for s in rep.steps if s["action"] == "verify"]
    assert verify and verify[0]["outcome"] == "ok", rep.lines   # real evidence
    assert any("AWAITING" in ln for ln in rep.lines)
    assert rep.totals["promoted"] == 1
    # the tool really exists and answers its own shipped sample
    from nlcl.live.forge import parse_intent
    intent = parse_intent(rep.goal["sentence"])
    s_in, s_want = intent.blueprint.cases[0]
    out = forge.call_tool(rep.goal["name"], s_in)
    assert out.get("output") == s_want


def test_pinned_goal_and_nonsense_refusal(stack):
    _, _, agent, _ = stack
    rep = agent.run("build a tool called echo1 that reverses text")
    assert rep.state == "awaiting_approval"
    assert rep.goal["name"] == "echo1"                 # the pin is respected
    rep2 = agent.run("download the whole internet")
    assert rep2.state == "refused" and not rep2.steps  # no execution of text
    assert any("blueprint" in ln for ln in rep2.lines)


def test_budget_is_bounded_and_accounted(stack):
    _, _, agent, _ = stack
    rep = agent.run()
    assert rep.totals["budget"] == 3
    assert rep.totals["steps"] >= 1
    assert rep.totals["seconds"] >= 0


# ------------------------------------------------------------- the 9th gate
def test_like_is_learned_and_persists_across_agents(stack):
    env, forge, agent, tmp = stack
    rep = agent.run()
    kind = rep.goal["kind"]
    out = agent.approve("like", "good job")
    assert out["ok"] and out["state"] == "liked"
    assert agent.current.verdict == "like"
    # the memory is on disk, not in RAM — a restart keeps what you taught
    ledger_file = tmp / "home" / "agent" / "approvals.json"
    assert ledger_file.is_file()
    entries = json.loads(ledger_file.read_text("utf-8"))
    assert entries[-1]["kind"] == kind and entries[-1]["verdict"] == "like"
    reborn = BlueprintAgent(forge, state=env.state, live=env,
                            home=tmp / "home")
    assert reborn.ledger.family_stats(kind) == (1, 0)
    assert kind not in {g.kind for g in reborn.formulate_goals()} \
        or any("you liked" in g.why for g in reborn.formulate_goals()
               if g.kind == kind)


def test_dislike_rolls_the_work_back(stack):
    env, forge, agent, tmp = stack
    rep = agent.run()
    kind, name = rep.goal["kind"], rep.goal["name"]
    agent_name = [s for s in rep.steps
                  if s["action"] == "forge"][0]["agent"]
    out = agent.approve("dislike", "not useful to me")
    assert out["ok"] and out["state"] == "disliked_rolled_back"
    assert agent_name in out["rolled_back"]
    # the tool is really gone: no process, no callable
    with pytest.raises(RuntimeError):
        forge.call_tool(name, "x")
    # evidence is kept, never deleted: the vault file is archived
    archived = list(env.vault.archive_dir.glob("*.py")) \
        if env.vault.archive_dir.is_dir() else []
    assert any(name in p.name for p in archived)
    # the dislike is learned: the family is stepped away from
    assert agent.ledger.family_stats(kind) == (0, 1)
    assert kind not in {g.kind for g in agent.formulate_goals()}


def test_double_verdict_is_refused(stack):
    _, _, agent, _ = stack
    agent.run()
    assert agent.approve("like").get("ok") is True
    again = agent.approve("like")
    assert again["ok"] is False and "already" in again["error"]
    bogus = agent.approve("meh")
    assert bogus["ok"] is False


# ------------------------------------------------------- knowing when not to
def test_confidence_floor_asks_instead_of_acts(stack):
    """Fragilization: when nothing scores, the agent shows its candidates
    and asks — it does not guess.  A pinned goal still works: the human
    stays the authority."""
    _, forge, agent, _ = stack
    for bp in BLUEPRINTS:                    # the human disliked everything
        agent.ledger.record(bp.kind, "dislike", "not now")
    rep = agent.run()
    assert rep.state == "asked_user"
    assert not rep.steps
    assert rep.goal.get("memory") == agent.ledger.summary()
    assert any("floor" in ln or "filter" in ln or "verdict" in ln.lower()
               for ln in rep.lines)
    pinned = agent.run("build a tool that counts words in a text")
    assert pinned.state == "awaiting_approval"      # pinning overrides doubt
    assert agent.approve("like")["ok"] is True


def test_status_shows_memory_and_candidates(stack):
    _, _, agent, _ = stack
    st = agent.status()
    assert st["verdicts"] == 0 and st["candidates"]
    agent.run()
    st = agent.status()
    assert st["current"]["state"] == "awaiting_approval"
    assert st["built"]


def test_approval_ledger_survives_corruption(tmp_path):
    bad = tmp_path / "agent" / "approvals.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json", "utf-8")
    led = ApprovalLedger(tmp_path)
    assert led.entries == []          # corrupted memory: start honest, not blind
    led.record("word_count", "like")
    assert ApprovalLedger(tmp_path).family_stats("word_count") == (1, 0)
