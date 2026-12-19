"""test_evolution — goals, swarm, sandbox, benchmark, distillation, domain refresh."""
from __future__ import annotations

import json

import pytest

from nlcl.evolution import (
    GoalFormulator, GeneratorBrain, SpecialistSwarm, SandboxExecutor,
    SkillBank, SelfTrainer, DomainRefresh, Metacognition,
    silent_error_benchmark as bench,
)
from nlcl.language_path import SentencePipeline


def test_benchmark_zero_silent_errors():
    p = SentencePipeline(None)
    rep = bench.run(p)
    assert rep.silent == 0, [c.sentence for c in rep.cases if c.verdict == "silent"]
    assert rep.total >= 20


def test_goal_formulator_from_ledger(pipeline):
    pipeline.process("teleport hero to mars instantly")
    gf = GoalFormulator(pipeline, pipeline.ledger)
    goal = gf.identify_weakness()
    assert goal is not None and goal.kind == "failure_ledger"


def test_generator_brain_offline_fallback():
    gb = GeneratorBrain()
    g = gb.generate("propose something", {"kind": "coverage_gap", "word": "lidar"})
    assert g.backend == "offline" and g.text


def test_swarm_review_converges():
    swarm = SpecialistSwarm()
    cand = {"candidate_id": "c1", "kind": "distillation", "digest": "x",
            "payload": {"word": "originate", "token": "create"}, "evidence": {"src": "test"}}
    findings = swarm.review(cand)
    assert len(findings) == 6
    assert all(f.verdict in ("approve", "concerns", "reject") for f in findings)


def test_swarm_rejects_destructive_mapping():
    swarm = SpecialistSwarm()
    cand = {"candidate_id": "c2", "kind": "distillation", "digest": "y",
            "payload": {"word": "nuke", "to": ["delete"]}}
    findings = {f.role: f.verdict for f in swarm.review(cand)}
    assert findings["security"] == "reject"


def test_sandbox_never_touches_live_state(pipeline):
    pipeline.process("create a game knight called knight with health 10")
    sb = SandboxExecutor(pipeline)
    from nlcl.language_path.core.ir import Op
    res = sb.run({"candidate_id": "x", "evidence": {"ops": [Op("SET", target="knight",
                                                             props={"health": 1})]}})
    assert res.ran
    ent = next(e for e in pipeline.state.entities.values() if e.name == "knight")
    assert ent.props["health"] == 10, "the sandbox must not mutate the live state"


def test_skill_bank_roundtrip(tmp_home):
    sb = SkillBank(tmp_home)
    sb.add({"kind": "distillation", "word": "originate", "token": "create"})
    assert sb.has("originate")
    assert sb.stats()["total"] == 1


def test_self_trainer_reports_regressions(pipeline):
    pipeline.process("create a game knight called knight with health 10")
    pipeline.process("never delete the knight")
    st = SelfTrainer(pipeline, pipeline.ledger)
    rep = st.train()
    assert rep.ok


def test_domain_refresh_admits_unknown_verb(pipeline):
    pipeline.process("create a game knight called knight with health 10")
    dr = DomainRefresh(pipeline)
    prop = dr.propose("originate")
    assert prop is not None and prop.token == "create"
    ok, msg = dr.admit(prop)
    assert ok, msg
    # the taught word now parses: "originate a ghost" creates
    lines = pipeline.process("originate a ghost")
    assert any("created" in str(ln) for ln in lines)


def test_domain_refresh_g2_collision(pipeline):
    dr = DomainRefresh(pipeline)
    prop = dr.propose("create")            # already an atomic word
    assert prop is None or not dr.g2_collision(prop)


def test_metacognition_memory():
    m = Metacognition()
    m.learn_from_rejection("D2 collision")
    assert m.seen_rejection("D2 collision: something")
    assert not m.seen_rejection("other")


def test_distillation_admission_full_loop(tmp_home):
    p = SentencePipeline(tmp_home)
    p.attach_backend("mock", responses={
        "search the random image": json.dumps({"ops": [{"action": "SHOW", "text": "random image"}]})})
    p.process("create a game knight called knight with health 10")
    p.process("search the random image")
    assert p.distiller.proposals
    prop = p.distiller.proposals[0]
    ok, msg = p.distiller.admit(prop, p)
    assert ok, msg
    assert p.distiller.proposals[0]["status"] == "admitted"
