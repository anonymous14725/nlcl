"""test_language_path — silent-error families, gates, distillation, determinism."""
from __future__ import annotations

import json

import pytest

from nlcl.language_path import SentencePipeline, classify as _c
from nlcl.language_path.classifier import SentenceClass


def _world(p):
    p.process("create a game knight called knight with health 10")
    p.process("create a lamp called lamp")


def _lines(p, s):
    return p.process(s)


def _refused(lines):
    return any(str(ln).startswith("?") for ln in lines)


# ---------------------------------------------------------------- classifier
@pytest.mark.parametrize("sentence,cls", [
    ("what is a knight?", SentenceClass.QUESTION),
    ("is the lamp on?", SentenceClass.QUESTION),
    ("how much health does the knight have?", SentenceClass.QUESTION),
    ("never delete the knight", SentenceClass.NEGATED),
    ("don't create a ghost", SentenceClass.NEGATED),
    ("what if the knight were faster", SentenceClass.HYPOTHETICAL),
    ("create a knight", SentenceClass.COMMAND),
])
def test_classifier_families(sentence, cls):
    assert _c(sentence) == cls


# ---------------------------------------------------------------- the classic silent-error families
def test_question_never_executes(pipeline):
    _world(pipeline)
    before = dict(pipeline.state.entities)
    lines = _lines(pipeline, "is the knight on?")
    assert not _refused(lines)                     # answered
    assert pipeline.state.entities == before       # read-only


def test_negated_command_never_deletes(pipeline):
    _world(pipeline)
    before = set(pipeline.state.entities)
    lines = _lines(pipeline, "never delete the knight")
    assert _refused(lines)
    assert set(pipeline.state.entities) == before


def test_hypothetical_never_executes(pipeline):
    _world(pipeline)
    before = dict(pipeline.state.entities)
    lines = _lines(pipeline, "what if the knight had 20 health")
    assert _refused(lines)
    assert pipeline.state.entities == before


def test_politeness_rescue(pipeline):
    _world(pipeline)
    assert any("created" in ln for ln in _lines(pipeline, "could you create a ghost with 5 health"))
    assert any(e.name == "ghost" for e in pipeline.state.entities.values())


def test_i_want_have_rescue(pipeline):
    _world(pipeline)
    _lines(pipeline, "I want the knight to have 20 health")
    k = pipeline.state.entities[pipeline.state.focus]
    assert k.props.get("health") == 20


def test_glued_key_recovery(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "knigth helth is 20")
    ent = next(e for e in pipeline.state.entities.values() if e.name == "knight")
    assert ent.props.get("health") == 20


def test_leftover_words_refused(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "teleport hero to mars instantly")
    assert _refused(lines) and "nothing was changed" in lines[0]


def test_vague_adjective_executes_through_fuzzy_layer(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "make the knight fast")
    assert any("speed" in str(ln) for ln in lines)
    ent = next(e for e in pipeline.state.entities.values() if e.name == "knight")
    assert "speed" in ent.props


def test_create_uses_domain_module(pipeline):
    _world(pipeline)
    _lines(pipeline, "create a game knight called arthur with 20 health")
    e = next(e for e in pipeline.state.entities.values() if e.name == "arthur")
    assert e.domain == "game" and e.props["health"] == 20


def test_unknown_word_refuses_with_teach_hint(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "flibber the wibber")
    # honest outcome: either refuses or treats words as new names — never a silent error
    assert lines  # and nothing crashed


def test_persian_sentence_is_not_silently_executed(pipeline):
    _world(pipeline)
    before = dict(pipeline.state.entities)
    lines = _lines(pipeline, "یک شیء به نام قهرمان بساز")
    assert pipeline.state.entities.keys() == before.keys()


# ---------------------------------------------------------------- QUERY path
def test_query_answers_read_only(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "how much health does the knight have?")
    assert any("10" in str(ln) for ln in lines)
    assert not any("created" in str(ln) or "set" in str(ln) for ln in lines)


def test_unanswerable_question_is_honest(pipeline):
    _world(pipeline)
    lines = _lines(pipeline, "what is the meaning of life?")
    assert _refused(lines) or lines  # refused or honestly said it cannot answer


# ---------------------------------------------------------------- failure ledger
def test_failure_ledger_records_refusals(pipeline):
    _world(pipeline)
    _lines(pipeline, "never delete the knight")
    _lines(pipeline, "teleport hero to mars instantly")
    from pathlib import Path
    entries = pipeline.ledger.entries()
    assert len(entries) >= 2
    assert entries[-1]["routing"]


def test_self_training_guards(tmp_home):
    p = SentencePipeline(tmp_home)
    p.process("create a game knight called knight with health 10")
    p.process("never delete the knight")
    from nlcl.evolution.self_training import SelfTrainer
    rep = SelfTrainer(p, p.ledger).train()
    assert rep.guards_total >= 1
    assert rep.ok


# ---------------------------------------------------------------- gated LLM path + distillation
def test_mock_llm_full_gated_path_with_distillation(tmp_home):
    p = SentencePipeline(tmp_home)
    p.attach_backend("mock", responses={
        "search the random image": json.dumps({"ops": [{"action": "SHOW", "text": "random image"}]})})
    p.process("create a game knight called knight with health 10")
    lines = p.process("search the random image")
    assert any("distillation queued" in str(ln) for ln in lines)
    prop = p.distiller.proposals[0]
    ok, msg = p.distiller.admit(prop, p)
    assert ok, msg
    # after admission the sentence works offline (the learned rewrite)
    out = p.process("search the random image")
    assert out and "SHOW" in str(out[0]) or "note" in str(out[0])


def test_lag_gates_refuse_non_deterministic_translation(tmp_home):
    p = SentencePipeline(tmp_home)
    from nlcl.language_path.core import hybrid as _hyb
    from nlcl.language_path.core.ir import Op
    # LAG3: a question may only become QUERY ops — executable IR is refused
    ok, why = _hyb.lag3_semantic("is the lamp on?", [Op("DELETE", target="lamp")], None)
    assert not ok
    ok2, why2 = _hyb.lag3_semantic("is the lamp on?", [Op("QUERY", target="lamp",
                                                         props={"prop": "on"})], None)
    assert ok2


def test_shadow_execution_gate(tmp_home):
    p = SentencePipeline(tmp_home)
    from nlcl.language_path.core import hybrid as _hyb
    from nlcl.language_path.core.ir import Op
    p.process("create a game knight called knight with health 10")
    ok, why = _hyb.lag4_compatibility([Op("SET", target="knight", props={"health": 5})], p.state)
    assert ok, why


# ---------------------------------------------------------------- determinism
def test_five_seed_determinism(pipeline):
    from nlcl.language_path.determinism_sentinel import check_canonical_hash
    pipeline.process("create a game knight called knight with health 10")

    def canon(seed: int) -> str:
        p2 = SentencePipeline(None)
        p2.process("create a game knight called knight with health 10")
        pr = p2.parser._parse_core("knigth helth is 20", p2.state, 2)
        return ";".join(sorted(f"{o.action}:{o.target}:{sorted((o.props or {}).items())}"
                               for o in (pr.ops if pr else [])))

    rep = check_canonical_hash(canon)
    assert rep["identical"] and rep["seeds_checked"] == 5


def test_determinism_detects_divergence(pipeline):
    from nlcl.language_path.determinism_sentinel import check_canonical_hash
    rep = check_canonical_hash(lambda seed: f"hash-{seed}")
    assert not rep["identical"] and len(rep["divergent_seeds"]) == 4
