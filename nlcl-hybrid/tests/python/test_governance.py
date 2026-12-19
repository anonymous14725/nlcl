"""test_governance — risk classes, gates wiring, quorum, audit, BRB, proofs."""
from __future__ import annotations

import secrets
import uuid

import pytest

from nlcl.governance import GovernanceService, RiskClassifier, BigRedButton
from nlcl.governance.meta_testing import (
    gate_tables, one_reject_rejects_all,
    byzantine_quorum_test, honest_quorum_test,
)
from nlcl.governance.risk_classifier import DESTRUCTIVE_TOKENS


def _key() -> str:
    """A fresh, per-test signing key (never the shipped demo constant)."""
    return secrets.token_bytes(32).hex()


# measured admission inputs: neutral-but-MEASURED dimensions (identical
# before/after), which the gates accept as honest no-ops
NEUTRAL = dict(utility_before=0.5, utility_after=0.6,
               silent_before=0.1, silent_after=0.1,
               model_drift={"cosine_delta": 0.0, "mse_delta": 0.0},
               nonsense_refusal={"before": 1.0, "after": 1.0},
               determinism={"seeds_checked": 5, "identical": True})


def test_risk_classifier_abc():
    rc = RiskClassifier()
    assert rc.classify({"kind": "distillation", "payload": {"word": "x", "token": "create"}}) == "C"
    assert rc.classify({"kind": "gate_tuning", "payload": {}}) == "B"
    assert rc.classify({"payload": {"to": ["delete"]}}) == "A"


def test_gates_exhaustive_tables():
    t = gate_tables()
    assert t["ok"], t["failures"]


def test_one_reject_rejects_candidate():
    assert one_reject_rejects_all()


def test_byzantine_vote_blocked():
    assert byzantine_quorum_test()["ok"]


def test_honest_quorum_admits_two_of_three():
    assert honest_quorum_test()["ok"]


def test_governance_admits_clean_candidate(rust, tmp_path):
    audit = rust.PyAuditChain.open(str(tmp_path / "a.jsonl"), _key())
    gs = GovernanceService(audit_chain=audit)
    d = gs.request_admission({"candidate_id": "c1", "kind": "distillation",
                              "digest": "d-1", "payload": {"word": "originate", "token": "create"}},
                             **NEUTRAL)
    assert d.passed, d.diagnosis
    assert len(d.gate_verdicts) == 8
    assert all(v["code"] == "pass" for v in d.gate_verdicts)
    assert audit.has_admission("d-1")


def test_governance_refuses_unmeasured_candidate(rust):
    """Fail-closed honesty (external review #5): a caller that measures
    NOTHING used to sail through on theater defaults; now it is rejected
    with a diagnosis that names the unmeasured dimensions."""
    gs = GovernanceService()
    d = gs.request_admission({"candidate_id": "c0", "kind": "distillation",
                              "digest": "d-0"})
    assert not d.passed
    assert "unmeasured" in d.diagnosis
    assert "utility" in d.diagnosis


def test_governance_rejects_utility_regression(rust):
    gs = GovernanceService()
    d = gs.request_admission({"candidate_id": "c2", "kind": "gate_tuning", "digest": "d-2"},
                              utility_before=0.90, utility_after=0.10,
                              silent_before=0.10, silent_after=0.10)
    assert not d.passed
    assert any("G4" in v["gate"] for v in d.gate_verdicts if v["code"] != "pass")


def test_governance_rejects_unmeasured_model_drift(rust):
    """G2 used to be hardwired to 0.0-delta passes; an unmeasured model
    now rejects (fail-closed), and a measured regression rejects too."""
    gs = GovernanceService()
    base = dict(utility_before=0.5, utility_after=0.6,
                silent_before=0.1, silent_after=0.1)
    d1 = gs.request_admission({"candidate_id": "g2a", "kind": "gate_tuning",
                               "digest": "d-g2a"}, **base)   # no model_drift
    assert not d1.passed
    assert any(v["gate"] == "G2" and v["code"] != "pass"
               for v in d1.gate_verdicts)
    d2 = gs.request_admission({"candidate_id": "g2b", "kind": "gate_tuning",
                                "digest": "d-g2b"},
                               model_drift={"cosine_delta": 0.5,
                                            "mse_delta": 0.3}, **base)
    assert not d2.passed
    assert any(v["gate"] == "G2" and v["code"] != "pass"
               for v in d2.gate_verdicts)
    d3 = gs.request_admission({"candidate_id": "g2c", "kind": "gate_tuning",
                                "digest": "d-g2c"},
                               utility_before=0.5, utility_after=0.6,
                               silent_before=0.1, silent_after=0.1,
                               model_drift={"cosine_delta": 0.0,
                                            "mse_delta": 0.0},
                               nonsense_refusal={"before": 1.0, "after": 1.0},
                               determinism={"seeds_checked": 5, "identical": True})
    assert d3.passed, d3.diagnosis


def test_governance_rejects_silent_error_regression(rust):
    gs = GovernanceService()
    d = gs.request_admission({"candidate_id": "c3", "kind": "gate_tuning", "digest": "d-3"},
                              utility_before=0.5, utility_after=0.6,
                              silent_before=0.10, silent_after=0.25)
    assert not d.passed


def test_quorum_fail_closed_without_transport(rust):
    """A multi-node quorum with no peer transport admits NOTHING — the
    old code cast the same node's vote twice and called it a quorum."""
    quorum = rust.PyQuorum("nlcl-node-1", ["nlcl-node-2", "nlcl-node-3"],
                           2, _key())
    gs = GovernanceService(quorum=quorum)
    d = gs.request_admission({"candidate_id": "q1", "kind": "gate_tuning",
                              "digest": "d-q1"}, **NEUTRAL)
    assert not d.passed
    assert "fail-closed" in d.diagnosis


def test_quorum_single_node_admits_once(rust):
    quorum = rust.PyQuorum("nlcl-node-1", [], 1, _key())
    gs = GovernanceService(quorum=quorum)
    d = gs.request_admission({"candidate_id": "q2", "kind": "gate_tuning",
                              "digest": "d-q2"}, **NEUTRAL)
    assert d.passed, d.diagnosis
    assert "quorum 1/1" in gs.admissions[-1]["why"]


def test_big_red_button_blocks_admission(rust):
    gs = GovernanceService()
    gs.brb.press("test emergency")
    d = gs.request_admission({"candidate_id": "c4", "kind": "distillation", "digest": "d-4"},
                              **NEUTRAL)
    assert not d.passed and "big red button" in d.diagnosis
    gs.brb.release()
    d2 = gs.request_admission({"candidate_id": "c5", "kind": "distillation", "digest": "d-5"},
                              **NEUTRAL)
    assert d2.passed


def test_big_red_button_quarantines_agents(rust, tmp_path):
    from nlcl.kernel.lifecycle_manager import LifecycleManager
    from nlcl.kernel.lifecycle_manager import AgentManifest, AgentState
    audit = rust.PyAuditChain.open(str(tmp_path / "a.jsonl"), _key())
    audit.append({"candidate_digest": "d-1", "verdict": "admitted"})
    lm = LifecycleManager(audit_chain=audit, state_dir=str(tmp_path / "st"))
    m = AgentManifest(agent_id=uuid.uuid4(), role="w", code_digest="d-1",
                      admission_token="", capabilities_required=[], quotas={},
                      priority="n", tenant_id="t", state_stream_uri="s", program_stream_uri="p")
    lm.spawn(m)
    brb = BigRedButton()
    state = brb.press("down", lifecycle=lm)
    assert state.quarantined == 1
    assert lm.agents[m.agent_id].state == AgentState.QUARANTINED


def test_audit_chain_roundtrip_and_proofs(rust, tmp_path):
    path = str(tmp_path / "audit.jsonl")
    key = _key()
    ch = rust.PyAuditChain.open(path, key)
    leaf = ch.append({"candidate_digest": "d-1", "verdict": "admitted"})
    ch.append({"candidate_digest": "d-2", "verdict": "admitted"})
    assert ch.replay()
    proof = ch.prove(leaf["leaf_hash"])
    assert ch.verify_proof(leaf["leaf_hash"], proof)
    assert ch.merkle_root() != "00" * 32
    # reopen re-verifies signatures
    ch2 = rust.PyAuditChain.open(path, key)
    assert ch2.len() == 2 and ch2.replay()


def test_formal_verifier_invariants():
    from nlcl.governance.formal_verifier import FormalVerifier
    fv = FormalVerifier()
    r = fv.verify({"evidence": {"ops": []}})
    assert r.ok
    r2 = fv.model_check_invariants(lambda name: True)
    assert r2.ok


def test_destructive_tokens_defined():
    assert "delete" in DESTRUCTIVE_TOKENS
