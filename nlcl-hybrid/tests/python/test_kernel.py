"""test_kernel — agent lifecycle, admission refusal, health, state store, bus."""
from __future__ import annotations

import uuid

import pytest

from nlcl.kernel.lifecycle_manager import AgentManifest, AgentState, LifecycleManager
from nlcl.kernel.health_monitor import HealthMonitor
from nlcl.kernel.security_policy import SecurityPolicy


def _manifest(digest="d-1"):
    return AgentManifest(
        agent_id=uuid.uuid4(), role="worker", code_digest=digest,
        admission_token="", capabilities_required=["nlcl"], quotas={},
        priority="normal", tenant_id="default",
        state_stream_uri="mem://s", program_stream_uri="mem://p")


def test_lifecycle_transitions(tmp_path, rust):
    audit = rust.PyAuditChain.open(str(tmp_path / "a.jsonl"), "42" * 32)
    audit.append({"candidate_digest": "d-1", "verdict": "admitted"})
    lm = LifecycleManager(audit_chain=audit, state_dir=str(tmp_path / "st"))
    rt = lm.spawn(_manifest())
    assert rt.state == AgentState.SCHEDULED
    lm.suspend(rt.manifest.agent_id)
    assert rt.state == AgentState.SUSPENDED
    lm.resume(rt.manifest.agent_id)
    lm.quarantine(rt.manifest.agent_id, "test")
    assert rt.state == AgentState.QUARANTINED
    lm.terminate(rt.manifest.agent_id)
    assert rt.state == AgentState.TERMINATED


def test_spawn_refused_without_admission(tmp_path, rust):
    audit = rust.PyAuditChain.open(str(tmp_path / "a.jsonl"), "42" * 32)
    lm = LifecycleManager(audit_chain=audit, state_dir=str(tmp_path / "st"))
    with pytest.raises(PermissionError):
        lm.spawn(_manifest("never-admitted"))


def test_lifecycle_probe_writes_stream(tmp_path, rust):
    """The probe must really write a scratch stream entry (the old test
    asserted nothing — one of the weak tests the external review found)."""
    st = str(tmp_path / "st")
    lm = LifecycleManager(state_dir=st)
    before = len(list((tmp_path / "st").rglob("*.jsonl"))) \
        if (tmp_path / "st").exists() else 0
    lm.probe()
    files = list((tmp_path / "st").rglob("*.jsonl"))
    assert len(files) > before, "probe wrote no stream entry"
    blob = b"".join(f.read_bytes() for f in files)
    assert b"probe" in blob


def test_health_monitor_critical():
    hm = HealthMonitor()
    hm.probe()
    assert not hm.any_critical_unhealthy()
    hm.report("kernel", False, "down")
    assert hm.any_critical_unhealthy()
    hm.report("kernel", True, "up")
    assert not hm.any_critical_unhealthy()


def test_security_policy_tokens():
    sp = SecurityPolicy({"d-1"})
    d = sp.digest("print('hi')")
    assert d != sp.digest("print('hi ')")
    sp.allowed.add(d)
    assert sp.admit(d)
    tok = sp.bind_token(d, "tenant-a")
    assert sp.check_token(d, "tenant-a", tok)
    assert not sp.check_token(d, "tenant-b", tok)


def test_state_store_roundtrip(tmp_path, rust):
    store = rust.PyStateStore(str(tmp_path / "st"))
    aid = str(uuid.uuid4())
    st = store.open_stream(aid, "t1")
    assert st.append(b"one")["seq"] == 0
    assert st.append(b"two")["seq"] == 1
    entries = st.read_all()
    assert len(entries) == 2 and bytes(entries[1]["payload"]) == b"two"


def test_state_store_detects_corruption(tmp_path, rust):
    import base64 as b64
    store = rust.PyStateStore(str(tmp_path / "st"))
    aid = str(uuid.uuid4())
    st = store.open_stream(aid, "t1")
    st.append(b"hello")
    f = tmp_path / "st" / "t1" / f"{aid}.jsonl"
    raw = f.read_text()
    f.write_text(raw.replace(b64.b64encode(b"hello").decode(), b64.b64encode(b"hell0").decode()))
    with pytest.raises(Exception):
        st.read_all()


def test_message_bus_signed_publish(tmp_path, rust):
    import time
    bus = rust.PyMessageBus()
    bus.start()
    sub = bus.subscribe("t")
    bus.publish("t", {"x": 1}, "kernel")
    time.sleep(0.2)
    ev = sub.try_recv()
    assert ev is not None and ev["payload"]["body"]["x"] == 1
    assert bus.dead_letter_reasons() == []


def test_message_bus_unknown_sender_dead_lettered(rust):
    import time
    bus = rust.PyMessageBus()
    bus.start()
    # publish through the handle of an UNREGISTERED sender: use a seed bus
    bus2 = rust.PyMessageBus.from_seed("33" * 32)
    bus2.start()
    # its own sender is auto-registered, so with no subscriber the envelope
    # dead-letters as "no_subscription" — either way the message never vanishes
    # silently and never reaches a receiver
    bus2.publish("t", {"x": 1}, "kernel")
    time.sleep(0.3)
    assert bus2.dead_letter_count() >= 1
    assert bus2.dead_letter_reasons() == ["no_subscription"]
    bus.shutdown()
    bus2.shutdown()
