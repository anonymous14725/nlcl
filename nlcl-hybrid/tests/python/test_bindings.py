"""test_bindings — cross-language integration (§9.3): the Python side asserts
identical semantics to the Rust side's unit tests. Skipped automatically when
the compiled extension is not built (the fallback plane is covered by the same
suite through `rust()`)."""
from __future__ import annotations

import uuid

import pytest

from nlcl.kernel._rust import backend, rust

pytestmark = pytest.mark.skipif(
    backend() != "rust",
    reason="compiled nlcl_rust extension not built (fallback plane still tested elsewhere)")


def test_tensor_roundtrip_numpy():
    import numpy as np
    r = rust()
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    tb = r.PyTensorBuffer.from_numpy(arr)
    out = tb.to_numpy()
    assert (arr == out).all()


def test_dlpack_capsule_matches_rust_format():
    r = rust()
    tb = r.PyTensorBuffer(1, 2, 3)
    for i in range(6):
        tb.set(0, i // 3, i % 3, float(i))
    b = bytes(tb.to_dlpack_bytes())          # PyO3 returns Vec<u8> as a list
    assert b[:8] == b"NLCLDLPA" and len(b) == 24 + 6 * 4
    tb2 = r.PyTensorBuffer.from_dlpack_bytes(list(b))
    assert tb2.shape() == (1, 2, 3) and tb2.get(0, 1, 2) == 5.0
    assert tb2.dlpack_digest() == tb.dlpack_digest()


def test_contraction_projection_power_iteration():
    r = rust()
    t = r.PyBufferTransition.new(matrix=[3.0, 0.0, 0.0, 3.0])
    assert abs(t.sigma_max() - 3.0) < 1e-4
    p = t.project_contraction()
    assert p.sigma_max() <= 1.0 + 1e-3


def test_topo_sort_cycle_raises():
    r = rust()
    nodes = [{"node_id": "a", "agent_role": "x"}, {"node_id": "b", "agent_role": "y"}]
    with pytest.raises(ValueError):
        r.PySagaScheduler.topo_sort(nodes, [[0, 1], [1, 0]])


def test_registry_ring_and_health():
    r = rust()
    reg = r.PyServiceRegistry()
    aid = str(uuid.uuid4())
    reg.register({"agent_id": aid, "capability": "nlcl.parse", "tenant_id": "t",
                  "health": True, "load": 0.5, "signature": []})
    got = reg.lookup("nlcl.parse", "t")
    assert got["agent_id"] == aid
    reg.mark_unhealthy(aid)
    with pytest.raises(LookupError):
        reg.lookup("nlcl.parse", "t")
    hit = reg.lookup_ring("anything")
    assert hit is not None and hit["capability"] == "nlcl.parse"


def test_raser_checkpoints(tmp_path):
    r = rust()
    rt = r.PyRaserRuntime(str(tmp_path), 30)
    aid = str(uuid.uuid4())
    rt.save({"agent_id": aid, "seq": 1, "state_blob": [120, 120], "created_at": "t"})
    rt.save({"agent_id": aid, "seq": 2, "state_blob": [121, 121], "created_at": "t"})
    latest = rt.load_latest(aid)
    assert latest["seq"] == 2


def test_request_response_envelope():
    r = rust()
    bus = r.PyMessageBus()
    bus.start()

    def responder(method, args):
        return {"ok": True, "body": {"echo": args}}
    # note: real responders subscribe and answer; here we only assert the
    # request times out honestly when no responder exists
    with pytest.raises(RuntimeError):
        bus.request("svc", "ping", {}, timeout_ms=150)
    bus.shutdown()


def test_gates_accept_partial_context():
    r = rust()
    v = r.GateServiceG1G4.evaluate({"utility_metric_before": 0.1,
                                    "utility_metric_after": 0.2,
                                    "utility_metric_name": "u"}, lambda h: True)
    assert [x["code"] for x in v] == ["pass"] * 4
    v2 = r.GateServiceLG1LG4.evaluate({"silent_error_rate_before": 0.2,
                                       "silent_error_rate_after": 0.1})
    assert v2[0]["code"] == "pass"
    assert v2[2]["code"] == "reject"   # determinism fields defaulted to not-identical
