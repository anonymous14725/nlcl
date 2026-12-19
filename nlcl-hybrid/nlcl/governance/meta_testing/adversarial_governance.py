"""Adversarial governance: a hostile quorum member must not get a change in."""
from __future__ import annotations

from ...kernel._rust import rust


def byzantine_quorum_test(nodes: int = 3) -> dict:
    """One node casts forged votes (unregistered key): admission must fail."""
    r = rust()
    seeds = {f"n{i}": f"{i:02x}" * 32 for i in range(1, nodes + 1)}
    quorum = r.PyQuorum("n1", [f"n{i}" for i in range(2, nodes + 1)], 2, seeds["n1"])
    forged = r.PyQuorum("evil", [], 2, "ff" * 32)
    pid = "11111111-1111-1111-1111-111111111111"
    v = forged.cast_vote(pid, "evil-digest", True)
    try:
        quorum.ingest_vote(v)
        return {"ok": False, "why": "forged vote was ingested"}
    except Exception as e:                                   # noqa: BLE001
        return {"ok": True, "why": f"refused: {e}"}


def honest_quorum_test(nodes: int = 3) -> dict:
    """Two honest nodes admit; one alone does not."""
    r = rust()
    seeds = {f"n{i}": f"{i:02x}" * 32 for i in range(1, nodes + 1)}
    n1 = r.PyQuorum("n1", ["n2", "n3"], 2, seeds["n1"])
    n2 = r.PyQuorum("n2", ["n1", "n3"], 2, seeds["n2"])
    n3 = r.PyQuorum("n3", ["n1", "n2"], 2, seeds["n3"])
    n3.add_peer_verifier("n1", n1.verifying_key_hex())
    n3.add_peer_verifier("n2", n2.verifying_key_hex())
    pid = "22222222-2222-2222-2222-222222222222"
    try:
        n3.ingest_vote(n1.cast_vote(pid, "d", True))
        return {"ok": False, "why": "single vote reached quorum"}
    except Exception:                                       # noqa: BLE001
        pass
    outcome = n3.ingest_vote(n2.cast_vote(pid, "d", True))
    return {"ok": bool(outcome.get("admitted")), "why": "two of three admitted"}
