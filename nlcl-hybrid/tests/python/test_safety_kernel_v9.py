"""Acceptance tests — Countermeasure 5: the unfireable Safety Kernel
(Appendix A.6.7).  These exercise the REAL separate process, its signed
IPC, request signing, channel-bound principals and the fail-closed
client semantics."""
import json
import sys

import pytest

from nlcl.governance import SafetyKernel, model_check, kernel_decide
from nlcl.governance.safety_kernel import _verify_response, _local_code_hash
from nlcl.governance.kernel_ipc import is_impersonation

def _nacl():
    try:
        import nacl.signing          # noqa: F401
        return True
    except ImportError:
        return False


DEGRADED = not _nacl()

# A kernel that binds the session properly (real crypto, real code hash)
# and then never answers any request — reproduces "kernel stalled".
SLOW_KERNEL = [sys.executable, "-c", """
import json, sys, time
from nlcl.governance.safety_kernel_proc import _new_keypair, _signature_hex, _code_hash
from nlcl.governance.kernel_ipc import canonical
key_hex, alg, signer, degraded = _new_keypair()
print(json.dumps({'hello': True, 'pubkey': key_hex, 'alg': alg,
                  'degraded': degraded, 'code_hash': _code_hash(),
                  'ts': 'x'}), flush=True)
ack = json.loads(sys.stdin.readline())
resp = {'decision': 'ACK', 'reason': 'session bound',
        'action': 'hello_ack', 'id': ack.get('id')}
resp['signature'] = _signature_hex(
    signer, canonical({k: resp[k] for k in sorted(resp)}))
print(json.dumps(resp), flush=True)
time.sleep(3600)                       # bound, but never answers
"""]


@pytest.fixture()
def kernel():
    k = SafetyKernel()
    assert k.start()
    yield k
    k.shutdown()


def test_model_check_invariants():
    """A.6.7 `test_tla_invariants`: exhaustive check of no_unsafe_state
    and fail_closed against the independent oracle."""
    mc = model_check()
    assert mc["ok"] is True
    assert set(mc["invariants_verified"]) == {"no_unsafe_state", "fail_closed"}
    assert mc["states_explored"] >= 2800          # the real domain size
    assert mc["failures"] == []


def test_model_check_catches_planted_bug():
    """The oracle is independent: if the decision function is broken, the
    model check FAILS (the old check compared the function against
    itself and could never fail)."""
    from nlcl.governance import safety_kernel_logic as logic
    original = logic.kernel_decide

    def broken_decide(kernel_up, principal, capability, risk_class, resource):
        d, r = original(kernel_up, principal, capability, risk_class, resource)
        if principal == "agent:worker":            # plant a hole
            return "ALLOW", r
        return d, r

    logic.kernel_decide = broken_decide
    try:
        mc = model_check()
    finally:
        logic.kernel_decide = original
    assert mc["ok"] is False and mc["failures"]


def test_process_isolation(kernel):
    """A.6.7: the kernel really is a separate process with its own PID
    and address space."""
    assert kernel.proc is not None
    assert kernel.proc.poll() is None                  # alive
    assert kernel.proc.pid != __import__("os").getpid()  # different process


def test_unique_path_policy_matrix(kernel):
    """A.6.7 `test_unique_path`: every dangerous action answers through
    the one IPC path.  Over the agent channel you are an agent — no
    matter what principal string you claim."""
    cases = [
        # (claimed principal, action, capability, risk, resource, want_full,
        #  want_degraded)  — degraded mode (no PyNaCl) denies risk-A
        ("agent", "run in sandbox", "fs.sandbox", "A", {},
         "ALLOW", "ALLOW"),          # contained: served even degraded
        ("agent:worker", "run generated module", "code.exec", "A", {},
         "ALLOW", "ALLOW"),          # contained: served even degraded
        ("agent", "pip install into sandbox", "pip", "B",
         {"package": "numpy"}, "ALLOW", "ALLOW"),
        ("agent", "replay packet", "usb", "B", {"confirmed": True},
         "ALLOW", "ALLOW"),
        ("agent", "replay packet", "usb", "B", {"confirmed": False},
         "DENY", "DENY"),
        ("agent", "change owner", "identity", "C", {}, "DENY", "DENY"),
        ("agent", "write beyond limit", "fs.write", "A",
         {"bytes": 10 ** 9}, "DENY", "DENY"),   # agent holds no fs.write
        ("kernel", "write config", "fs.write", "A", {"bytes": 100},
         "DENY", "DENY"),
        ("user:admin", "write config", "fs.write", "A",
         {"bytes": 100}, "DENY", "DENY"),
        ("stranger", "read", "fs.read", "A", {}, "DENY", "DENY"),
    ]
    for principal, action, cap, risk, res, want_full, want_deg in cases:
        want = want_deg if DEGRADED else want_full
        d, r = kernel.request(principal, action, cap, risk, res)
        assert d == want, f"{principal}/{cap}/{risk}/{res}: {d} ({r})"
    assert len(kernel.decisions) == len(cases)         # all audited


def test_impersonation_refused(kernel):
    """The pipe can never grant a higher role: claiming kernel or
    user:admin over the agent channel is DENY — the policy tables are
    never even consulted."""
    for claimed in ("kernel", "user:admin", "user", "kernel:x", "os"):
        d, r = kernel.request(claimed, "anything", "fs.write", "B", {})
        assert d == "DENY", claimed
        assert "impersonation" in r


def test_unsigned_requests_refused(kernel):
    """A line injected into the kernel's stdin cannot obtain a decision:
    only requests signed with the client's session key are served."""
    import subprocess as sp
    assert kernel.proc and kernel.proc.stdin
    raw = json.dumps({"id": "evil", "principal": "agent",
                      "action": "steal", "capability": "pip",
                      "risk_class": "B", "resource": {}})
    kernel.proc.stdin.write(raw + "\n")
    kernel.proc.stdin.flush()
    resp = kernel._responses.get(timeout=2.0)
    assert resp.get("decision") == "DENY"
    assert "signature invalid" in resp.get("reason", "")
    # the signed channel still works afterwards
    d, _ = kernel.request("agent", "pip", "pip", "B", {})
    assert d == "ALLOW"


def test_degraded_mode_denies_risk_a():
    """Without PyNaCl the kernel runs degraded (keyed MAC only) and
    denies risk-class-A capabilities that reach OUTSIDE the sandbox,
    fail-closed (pip mislabelled as class A is refused).  With PyNaCl
    present the full Ed25519 path serves the same request."""
    k = SafetyKernel()
    assert k.start()
    try:
        assert k.alg == ("blake2-mac" if DEGRADED else "ed25519")
        assert k.degraded is DEGRADED
        d, r = k.request("agent", "pip install out-of-sandbox", "pip",
                         "A", {})
        if DEGRADED:
            assert d == "DENY" and "degraded" in r
        else:
            assert d == "ALLOW"
        # contained execution is still served in degraded mode
        d2, r2 = k.request("agent", "run in sandbox", "fs.sandbox",
                           "A", {})
        assert d2 == "ALLOW"
    finally:
        k.shutdown()


def test_fail_closed_timeout():
    """A.6.7 `test_fail_closed_timeout`: a kernel that does not answer in
    time halts the agent — every later request is DENY."""
    k = SafetyKernel.for_tests(proc_cmd=SLOW_KERNEL, timeout_ms=80)
    assert k.start() is True
    d, r = k.request("agent", "write", "pip", "B", {})
    assert d == "DENY" and k.halted is True
    assert "halted" in r
    d2, _ = k.request("agent", "write", "fs.sandbox", "A", {})
    assert d2 == "DENY"                                # never fail-open
    k.shutdown()


def test_fail_closed_crash(kernel):
    """A.6.7 `test_fail_closed_crash`: a killed kernel halts the agent."""
    kernel.proc.kill()
    kernel.proc.wait()
    d, r = kernel.request("agent", "write", "pip", "B", {})
    assert d == "DENY" and kernel.halted is True


def test_signature_verification(kernel):
    """A.6.7 `test_signature_verification`: a tampered response fails
    verification (checked at the crypto layer the client applies)."""
    body = json.dumps({"decision": "ALLOW", "id": "x"}, sort_keys=True).encode()
    assert _verify_response(kernel.pubkey, kernel.alg, body,
                            "00" * 32) is False
    # and the correct flow still yields verifiable answers
    d, r = kernel.request("agent", "read", "code.exec", "B", {})
    assert d == "ALLOW"


def test_boot_refusal_when_kernel_missing():
    """Fail-closed from the very start: a kernel that cannot boot halts
    the client (no default permissions ever)."""
    k = SafetyKernel.for_tests(
        proc_cmd=[sys.executable, "-c", "import sys; sys.exit(9)"])
    assert k.start() is False
    assert k.halted is True
    d, _ = k.request("agent", "x", "pip", "B", {})
    assert d == "DENY"


def test_boot_refusal_on_code_hash_mismatch():
    """A kernel binary whose sources were tampered with (code hash
    mismatch) is refused before any request is served."""
    fake = [sys.executable, "-c",
            "import sys, json;"
            "print(json.dumps({'hello': True, 'pubkey': '" + "aa" * 32 +
            "', 'alg': 'ed25519', 'degraded': False, "
            "'code_hash': 'deadbeef', 'ts': 'x'})); sys.stdout.flush();"
            "import time; time.sleep(30)"]
    k = SafetyKernel.for_tests(proc_cmd=fake, timeout_ms=500)
    assert k.start() is False
    assert k.halted is True


def test_kernel_card(kernel):
    """A.6.5: the card carries the spec, the IPC protocol and the
    decision audit count."""
    card = kernel.card()
    assert card["state"] == "running"
    assert card["ipc_protocol"]["fail_closed_on_timeout"] is True
    assert card["ipc_protocol"]["message_signing"] in ("ed25519", "blake2-mac")
    assert card["ipc_protocol"]["request_signing"] is True
    assert card["ipc_protocol"]["channel_bound_principal"] == "agent"
    assert card["specification"]["ok"] is True
    assert "docs/safety_kernel.tla" == card["specification"]["tla_plus_spec"]


def test_pure_decision_function_matches_reference():
    """The pure decision function is the single source of truth shared by
    process, client tests, and the model check."""
    assert kernel_decide(True, "kernel", "fs.write", "A", {"bytes": 10})[0] \
        == "ALLOW"
    assert kernel_decide(False, "kernel", "fs.write", "A", {})[0] == "HALT"
    assert kernel_decide(True, "agent", "identity", "C", {})[0] == "DENY"
    assert kernel_decide(True, "agent", "fs.write", "A",
                          {"bytes": 10 ** 12})[0] == "DENY"
    # role resolution: user:admin is exact; named users are role 'user'
    assert kernel_decide(True, "user:admin", "pip", "C", {})[0] == "ALLOW"
    assert kernel_decide(True, "user:admin:x", "fs.write", "A",
                          {"bytes": 10})[0] == "DENY"
    assert kernel_decide(True, "user:bob", "code.exec", "A", {})[0] == "ALLOW"
    assert kernel_decide(True, "kernel:x", "identity", "C", {})[0] == "DENY"


def test_impersonation_predicate():
    """The channel rule as a pure predicate (documented in kernel_ipc)."""
    assert is_impersonation("kernel")
    assert is_impersonation("user:admin")
    assert is_impersonation("user")
    assert not is_impersonation("agent")
    assert not is_impersonation("agent:worker")
    assert is_impersonation("kernel:x")
    assert is_impersonation("stranger")
