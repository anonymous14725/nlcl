"""The Safety-Kernel PROCESS — Countermeasure 5 (Appendix A.6.3).

A separate address space the agent can neither reach nor modify:

    python -m nlcl.governance.safety_kernel_proc

It reads one JSON request per line on stdin and answers one SIGNED JSON
response per line on stdout (the structurally unique path of A.6.4).

Protocol (v3.1 — request signing + channel-bound principals):

  1. boot: the process generates its own keypair and announces HELLO:
     {"hello": true, "pubkey": vk_hex, "alg": "ed25519" | "blake2-mac",
      "degraded": bool, "code_hash": blake2b(kernel sources), "ts": ...}
     (trust-on-first-use through the parent's private pipe; the
     production trust chain anchors it to a hardware root, A.6.4).
  2. hello_ack: the client announces its OWN public key; every request
     from now on must be signed/MACed (`req_sig`) over the canonical
     request body.  Unsigned or wrongly signed requests get DENY — a
     line injected into stdin can no longer obtain a decision.
  3. channel binding: every request arriving on this pipe is treated
     as the agent channel.  A request claiming to be `kernel` or
     `user:admin` is refused as impersonation BEFORE the policy tables
     are consulted — the pipe can never grant a higher role.

The agent cannot kill it through the IPC channel, cannot write its
memory, and cannot make it answer ALLOW for a denied request: the
signature would not verify.  With PyNaCl absent the process runs in a
DEGRADED mode: keyed BLAKE2b MACs over a session key announced on the
same private pipe (documented: same-process code could read it — this
is why the client then denies every risk-class-A request, fail-closed).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import time

from .kernel_ipc import CHANNEL_ROLE, canonical, is_impersonation
from .safety_kernel_logic import kernel_decide


def _code_hash() -> str:
    """Self-integrity: hash of the kernel's own decision code, echoed in
    HELLO so the client can refuse a stale/tampered kernel binary."""
    from pathlib import Path
    h = hashlib.blake2b(digest_size=32)
    here = Path(__file__).parent
    for name in ("safety_kernel_proc.py", "safety_kernel_logic.py",
                 "kernel_ipc.py"):
        p = here / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


class _Blake2Signer:
    """Degraded-mode MAC (only reached when PyNaCl is missing)."""

    def __init__(self, key: bytes):
        self.key = key

    def sign(self, payload: bytes) -> bytes:
        return hashlib.blake2b(payload, key=self.key,
                                digest_size=32).digest()


class _Ed25519Signer:
    def __init__(self, sk):
        self.sk = sk

    def sign(self, payload: bytes) -> bytes:
        return self.sk.sign(payload).signature


def _new_keypair() -> tuple[str, str, object, bool]:
    """(verify_or_mac_key_hex, alg, signer, degraded)."""
    try:
        import nacl.signing
        sk = nacl.signing.SigningKey.generate()
        return (sk.verify_key.encode().hex(), "ed25519",
                _Ed25519Signer(sk), False)
    except ImportError:                                  # pragma: no cover
        seed = secrets.token_bytes(32)
        # degraded mode: the announced key IS the MAC key (it rides the
        # private pipe only); the client refuses risk-A in this mode.
        return (seed.hex(), "blake2-mac", _Blake2Signer(seed), True)


def _signature_hex(signer, payload: bytes) -> str:
    return signer.sign(payload).hex()


def _verify_request(alg: str, session_key_hex: str, body: bytes,
                    req_sig: str) -> bool:
    """Verify the client's request signature/MAC.

    ed25519: asymmetric signature with the client key announced in the
    hello_ack (only the parent process ever holds the signing key).
    blake2-mac (degraded): keyed MAC with the session key announced in
    HELLO — it proves the request came from someone who read HELLO on
    this private pipe, which is the best a stdlib-only fallback can do
    (documented degraded mode; the client additionally denies risk-A).
    """
    if not session_key_hex or not req_sig:
        return False
    try:
        if alg == "ed25519":
            from nacl.signing import VerifyKey
            VerifyKey(bytes.fromhex(session_key_hex)).verify(
                body, bytes.fromhex(req_sig))
            return True
        if alg == "blake2-mac":
            expected = hashlib.blake2b(body, key=bytes.fromhex(session_key_hex),
                                       digest_size=32).hexdigest()
            return secrets.compare_digest(expected, req_sig)
        return False
    except Exception:                                    # noqa: BLE001
        return False


def main() -> int:
    # detach from the parent's process group where the OS allows it so a
    # runaway agent cannot Ctrl-C the kernel (best effort; the parent
    # still owns the pipe — A.6 honest note)
    if os.name == "posix":                               # pragma: no cover
        try:
            os.setsid()
        except OSError:
            pass
    key_hex, alg, signer, degraded = _new_keypair()
    client_vk = ""                     # announced by the hello_ack
    acked = False
    # announce: {"hello": true, "pubkey": ..., "ts": ...}
    print(json.dumps({"hello": True, "pubkey": key_hex, "alg": alg,
                      "degraded": degraded,
                      "code_hash": _code_hash(),
                      "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req: dict = {}
        parse_failed = False
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be an object")
        except (json.JSONDecodeError, ValueError):
            parse_failed = True
        resp: dict = {}
        if parse_failed:
            resp = {"decision": "DENY", "reason": "malformed request"}
        elif req.get("hello_ack"):
            # the client's key announcement — one-shot, first line only
            if acked:
                resp = {"decision": "DENY",
                        "reason": "duplicate hello_ack"}
            else:
                client_vk = str(req.get("client_pubkey", ""))
                acked = True
                resp = {"decision": "ACK", "reason": "session bound",
                        "action": "hello_ack"}
        elif not acked:
            resp = {"decision": "DENY",
                    "reason": "no hello_ack — session not bound"}
        else:
            claimed = str(req.get("principal", "unknown"))
            body = {k: v for k, v in req.items() if k != "req_sig"}
            # which key verifies requests: the client's Ed25519 public
            # key, or (degraded) the session MAC key announced in HELLO
            verify_key = client_vk if alg == "ed25519" else key_hex
            if not _verify_request(alg, verify_key, canonical(body),
                                   str(req.get("req_sig", ""))):
                resp = {"decision": "DENY",
                        "reason": "request signature invalid — unsigned or "
                                  "forged requests are refused"}
            elif degraded and str(req.get("risk_class", "C")) == "A" \
                    and str(req.get("capability", "")) not in (
                        "fs.sandbox", "code.exec"):
                # fail-closed in the stdlib-only mode: without asymmetric
                # signatures the pipe cannot prove request origin, so
                # risk-A capabilities that reach OUTSIDE the sandbox
                # (fs.write, proc.spawn, identity, net, pip, ...) are
                # denied.  Contained sandbox execution is still served.
                resp = {"decision": "DENY",
                        "reason": "degraded crypto (no PyNaCl): risk-class-A "
                                  "denied fail-closed outside the sandbox — "
                                  "install pynacl",
                        "action": req.get("action", "")}
            elif is_impersonation(claimed):
                # channel binding: the pipe carries the agent channel;
                # kernel/user:admin can never be claimed through it
                resp = {"decision": "DENY",
                        "reason": f"principal {claimed!r} cannot be claimed "
                                  f"over the agent channel (impersonation "
                                  f"refused)"}
            else:
                decision, reason = kernel_decide(
                    kernel_up=True,
                    principal=CHANNEL_ROLE,
                    capability=str(req.get("capability", "")),
                    risk_class=str(req.get("risk_class", "C")),
                    resource=req.get("resource") or {})
                resp = {"decision": decision, "reason": reason,
                        "action": req.get("action", "")}
                if claimed != CHANNEL_ROLE:
                    resp["claimed_principal"] = claimed
                    resp["channel_principal"] = CHANNEL_ROLE
        resp["id"] = req.get("id") if isinstance(req, dict) else None
        payload = canonical({k: resp[k] for k in sorted(resp)})
        resp["signature"] = _signature_hex(signer, payload)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
