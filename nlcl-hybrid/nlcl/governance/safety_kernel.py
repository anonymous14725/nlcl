"""The Safety-Kernel CLIENT — Countermeasure 5 (Appendix A.6).

Every dangerous action the AUTONOMOUS agent wants to take goes through
ONE IPC call to the kernel process; the agent cannot proceed without a
signed ALLOW (A.6.4 'Unique Path').  The client:

  start()     boots the kernel subprocess, verifies the kernel's
              self-reported code hash against its own copy of the same
              sources (detects a stale or tampered kernel binary), pins
              the kernel's public key, and binds the session with its
              OWN Ed25519 request key (trust-on-first-use over the
              private pipe);
  request()   signs every request, sends it, waits with a timeout,
              verifies the signature over the response body and the
              echoed nonce;
  fail-closed: kernel crash, timeout, bad signature, hash mismatch or
              a kernel that never binds the session -> HALT and every
              future request returns ("DENY", "agent halted — kernel
              unreachable") — it NEVER continues with default
              permissions (A.6.6).

The kernel launch command is NOT injectable in production; tests use
the explicit `SafetyKernel.for_tests(...)` escape hatch so a typo can
never silently point the client at a fake kernel.

`card()` renders the A.6.5 kernel card for the Glass Box.
"""
from __future__ import annotations

import hashlib
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .kernel_ipc import canonical
from .safety_kernel_logic import model_check

IPC_TIMEOUT_MS = 250                     # A.6.5 (100 ms spec + test margin)
_KERNEL_SOURCES = ("safety_kernel_proc.py", "safety_kernel_logic.py",
                   "kernel_ipc.py")


def _child_env() -> dict:
    """Environment for the kernel subprocess: the package root is prepended
    to PYTHONPATH so `-m nlcl.governance.safety_kernel_proc` imports even
    when the PARENT's cwd moved elsewhere (chdir'd test, REPL session)."""
    import os
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (repo_root, env.get("PYTHONPATH", "")) if p)
    return env


def _local_code_hash() -> str:
    """Hash of the kernel sources as THIS client sees them."""
    h = hashlib.blake2b(digest_size=32)
    here = Path(__file__).parent
    for name in _KERNEL_SOURCES:
        p = here / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def _verify_response(pubkey_hex: str, alg: str, payload: bytes,
                     sig_hex: str) -> bool:
    """ed25519 asymmetric verification, or the degraded keyed BLAKE2b MAC
    (the announced key doubles as the MAC key — private pipe only)."""
    if not pubkey_hex or not sig_hex:
        return False
    if alg == "ed25519":
        try:
            from nacl.signing import VerifyKey
            VerifyKey(bytes.fromhex(pubkey_hex)).verify(
                payload, bytes.fromhex(sig_hex))
            return True
        except Exception:                                # noqa: BLE001
            return False
    expected = hashlib.blake2b(payload, key=bytes.fromhex(pubkey_hex),
                               digest_size=32).hexdigest()
    return secrets.compare_digest(expected, sig_hex)


class SafetyKernel:
    """The agent-side proxy of the unfireable kernel."""

    def __init__(self, timeout_ms: int = IPC_TIMEOUT_MS):
        self.timeout_ms = timeout_ms
        # the real kernel launch command: fixed, not injectable (tests
        # use for_tests() so the escape hatch is loud and greppable)
        self._proc_cmd = [sys.executable, "-m",
                          "nlcl.governance.safety_kernel_proc"]
        self.proc: subprocess.Popen | None = None
        self.pubkey: str | None = None
        self.alg: str = "ed25519"
        self.degraded: bool = False
        self.halted: bool = False
        self.decisions: list[dict] = []          # the audit log copy
        self._responses: "queue.Queue[dict]" = queue.Queue()
        self._reader: threading.Thread | None = None
        self.booted_at: str = ""
        self._code_hash = ""
        self._request_key = None                  # Ed25519 signing key

    @classmethod
    def for_tests(cls, proc_cmd: list[str] | None = None,
                  timeout_ms: int = IPC_TIMEOUT_MS) -> "SafetyKernel":
        """The loud escape hatch: a deliberately slow/dead/fake kernel for
        fail-closed tests.  Production code never constructs these."""
        k = cls(timeout_ms=timeout_ms)
        if proc_cmd is not None:
            k._proc_cmd = list(proc_cmd)
        return k

    # ---------------------------------------------------------------- boot
    def start(self) -> bool:
        """Boot the kernel process and bind the session.  Returns False
        (and halts) if the kernel cannot be booted or its code hash does
        not match this client's copy of the kernel sources — fail-closed
        from the start."""
        if self.halted:
            return False
        try:
            self.proc = subprocess.Popen(
                self._proc_cmd,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, bufsize=1,
                env=_child_env())
        except Exception:                                 # noqa: BLE001
            self.halted = True
            return False
        self._code_hash = _self_hash()
        try:
            hello = json.loads(self.proc.stdout.readline())
        except Exception:                                 # noqa: BLE001
            self.halted = True
            return False
        # integrity: the kernel hashes its own sources; refuse a stale
        # or modified kernel binary (both sides hash the same files)
        if hello.get("code_hash") != _local_code_hash():
            self.halted = True
            self._kill()
            return False
        self.pubkey = hello.get("pubkey")
        self.alg = str(hello.get("alg", "ed25519"))
        self.degraded = bool(hello.get("degraded", False))
        self.booted_at = hello.get("ts", "")
        # session binding: announce our own request key, then read the ACK
        try:
            if not self._bind_session():
                self.halted = True
                self._kill()
                return False
        except Exception:                                 # noqa: BLE001
            self.halted = True
            self._kill()
            return False
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        return True

    def _bind_session(self) -> bool:
        """hello_ack + ACK exchange (before the pump thread starts)."""
        client_vk_hex = ""
        if self.alg == "ed25519" and not self.degraded:
            import nacl.signing
            self._request_key = nacl.signing.SigningKey.generate()
            client_vk_hex = self._request_key.verify_key.encode().hex()
        ack_req = {"hello_ack": True, "client_pubkey": client_vk_hex,
                   "id": uuid.uuid4().hex}
        self._write_line(json.dumps(ack_req))
        line = self.proc.stdout.readline()
        ack = json.loads(line)
        return self._verify_signed(ack, ack_req["id"]) and \
            ack.get("decision") == "ACK"

    def _write_line(self, line: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _kill(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:                             # noqa: BLE001
                pass

    def _pump(self) -> None:
        """Background reader: keeps stdout drained and hands responses to
        request().  On EOF the kernel is dead -> halted."""
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._responses.put(json.loads(line))
            except json.JSONDecodeError:
                self._responses.put({"decision": "DENY",
                                     "reason": "unparseable kernel reply",
                                     "id": None, "signature": ""})
        self.halted = True

    # ------------------------------------------------------------- requests
    def request(self, principal: str, action: str, capability: str,
                risk_class: str = "A", resource: dict | None = None
                ) -> tuple[str, str]:
        """One dangerous action, one signed answer.

        Returns (decision, reason).  On any kernel fault the agent is
        HALTED and the answer is DENY — never a default ALLOW.
        """
        if self.halted or self.proc is None or self.proc.poll() is not None:
            self.halted = True
            return "DENY", "agent halted — kernel unreachable (fail-closed)"
        nonce = uuid.uuid4().hex
        req = {"id": nonce, "principal": principal, "action": action,
               "capability": capability, "risk_class": risk_class,
               "resource": resource or {}}
        # sign the canonical body with our session key (or the degraded
        # session MAC key) so injected stdin lines cannot ask anything
        try:
            if self.alg == "ed25519" and self._request_key is not None:
                req["req_sig"] = self._request_key.sign(
                    canonical(req)).signature.hex()
            else:
                req["req_sig"] = hashlib.blake2b(
                    canonical(req), key=bytes.fromhex(self.pubkey or ""),
                    digest_size=32).hexdigest()
            self._write_line(json.dumps(req))
        except (BrokenPipeError, OSError, ValueError, TypeError):
            self.halted = True
            return "DENY", "agent halted — IPC channel broken"
        try:
            resp = self._responses.get(timeout=self.timeout_ms / 1000.0)
        except queue.Empty:
            self.halted = True                # timeout: fail-closed (A.6.6)
            return "DENY", (f"agent halted — kernel did not answer within "
                            f"{self.timeout_ms} ms")
        # verify: echoed nonce + signature over the body
        if resp.get("id") != nonce:
            return "DENY", "response nonce mismatch — replay refused"
        if not self._verify_signed(resp, nonce):
            self.halted = True
            return "DENY", "agent halted — kernel response failed signature " \
                           "verification"
        self.decisions.append({**resp, "principal": principal})
        return resp.get("decision", "DENY"), resp.get("reason", "")

    def _verify_signed(self, resp: dict, nonce: str) -> bool:
        body = {k: resp[k] for k in sorted(resp) if k != "signature"}
        ok = _verify_response(self.pubkey or "", self.alg,
                              canonical(body), resp.get("signature", ""))
        return ok and resp.get("id") == nonce

    # ---------------------------------------------------------------- card
    def card(self) -> dict:
        """The A.6.5 kernel card (Glass Box view)."""
        mc = model_check()
        return {
            "version": "1.1.0",
            "state": "halted" if self.halted else
                     ("running" if self.proc and self.proc.poll() is None
                      else "stopped"),
            "pubkey": self.pubkey,
            "alg": self.alg,
            "degraded_crypto": self.degraded,
            "booted_at": self.booted_at,
            "client_code_hash": self._code_hash,
            "ipc_protocol": {
                "transport": "stdio pipes (json-lines)",
                "message_signing": self.alg,
                "request_signing": True,
                "code_hash_check": True,
                "channel_bound_principal": "agent",
                "timeout_ms": self.timeout_ms,
                "fail_closed_on_timeout": True,
            },
            "specification": mc,
            "decisions_so_far": len(self.decisions),
        }

    def shutdown(self) -> None:
        if self.proc is not None:
            try:
                assert self.proc.stdin
                self.proc.stdin.close()
            except Exception:                             # noqa: BLE001
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:                             # noqa: BLE001
                self.proc.kill()
        self.proc = None


def _nacl_ok() -> bool:
    try:
        import nacl.signing          # noqa: F401
        return True
    except ImportError:
        return False


def _self_hash() -> str:
    """Self-integrity: the code hash of this client + the kernel logic,
    reported on the card (production anchors it to the TPM, A.6.4)."""
    h = hashlib.blake2b(digest_size=16)
    for f in _KERNEL_SOURCES + ("safety_kernel.py",):
        p = Path(__file__).parent / f
        if p.exists():
            h.update(p.read_bytes())
    return "blake2b:" + h.hexdigest()
