"""Safety-Kernel IPC wire format (shared by process and client).

One place for the canonical-JSON rule so both sides always agree on
what is being signed.  Two signatures ride on every exchange:

  * RESPONSE signature: the kernel signs its decision (Ed25519, or a
    keyed BLAKE2b MAC in the degraded no-PyNaCl mode);
  * REQUEST signature: the client signs every request with its own
    per-session key so a line injected into the kernel's stdin can
    never obtain a decision it was not entitled to ask for.

`role_of` is the single principal-resolution rule shared by the kernel
process, the pure decision function, and the model checker.  It kills
the old prefix-matching weakness where a string like ``"kernel:x"``
inherited the OS-kernel role from ``capability_ok`` while ``policy_ok``
matched exact principals only.
"""
from __future__ import annotations

import json

# the channel every request arriving on the kernel's stdin is bound to:
# the parent (the agent) may never claim another role through the pipe
CHANNEL_ROLE = "agent"
RESERVED_PRINCIPALS = frozenset({"kernel", "user:admin"})


def canonical(obj: dict) -> bytes:
    """The exact byte string both sides sign/MAC."""
    return json.dumps(obj, sort_keys=True,
                      separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def role_of(principal: str) -> str | None:
    """Resolve a principal to a policy role, or None.

    ``kernel`` (the OS kernel itself) is exact-match only: no
    sub-principal spelling inherits it.  ``user:admin`` is exact only.
    ``user`` accepts named users (``user:bob``), ``agent`` accepts
    named agents (``agent:worker``) — anything else resolves to no role.
    """
    if principal == "kernel":
        return "kernel"
    if principal == "user:admin":
        return "user:admin"
    if principal == "user" or principal.startswith("user:"):
        return "user"
    if principal == "agent" or principal.startswith("agent:"):
        return "agent"
    return None


def is_impersonation(claimed_principal: str) -> bool:
    """Would claiming this principal over the agent channel be an attempt
    to escalate?  The pipe is BOUND to the agent channel: every claim
    that does not resolve to the agent role — kernel, user:admin, plain
    users, strangers, ``kernel:x`` spellings — is impersonation and is
    answered DENY before any policy table is consulted."""
    return role_of(claimed_principal) != "agent"
