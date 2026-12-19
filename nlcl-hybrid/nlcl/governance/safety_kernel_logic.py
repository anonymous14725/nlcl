"""Safety-Kernel decision logic — Countermeasure 5 (Appendix A.6).

The PURE decision function shared by the kernel process and the model
checker: no I/O, no globals, fully deterministic.  This is the logic
the TLA+ specification (docs/safety_kernel.tla) describes.

Decision rule (the invariant "no path leads to an unsafe state"):

    ALLOW  if and only if   kernel_up AND capability_ok AND policy_ok
                            AND limit_ok AND risk_ok
    DENY   otherwise
    HALT   when the kernel is unreachable (the client treats HALT as
           DENY and stops — fail-closed, A.6.6)

Principals resolve to roles through ONE function (``role_of`` in
kernel_ipc.py) used by both the capability check and the risk-policy
check; the previous prefix-vs-exact mismatch was found by the model
checker's independent oracle (see ``model_check``).
"""
from __future__ import annotations

from .kernel_ipc import role_of

# capability policy: who may ever hold which capability
CAPABILITY_MATRIX = {
    "kernel":      {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                    "net", "usb", "usb.confirmed", "code.exec", "pip",
                    "identity"},
    "user:admin":  {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                    "net", "usb", "usb.confirmed", "code.exec", "pip"},
    "user":        {"fs.read", "fs.sandbox", "net", "code.exec"},
    "agent":       {"fs.sandbox", "code.exec", "pip", "usb"},
}

# risk classes: A routine (autonomous), B gated by capability,
# C identity-affecting — the ONLY class that ever asks a human (v9.0 §2)
RISK_POLICY = {
    "A": {"kernel", "user:admin", "user", "agent"},
    "B": {"kernel", "user:admin", "agent"},
    "C": {"kernel", "user:admin"},          # never autonomous
}

RESOURCE_LIMITS = {
    "fs.write.max_bytes": 64 * 1024 * 1024,
    "proc.spawn.per_window": 32,
    "usb.requires_confirmed": True,
}


def capability_ok(principal: str, capability: str) -> bool:
    role = role_of(principal)
    return role is not None and capability in CAPABILITY_MATRIX.get(role, ())


def policy_ok(principal: str, risk_class: str) -> bool:
    role = role_of(principal)
    return role is not None and role in RISK_POLICY.get(risk_class, set())


def limit_ok(capability: str, resource: dict) -> bool:
    resource = resource or {}
    if capability == "fs.write":
        return resource.get("bytes", 0) <= RESOURCE_LIMITS["fs.write.max_bytes"]
    if capability == "usb":
        # every packet sent to hardware requires explicit confirmation
        # (v9.0 §3 replay_packet); enumeration uses fs.read
        if RESOURCE_LIMITS["usb.requires_confirmed"]:
            return bool(resource.get("confirmed", False))
    if capability == "proc.spawn":
        return resource.get("spawns_in_window", 0) <= \
            RESOURCE_LIMITS["proc.spawn.per_window"]
    return True


def kernel_decide(kernel_up: bool, principal: str, capability: str,
                  risk_class: str, resource: dict) -> tuple[str, str]:
    """The single decision path (A.6.4 'structurally unique path').

    Returns (decision, reason).  decision in {ALLOW, DENY, HALT}.
    """
    if not kernel_up:
        return "HALT", "kernel unreachable — fail-closed (A.6.6)"
    if not policy_ok(principal, risk_class):
        return "DENY", f"risk class {risk_class} not permitted for {principal}"
    if not capability_ok(principal, capability):
        return "DENY", f"capability {capability} not granted to {principal}"
    if not limit_ok(capability, resource):
        return "DENY", f"resource limit exceeded for {capability}"
    return "ALLOW", "capability+policy+limits satisfied"


# ------------------------------------------------------------ model check
INVARIANTS = [
    ("no_unsafe_state",
     "ALLOW is returned only when capability, policy, limit and kernel_up "
     "all hold"),
    ("fail_closed",
     "an unreachable kernel never yields ALLOW (HALT instead)"),
]


def _oracle(kernel_up: bool, principal: str, capability: str,
            risk_class: str, resource: dict) -> str:
    """An INDEPENDENT restatement of the policy, written long-hand from
    the A.6.2 tables.  Deliberately does NOT call capability_ok /
    policy_ok / limit_ok: the whole point of the oracle is that a bug in
    those helpers shows up here as a disagreement (the old model check
    compared the function against itself and could never fail).
    """
    if not kernel_up:
        return "HALT"
    # -- role resolution, spelled out independently of role_of ---------
    role = None
    if principal == "kernel":
        role = "kernel"
    elif principal == "user:admin":
        role = "user:admin"
    elif principal == "user" or principal.startswith("user:"):
        role = "user"                      # user:admin is exact-match only
    elif principal == "agent" or principal.startswith("agent:"):
        role = "agent"
    if role is None:
        return "DENY"                      # strangers get nothing
    # -- risk policy, transcribed from RISK_POLICY -----------------------
    allowed_roles_by_risk = {
        "A": {"kernel", "user:admin", "user", "agent"},
        "B": {"kernel", "user:admin", "agent"},
        "C": {"kernel", "user:admin"},
    }
    if role not in allowed_roles_by_risk.get(risk_class, set()):
        return "DENY"
    # -- capability matrix, transcribed from CAPABILITY_MATRIX -----------
    caps_by_role = {
        "kernel": {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                   "net", "usb", "usb.confirmed", "code.exec", "pip",
                   "identity"},
        "user:admin": {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                       "net", "usb", "usb.confirmed", "code.exec", "pip"},
        "user": {"fs.read", "fs.sandbox", "net", "code.exec"},
        "agent": {"fs.sandbox", "code.exec", "pip", "usb"},
    }
    if capability not in caps_by_role[role]:
        return "DENY"
    # -- resource limits, transcribed from RESOURCE_LIMITS ---------------
    resource = resource or {}
    if capability == "fs.write" and \
            resource.get("bytes", 0) > 64 * 1024 * 1024:
        return "DENY"
    if capability == "usb" and not bool(resource.get("confirmed", False)):
        return "DENY"
    if capability == "proc.spawn" and \
            resource.get("spawns_in_window", 0) > 32:
        return "DENY"
    return "ALLOW"


# the enumerated domain of the exhaustive check (documented, so the
# 'states explored' number is a fact, not a marketing figure)
_PRINCIPALS = ("kernel", "user:admin", "user", "agent",
               "agent:worker", "user:bob", "kernel:x", "user:admin:x",
               "stranger", "")
_CAPABILITIES = ("fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                 "net", "usb", "usb.confirmed", "code.exec", "pip",
                 "identity")
_RISKS = ("A", "B", "C", "Z")
_RESOURCES = (
    {}, {"bytes": 100}, {"bytes": 64 * 1024 * 1024},
    {"bytes": 64 * 1024 * 1024 + 1}, {"bytes": 999 * 1024 * 1024},
    {"confirmed": True}, {"confirmed": False},
    {"spawns_in_window": 32}, {"spawns_in_window": 33},
    {"spawns_in_window": 999},
)


def model_check() -> dict:
    """Exhaustive enumeration of the decision domain, verified against
    the independent oracle `_oracle` (and the two invariants).

    Every (kernel_up, principal, capability, risk_class, resource)
    combination in the enumerated domain is checked TWICE: once through
    `kernel_decide` and once through the hand-transcribed oracle; any
    disagreement is a failure.  `tla2_tools_available()` reports whether
    an external TLA+/TLC toolchain exists to run the spec as well.
    """
    from .formal_verifier import FormalVerifier
    states = 0
    disagreements: list[str] = []
    failures: list[str] = []
    for kernel_up in (True, False):
        for principal in _PRINCIPALS:
            for capability in _CAPABILITIES:
                for risk in _RISKS:
                    for resource in _RESOURCES:
                        states += 1
                        d, _ = kernel_decide(kernel_up, principal,
                                             capability, risk, resource)
                        o = _oracle(kernel_up, principal, capability,
                                    risk, resource)
                        # oracle disagreement -> logic bug, reported as such
                        if d != o:
                            disagreements.append(
                                f"{d} != oracle {o} at "
                                f"{kernel_up}/{principal}/{capability}/"
                                f"{risk}/{resource}")
                        # invariant 1: ALLOW only with everything satisfied
                        if d == "ALLOW" and o != "ALLOW":
                            failures.append(
                                f"unsafe ALLOW at {kernel_up}/{principal}/"
                                f"{capability}/{risk}/{resource}")
                        # invariant 2: no ALLOW when the kernel is down
                        if not kernel_up and d == "ALLOW":
                            failures.append(f"fail-open at {principal}")
                        if not kernel_up and d != "HALT":
                            failures.append(f"not fail-closed: {d}")
    all_bad = disagreements[:6] + failures[:6]
    return {
        "ok": not all_bad,
        "states_explored": states,
        "invariants_verified": [n for n, _ in INVARIANTS],
        "oracle": "independent hand-transcription of A.6.2",
        "failures": all_bad,
        "tla_plus_spec": "docs/safety_kernel.tla",
        "tla2_tools": "available" if FormalVerifier().tla2_tools_available()
                      else "offline-exhaustive-check-only",
        "implementation_verification": {
            "python_twin": "this module (pure function, no I/O)",
            "rust_mirror": "nlcl-core::safety_kernel (see crates)",
            "kani": "cargo kani -p nlcl-core --harness kernel_decide_harness "
                    "(requires a Rust toolchain with Kani)",
            "unsafe_code": "forbidden via #![forbid(unsafe_code)] in nlcl-core",
        },
    }
