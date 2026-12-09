"""Section 5 — the syntactic guardrail as a type system.

V_Y is spanned by the orthonormal role basis

    R = {subject, object, property, behavior, connection}      (m = |R| = 5)

and every NLCL operator carries a type signature: which roles it requires to
be present (in the target subset or in the operator instance itself), what it
produces, and which roles it may act on.  `permits()` is a pure table
lookup — the guardrail costs O(1) per operator.
"""
from __future__ import annotations

ROLES = ("subject", "object", "property", "behavior", "connection")
ROLE_INDEX = {r: k for k, r in enumerate(ROLES)}
M = len(ROLES)

# PROPERTIES is the architecture's name for NLCL's SET; both are accepted.
OPERATOR_SIGNATURES: dict[str, dict] = {
    "CREATE": {
        "requires": [],                       # creation needs no existing role
        "produces": ["subject", "object"],
        "admissible_roles": {"subject", "object"},
    },
    "SET": {
        "requires": ["subject"],
        "produces": ["property"],
        "admissible_roles": {"subject", "property"},
    },
    "PROPERTIES": {                           # architecture alias of SET
        "requires": ["subject"],
        "produces": ["property"],
        "admissible_roles": {"subject", "property"},
    },
    "UNSET": {
        "requires": ["subject", "property"],
        "produces": [],
        "admissible_roles": {"subject", "property"},
    },
    "BEHAVIOR": {
        "requires": ["subject", "behavior"],
        "produces": ["behavior"],
        "admissible_roles": {"subject", "object", "behavior"},
    },
    "CONNECT": {
        "requires": ["subject", "object"],
        "produces": ["connection"],
        "admissible_roles": {"subject", "object", "connection"},
    },
    "DISCONNECT": {
        "requires": ["subject", "connection"],
        "produces": [],
        "admissible_roles": {"subject", "object", "connection"},
    },
    "DELETE": {
        "requires": ["subject"],
        "produces": [],
        "admissible_roles": {"subject", "object"},
    },
    "RENAME": {
        "requires": ["subject"],
        "produces": ["subject"],
        "admissible_roles": {"subject", "object"},
    },
    "DOMAIN": {
        "requires": [],
        "produces": [],
        "admissible_roles": {"subject"},
    },
    "FOCUS": {
        "requires": ["subject"],
        "produces": [],
        "admissible_roles": {"subject", "object"},
    },
}


def role_vector(role: str) -> np.ndarray:
    """Unit vector r_k of role in V_Y (imported lazily; numpy is a hard dep)."""
    import numpy as np
    v = np.zeros(M)
    v[ROLE_INDEX[role]] = 1.0
    return v


def op_instance_roles(op) -> frozenset[str]:
    """Roles carried by an operator *instance* itself (its arguments).

    Works on nlcl.ir.Op (reads its fields), on SemanticOperator (unions its
    .roles with the roles of the underlying nlcl_op), and on plain strings
    (no roles).  A well-formed CONNECT carries subject+object+connection; a
    malformed one (no dst) carries only subject — the type check can then
    reject it before the interpreter ever sees it.
    """
    roles: set[str] = set(getattr(op, "roles", frozenset()) or frozenset())
    nlcl_op = getattr(op, "nlcl_op", None)
    if nlcl_op is None and hasattr(op, "action") and hasattr(op, "props"):
        nlcl_op = op                                  # a raw nlcl.ir.Op
    if nlcl_op is not None:
        act = str(getattr(nlcl_op, "action", "")).upper()
        if getattr(nlcl_op, "target", None):
            roles.add("subject")
        if getattr(nlcl_op, "dst", None):
            roles.add("object")
            if act == "CONNECT":
                roles.add("connection")
        if getattr(nlcl_op, "props", None):
            roles.add("property")
        if getattr(nlcl_op, "behavior", None):
            roles.add("behavior")
        if getattr(nlcl_op, "via", None):
            roles.add("connection")
    return frozenset(roles)
