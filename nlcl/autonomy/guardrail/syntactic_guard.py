"""Section 5.2 — admissibility check + role projector.

    permits(op, S)      type check: required roles must be present in
                        roles(S) OR carried by the operator instance itself
    projection(op)      orthogonal projector Pi_{tau(op)} on V_Y (m x m);
                        Pi = 0 means the combined operator T (x) Pi of
                        Section 2.4 annihilates the op — a syntactic block.
"""
from __future__ import annotations

import numpy as np

from .signatures import M, OPERATOR_SIGNATURES, ROLE_INDEX, op_instance_roles


class SyntacticGuardrail:
    def __init__(self, signatures: dict | None = None):
        self.signatures = signatures or OPERATOR_SIGNATURES

    # ------------------------------------------------------------------ lookup
    def signature(self, name: str) -> dict | None:
        return self.signatures.get(str(name).upper())

    def permits(self, op, S) -> bool:
        """Check if operator op is admissible on subset S.

        `op` may be a SemanticOperator, a nlcl.ir.Op, or a plain string name.
        `S` is a list of row indices into the current tensor; the roles of
        those rows (roles(S)) must cover the signature's requires, together
        with the roles the op instance itself carries.
        """
        name = str(getattr(op, "name", op) if not isinstance(op, str) else op).upper()
        sig = self.signature(name)
        if sig is None:
            return False                        # unknown operator -> reject

        tensor = getattr(op, "tensor_ref", None)   # SemanticOperator carries its tensor
        if tensor is not None and S:
            present = tensor.roles_of(list(S))
        else:
            present = frozenset()
        present = present | op_instance_roles(op)
        required = set(sig["requires"])
        return required.issubset(present)

    def projection(self, op) -> np.ndarray:
        """Orthogonal projector onto the admissible role subspace (m x m).

        Pi_{tau(op)} = sum_{r_k in tau(op)} r_k r_k^T   (Section 2.4); the
        zero matrix means 'no admissible role' -> the operator is blocked.
        """
        name = str(getattr(op, "name", op) if not isinstance(op, str) else op).upper()
        sig = self.signature(name)
        if sig is None:
            return np.zeros((M, M))
        Pi = np.zeros((M, M))
        for role in sig["admissible_roles"]:
            idx = ROLE_INDEX[role]
            Pi[idx, idx] = 1.0
        return Pi

    def blocked(self, op) -> bool:
        """True when Pi_{tau(op)} = 0 (type-level block, Section 5.3)."""
        return not self.projection(op).any()

    def combined_operator(self, T_op: np.ndarray, op) -> np.ndarray:
        """T_tilde = T_op (x) Pi_{tau(op)} on V_S (x) V_Y (Section 2.4)."""
        Pi = self.projection(op)
        if not Pi.any():
            return np.zeros((T_op.shape[0] * M, T_op.shape[1] * M))
        return np.kron(T_op, Pi)

    def unbind(self, combined: np.ndarray, role: str) -> np.ndarray:
        """Recover the semantic part via the inner product with r_k
        (unbinding, Section 2.4): E_i = <E_{i,k}, r_k>_{V_Y}."""
        idx = ROLE_INDEX[role]
        m = combined.shape[0] // M
        return combined.reshape(m, M, -1)[:, idx, :]
