"""Section 4 — Invariance Transparency.

The key question the architecture asks: *which semantic subspace is closed
under which syntactic operator?*  The answer is the binary matrix

    M_{S,Y}[i, j] = 1   iff   T_op_j preserves semantic subspace S_i

computed from the invariance residual.  Together with the guardrail this
yields a three-valued verdict per (pattern, operator) pair:

    blocked   the type system refused the operator outright (Pi = 0)
    closed    admissible and res_S < epsilon
    broken    admissible but res_S >= epsilon

Such a report is not extractable from an entangled LLM, because syntax and
meaning are mixed in the same weights; here the two planes are factored by
construction (Section 2.4).
"""
from __future__ import annotations

import numpy as np


def invariance_transparency_matrix(subspaces, operators, E, epsilon: float = 1e-6,
                                   syntactic_guard=None, n: int | None = None):
    """M_{S,Y}[i, j] = 1 if T_op_j preserves subspace S_i.

    Args:
        subspaces: list of row-index lists (one per discovered pattern)
        operators: list of SemanticOperator instances
        E: the semantic tensor the rows index
        epsilon: invariance threshold
        syntactic_guard: when given, inadmissible operators are excluded
            from the residual (blocked at type level) and reported as -1.
    """
    from ..core.residual import invariance_residual

    if n is None:
        n = E.shape[0]
    M = np.zeros((len(subspaces), len(operators)))
    for i, S in enumerate(subspaces):
        for j, op in enumerate(operators):
            if syntactic_guard is not None and not syntactic_guard.permits(op, S):
                M[i, j] = -1.0                       # blocked by the type system
                continue
            res = invariance_residual(E, S, [op], n=n)
            M[i, j] = 1.0 if res < epsilon else 0.0
    return M


def transparency_report(subspaces, operators, E, names, op_names=None,
                        epsilon: float = 1e-6, syntactic_guard=None) -> str:
    """Human-readable report: a table plus one sentence per pattern.

    > "Pattern A is closed under BEHAVIOR, but is broken under CONNECT."

    Cells closed only in the leakage sense but with collapsed pattern
    retention (a DELETE) are marked 'closed*' — the invariance residual of
    Section 3.2 cannot see mass that vanishes inside the subset.
    """
    from ..core.residual import retention

    M = invariance_transparency_matrix(subspaces, operators, E, epsilon, syntactic_guard)
    op_names = op_names or [getattr(op, "name", f"op{j}") for j, op in enumerate(operators)]
    lines = ["| pattern | " + " | ".join(op_names) + " |",
             "|---" * (len(op_names) + 1) + "|"]
    for i, S in enumerate(subspaces):
        label = f"{names[i]} ({','.join(str(s) for s in S)})"
        cells = []
        for j, op in enumerate(operators):
            if M[i, j] == 1.0 and retention(E, S, [op]) < 0.95:
                cells.append("closed*")                     # retention collapse
            else:
                cells.append({1.0: "closed", 0.0: "BROKEN", -1.0: "blocked"}[float(M[i, j])])
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    for i, S in enumerate(subspaces):
        closed = [op_names[j] for j in range(len(op_names)) if M[i, j] == 1.0]
        broken = [op_names[j] for j in range(len(op_names)) if M[i, j] == 0.0]
        blocked = [op_names[j] for j in range(len(op_names)) if M[i, j] == -1.0]
        parts = [f"Pattern {names[i]} is closed under "
                 f"{', '.join(closed) if closed else '(none)'}."]
        if broken:
            parts.append(f"It is broken under {', '.join(broken)}.")
        if blocked:
            parts.append(f"Type system blocks: {', '.join(blocked)}.")
        lines.append(" ".join(parts))
    return "\n".join(lines)
