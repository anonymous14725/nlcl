"""Section 3.2 — the invariance residual.

    res_S(E) = sum_{op in T_adm} || (I - P_S) M_op P_S E ||_F

S is approximately closed under all (guardrail-admissible) operators when
res_S(E) < epsilon.  `retention` is a complementary, clearly-labelled
extension: how much of S's own mass survives the operators — the leakage
residual is blind to a DELETE that shrinks the pattern without leaking mass
out of it, and the benchmark needs both numbers to see that.
"""
from __future__ import annotations

import numpy as np


def invariance_residual(E: np.ndarray, S: list[int], ops: list,
                        n: int | None = None, per_op: bool = False):
    """res_S(E) over the given operator instances (already admissible)."""
    if n is None:
        n = E.shape[0]
    if not S:
        return (0.0, {}) if per_op else 0.0
    from .semantic_tensor import build_projection
    from .operators import SemanticOperator

    P = build_projection(S, n)
    I = np.eye(n)
    PE = P @ E
    total, parts = 0.0, {}
    for op in ops:
        M = op.as_matrix(n) if isinstance(op, SemanticOperator) else np.asarray(op, dtype=float)
        leaked = (I - P) @ M @ PE
        r = float(np.linalg.norm(leaked, "fro"))
        parts[getattr(op, "name", f"op{len(parts)}")] = r
        total += r
    return (total, parts) if per_op else total


def retention(E: np.ndarray, S: list[int], ops: list, n: int | None = None) -> float:
    """Extension: ||P_S M P_S E||_F / ||P_S E||_F averaged over ops.

    1.0 = the pattern's mass is fully preserved; 0.0 = the pattern was wiped
    (e.g. DELETE of every member).  Complements the leakage residual.
    """
    if n is None:
        n = E.shape[0]
    if not S:
        return 1.0
    from .semantic_tensor import build_projection
    from .operators import SemanticOperator

    P = build_projection(S, n)
    PE = P @ E
    base = float(np.linalg.norm(PE, "fro"))
    if base < 1e-12:
        return 1.0
    vals = []
    for op in ops:
        M = op.as_matrix(n) if isinstance(op, SemanticOperator) else np.asarray(op, dtype=float)
        vals.append(float(np.linalg.norm(P @ M @ PE, "fro")) / base)
    return float(np.clip(np.mean(vals) if vals else 1.0, 0.0, 1.0))
