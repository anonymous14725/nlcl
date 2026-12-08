"""Section 3.3 — Level 2: Self-Restructuring.

Discover invariant subspaces of the cycle operator

    T_cycle = T_op_k o ... o T_op_1

with two tools (the general search is NP-hard; both tools restrict to low-
dimensional structural subspaces):

  Tool A  ordered Schur:  T_cycle = Q T Q^H with eigenvalues ordered by the
          stability criterion |lambda| <= 1 (scipy.linalg.schur(sort=...),
          the ordered-Schur reordering of Golub & Van Loan ch. 7).  The first
          columns of Q span the selected invariant subspace.
  Tool B  Krylov: K_m(T, v) = span{v, Tv, ..., T^{m-1}v} approximates the
          smallest invariant subspace containing the core token v; we stop
          when the invariance residual of the next vector drops below tol.

T_cycle is normalized by its Frobenius norm before Schur so eigenvalues stay
in [-1, 1] (Section 9.5, note 2).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import schur

from ..core.operators import SemanticOperator, compose_operators


def _ordered_schur(T: np.ndarray, stability: float = 1.0):
    """Schur decomposition with eigenvalues ordered by |lambda| <= stability.

    The matrix is normalized by its Frobenius norm for numerical stability
    (Section 9.5, note 2) but the stability criterion is applied on the
    ORIGINAL scale (|lambda_norm| * ||T||_F <= stability), so normalization
    never changes which eigenvalues count as stable.

    Returns (T_schur, Q, k) where the first k columns of Q span the selected
    invariant subspace.  Falls back to plain Schur + QR over the selected
    eigenvectors if the sorted path is unavailable.
    """
    fro = float(np.linalg.norm(T, "fro"))
    A = T / fro if fro > 1e-12 else T
    crit = (lambda x: bool(abs(x) * fro <= stability + 1e-9)) if fro > 1e-12 \
        else (lambda x: bool(abs(x) <= stability + 1e-9))
    try:
        T_s, Q, k = schur(A, output="complex", sort=crit)
        return np.asarray(T_s), np.asarray(Q), int(k), "schur_sort"
    except Exception:                                        # pragma: no cover
        T_s, Q = schur(A, output="complex")
        ev = np.abs(np.diag(T_s)) * fro
        sel = ev <= stability + 1e-9
        k = int(sel.sum())
        if k:
            Qs, _ = np.linalg.qr(Q[:, sel])
            return np.asarray(T_s), Qs, k, "schur_eig_qr"
        return np.asarray(T_s), np.asarray(Q), 0, "schur_eig_qr"


def self_restructure(E: np.ndarray, C: np.ndarray, ops: list, max_k: int = 20,
                     tol: float = 1e-6, stability: float = 1.0):
    """Level 2: Self-Restructuring (ordered Schur).

    Args:
        E: semantic tensor, shape (n, d)
        C: adjacency matrix, shape (n, n)
        ops: list of semantic operators (or plain n x n matrices)
        max_k: maximum dimension of the invariant subspace (compactness)
        tol: residual threshold
        stability: eigenvalue radius selected to the front of the Schur form

    Returns:
        (U_S: basis matrix, residual: float) or (None, residual) if failed.
    """
    n = E.shape[0]
    if n == 0:
        return None, float("inf")
    T_cycle = compose_operators(ops, n)

    T_s, Q, k_sel, _ = _ordered_schur(T_cycle, stability)

    # compactness constraint
    k = min(k_sel, max_k)
    if k == 0:
        return None, float("inf")

    U_S = Q[:, :k]
    I = np.eye(n)
    residual = float(np.linalg.norm((I - U_S @ U_S.conj().T) @ T_cycle @ U_S, "fro"))

    if residual < tol:
        return U_S, residual
    return None, residual


def krylov_subspace(T: np.ndarray, v: np.ndarray, m_max: int = 20, tol: float = 1e-6):
    """Tool B: K_m(T, v) with early stop on the invariance residual.

    Builds an orthonormal basis Q of span{v, Tv, ..., T^{m-1}v} and stops as
    soon as ||(I - QQ^H) T q_new|| < tol.  Returns (Q, residual).
    """
    n = T.shape[0]
    v = np.asarray(v, dtype=complex if np.iscomplexobj(T) else float)
    nv = np.linalg.norm(v)
    if n == 0 or nv < 1e-12:
        return np.zeros((n, 0)), float("inf")
    Q = [v / nv]
    residual = float("inf")
    for _ in range(m_max - 1):
        w = T @ Q[-1]
        # orthogonalize against the current basis (modified Gram-Schmidt)
        for q in Q:
            w = w - (np.conj(q) @ w) * q
        nw = np.linalg.norm(w)
        # invariance residual: how much of T's action on the span leaves it
        Qm = np.stack(Q, axis=1)
        proj = Qm @ (np.conj(Qm.T) @ w)
        residual = float(np.linalg.norm(w - proj))
        if nw < 1e-12 or residual < tol:
            break
        Q.append(w / nw)
    Qm = np.stack(Q, axis=1)
    # final residual: ||(I - QQ^H) T Q||_F
    I = np.eye(n)
    residual = float(np.linalg.norm((I - Qm @ Qm.conj().T) @ T @ Qm, "fro"))
    return Qm, residual


def pattern_entities(U_S: np.ndarray, threshold: float = 0.5):
    """Rows (entities) with high weight in the discovered basis.

    weight_i = ||U_S[i, :]||_2 / max_j ||U_S[j, :]||_2;  the pattern core is
    every entity whose weight >= threshold.  Returns (rows, weights).
    """
    if U_S is None or U_S.size == 0:
        return [], np.zeros(0)
    w = np.linalg.norm(np.real(U_S), axis=1)
    mx = w.max() if w.size else 0.0
    weights = w / mx if mx > 1e-12 else w
    rows = [int(i) for i in range(len(weights)) if weights[i] >= threshold]
    return rows, weights


def rearrange(U_S: np.ndarray):
    """The re-arrangement transform of Section 3.3: permutation pi sorting
    entities by pattern weight (descending), so the pattern separates into
    the top-left block of the permuted IR."""
    if U_S is None or U_S.size == 0:
        return []
    w = np.linalg.norm(np.real(U_S), axis=1)
    return list(np.argsort(-w))


def discover_pattern(E: np.ndarray, C: np.ndarray, ops: list, names: list[str] | None = None,
                     max_k: int = 20, tol: float = 1e-6, krylov_core: int | None = None,
                     tool: str = "auto"):
    """Bench-facing wrapper: run both tools and pick the most informative
    invariant subspace.

    tool: "auto"  run ordered Schur (Tool A) and Krylov from the core token
                  (Tool B); prefer a *separable* pattern (a core that is a
                  strict, non-empty subset of the entities), then Schur, then
                  the smaller subspace.  This makes the two tools exactly the
                  complementary pair Section 3.3 describes.
          "schur" | "krylov"  force one tool.

    Returns a JSON-serialisable dict (the complex basis rides along under
    "basis" and must be popped before serialisation).
    """
    n = E.shape[0]
    out = {"n": n, "method": None, "k": 0, "residual": float("inf"),
           "eigenvalues": [], "core_rows": [], "core_entities": [],
           "weights": [], "rearrangement": [], "trivial": True}
    if n == 0:
        return out
    names = names or [str(i) for i in range(n)]
    T_cycle = compose_operators(ops, n)
    out["eigenvalues"] = [float(np.round(abs(z), 4)) for z in np.linalg.eigvals(T_cycle)]

    # Tool B: Krylov from a core token (default: the most *influential*
    # entity — highest graph degree + highest out-influence in T_cycle —
    # because the core token must generate the pattern, not receive it)
    def _krylov():
        core = krylov_core
        if core is None:
            deg = (np.abs(C).sum(axis=0) + np.abs(C).sum(axis=1))
            influence = np.abs(T_cycle - np.diag(np.diag(T_cycle))).sum(axis=0)
            score = deg + influence
            core = int(np.argmax(score)) if score.any() else 0
        v = np.zeros(n)
        v[core] = 1.0
        return krylov_subspace(T_cycle, v, m_max=min(max_k, n))

    candidates: list[tuple[str, np.ndarray, float]] = []
    if tool in ("auto", "schur"):
        U_S, res = self_restructure(E, C, ops, max_k=max_k, tol=tol)
        if U_S is not None:
            candidates.append(("schur", U_S, res))
    if tool in ("auto", "krylov"):
        Q, kres = _krylov()
        if Q.shape[1] > 0 and kres < 1e-3:
            candidates.append(("krylov", Q, float(kres)))

    def _rank(c):
        method, U, _res = c
        rows, _w = pattern_entities(U)
        separable = 0 < len(rows) < n                       # a strict pattern
        return (0 if separable else 1,                      # prefer separable
                0 if method == "schur" else 1,              # then Tool A
                U.shape[1])                                 # then smaller k

    if candidates:
        best = min(candidates, key=_rank)
        method, U, res = best
        rows, w = pattern_entities(U)
        out.update(method=method, k=int(U.shape[1]), residual=float(res),
                   core_rows=rows, core_entities=[names[i] for i in rows],
                   weights=[round(float(x), 4) for x in w],
                   rearrangement=[int(i) for i in rearrange(U)],
                   trivial=(U.shape[1] >= n and len(rows) >= n))
        out["basis"] = U
        out["tools_available"] = [c[0] for c in candidates]
    else:
        out.update(method="failed", rearrangement=list(range(n)))
    return out
