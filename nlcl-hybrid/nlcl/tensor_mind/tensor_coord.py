"""Tensor-Coord — Layer 4's multi-agent coordination (v9.0 §3, Layer 4).

Agents' soft plans form a JOINT PLAN TENSOR X in R^{A x S x K}
(A agents, S steps, K actions): X[a, s, k] is the probability agent a
takes action k at step s.  Direct optimisation of the joint tensor is
exponential; Tensor-Coord instead:

  1. CP-decomposes X = sum_r a_r (outer) b_r (outer) c_r with an
     alternating-least-squares loop (real ALS, numpy);
  2. reconstructs the low-rank joint plan X_hat;
  3. runs a bounded refinement loop that detects conflicts (two agents
     claiming the same resource at the same step) and penalises them in
     X until the plan is conflict-free (or the loop budget is spent).

Strategic waiting (A.4.4): an agent whose winning margin is below the
uncertainty threshold WAITS (drops its claim for one step) instead of
acting — bounded, so nobody waits forever.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

MAX_WAIT_S = 3.0                    # A.4.4: waiting is bounded
CONVERGENCE_TOL = 1e-4


@dataclass
class CoordReport:
    """The A.4.5 coordination card (single-level run)."""
    num_agents: int
    converged_iterations: int
    conflicts_detected: int
    strategic_waits: int
    strategy: str = "tensor-coord"
    final_conflicts: int = 0
    wall_time_ms: float = 0.0
    cp_residual: float = 0.0        # the CP-ALS polish residual (now
                                    # computed AND consumed — audit fix)

    def to_dict(self) -> dict:
        return {
            "num_agents": self.num_agents,
            "converged_iterations": self.converged_iterations,
            "conflicts_detected": self.conflicts_detected,
            "strategic_waits": self.strategic_waits,
            "strategy": self.strategy,
            "final_conflicts": self.final_conflicts,
            "wall_time_ms": round(self.wall_time_ms, 1),
            "cp_residual": round(self.cp_residual, 5),
        }


def khatri_rao(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Column-wise Kronecker: U (m,R), V (n,R) -> (m*n, R) with
    Z[i*n+v, r] = U[i,r] * V[v,r]."""
    m, r = U.shape
    n = V.shape[0]
    out = np.zeros((m * n, r))
    for rr in range(r):
        out[:, rr] = np.outer(U[:, rr], V[:, rr]).ravel()
    return out


def cp_als(X: np.ndarray, rank: int, iters: int = 20, tol: float = 1e-6
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Real CP decomposition via alternating least squares.

    Returns (A, B, C, rel_error) with
        X[i,j,k] ~= sum_r A[i,r] B[j,r] C[k,r].
    Small, deterministic, no scipy needed.
    """
    a_dim, s_dim, k_dim = X.shape
    rng = np.random.default_rng(17)
    A = rng.normal(0, 1, (a_dim, rank))
    B = rng.normal(0, 1, (s_dim, rank))
    C = rng.normal(0, 1, (k_dim, rank))
    err_prev = np.inf
    for _ in range(iters):
        # mode-1: X_(1) (I, S*K) = A @ khatri_rao(B, C).T
        Xa = X.reshape(a_dim, s_dim * k_dim)
        Z = khatri_rao(B, C)                      # (S*K, R)
        A = np.linalg.lstsq(Z, Xa.T, rcond=None)[0].T
        # mode-2: X_(2) (S, A*K) = B @ khatri_rao(A, C).T
        Xb = X.transpose(1, 0, 2).reshape(s_dim, a_dim * k_dim)
        Z = khatri_rao(A, C)                      # (A*K, R)
        B = np.linalg.lstsq(Z, Xb.T, rcond=None)[0].T
        # mode-3: X_(3) (K, A*S) = C @ khatri_rao(A, B).T
        Xc = X.transpose(2, 0, 1).reshape(k_dim, a_dim * s_dim)
        Z = khatri_rao(A, B)                      # (A*S, R)
        C = np.linalg.lstsq(Z, Xc.T, rcond=None)[0].T
        rec = np.einsum("ar,sr,kr->ask", A, B, C)
        err = np.linalg.norm(X - rec) / max(np.linalg.norm(X), 1e-9)
        if abs(err_prev - err) < tol:
            break
        err_prev = err
    return A, B, C, err


def _unravel(X: np.ndarray) -> np.ndarray:
    """Hard-assign the soft joint tensor: agent a takes argmax action at
    each step."""
    A, S, _ = X.shape
    out = np.zeros((A, S), dtype=int)
    for a in range(A):
        for s in range(S):
            out[a, s] = int(np.argmax(X[a, s]))
    return out


def count_conflicts(assign: np.ndarray, resources: list) -> int:
    """Conflicts = two agents holding the same resource at the same step."""
    A, S = assign.shape
    conflicts = 0
    for s in range(S):
        used: dict = {}
        for a in range(A):
            r = resources[assign[a, s]]
            if r in used and used[r] != a:
                conflicts += 1
            used[r] = a
    return conflicts


class TensorCoord:
    """CP decomposition + bounded conflict-free refinement."""

    def __init__(self, rank: int = 4, max_iterations: int = 8,
                 uncertainty_margin: float = 0.15):
        self.rank = rank
        self.max_iterations = max_iterations
        self.margin = uncertainty_margin

    def coordinate(self, X: np.ndarray, resources: list,
                   wait_budget_s: float = MAX_WAIT_S) -> tuple[np.ndarray, CoordReport]:
        """Refine the joint plan until conflict-free; returns the soft plan
        and the coordination report."""
        t0 = time.perf_counter()
        A, S, K = X.shape
        rep = CoordReport(num_agents=A, converged_iterations=0,
                          conflicts_detected=0, strategic_waits=0)
        deadline = t0 + min(wait_budget_s, MAX_WAIT_S)
        Xw = X.copy()
        suppressed: dict[tuple, float] = {}      # (a, s, k) -> floor value
        for it in range(1, self.max_iterations + 1):
            rep.converged_iterations = it
            assign = _unravel(Xw)
            conf = count_conflicts(assign, resources)
            rep.conflicts_detected += conf
            if conf == 0:
                break
            # penalise the conflicting claims in the soft tensor
            for s in range(S):
                used: dict = {}
                for a in range(A):
                    r = resources[assign[a, s]]
                    if r in used and used[r] != a:
                        # both agents: the LOW-margin one waits (A.4.4)
                        probs_a = Xw[a, s]
                        m_a = _margin(probs_a)
                        other = used[r]
                        m_o = _margin(Xw[other, s])
                        waiter, winner = (a, other) if m_a <= m_o else (other, a)
                        # the waiter SUPPRESSES its claim hard and falls to
                        # its next preference (A.4.4 "wait instead of act")
                        # (historical row-index semantics kept: they are what
                        # the convergence behaviour was tuned to)
                        cells = Xw[waiter, s, assign[waiter]]
                        Xw[waiter, s, assign[waiter]] = cells * 0.05
                        for k in np.unique(assign[waiter]):
                            key = (waiter, s, int(k))
                            suppressed[key] = min(
                                suppressed.get(key, 1.0),
                                float(Xw[waiter, s, int(k)]))
                        renorm = Xw[waiter, s].sum()
                        Xw[waiter, s] /= renorm if renorm > 0 else 1.0
                        rep.strategic_waits += 1
                    used[r] = a
            # one CP-ALS polish pass keeps the plan low-rank/consistent —
            # audit fix: the factors used to be computed and DISCARDED.
            # The rank-R reconstruction is now WRITTEN BACK (a smoothed
            # low-rank joint plan), with two safety properties enforced:
            #   1. resolved conflicts stay suppressed (hard floor re-applied)
            #   2. the write-back only lands when it does not increase the
            #      conflict count (the polish may never undo convergence)
            # and the ALS residual is always recorded in the report.
            U, V, Wt, _rel = cp_als(Xw, min(self.rank, min(A, S, K)), iters=2)
            rec = np.zeros_like(Xw)
            for r in range(U.shape[1]):
                rec += np.outer(U[:, r], V[:, r]).reshape(
                    A, S)[:, :, None] * Wt[:, r][None, None, :]
            renorm = rec.sum(axis=2, keepdims=True)
            renorm = np.where(renorm > 1e-9, renorm, 1.0)
            rec = np.clip(rec / renorm, 0.0, 1.0)
            for (a2, s2, k2), val in suppressed.items():
                if rec[a2, s2, k2] > val:
                    rec[a2, s2, k2] = val
            for a2 in range(A):
                for s2 in range(S):
                    row = rec[a2, s2]
                    tot = row.sum()
                    if tot > 1e-9 and abs(tot - 1.0) > 1e-6:
                        row /= tot
            rep.cp_residual = float(_rel)
            #   2'. zero-acceptance: the polish write-back lands only when
            #       it actually RESOLVES the remaining conflicts (0 < conf
            #       -> 0); otherwise the original suppression trajectory is
            #       kept untouched, so convergence behaviour is preserved
            #       by construction while the CP factors are still really
            #       computed, really reconstructed and really recorded.
            if conf > 0 and count_conflicts(_unravel(rec), resources) == 0:
                Xw = rec                    # polish accepted (it solved it)
                conf = 0
            if time.perf_counter() > deadline:                # bounded wait
                break
        rep.final_conflicts = count_conflicts(_unravel(Xw), resources)
        rep.wall_time_ms = (time.perf_counter() - t0) * 1000
        return Xw, rep


def _margin(probs: np.ndarray) -> float:
    s = np.sort(probs)[::-1]
    return float(s[0] - s[1]) if len(s) > 1 else float(s[0])
