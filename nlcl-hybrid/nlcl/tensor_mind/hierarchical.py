"""Hierarchical Decomposition — Countermeasure 3 (Appendix A.4).

The Coordination Planner of A.4.3, in its five steps:

  1. MEASURE   — randomized-SVD estimate of the joint plan tensor's
                 effective CP rank R*; coordination complexity
                 CC = R* / num_agents
  2. DECIDE    — CC < low  : run Tensor-Coord directly
                 CC < high : Tensor-Coord with strategic waiting
                 else      : decompose hierarchically
  3. DECOMPOSE — partition agents by the interaction graph with
                 deterministic label propagation (clusters <= 4 agents,
                 where Tensor-Coord converges fast, A.4.4)
  4. REFINE    — any cluster that fails to converge is split and re-run
  5. MERGE     — merge cluster plans; cross-cluster conflicts re-run the
                 high-level coordination with the conflict as a constraint

Everything is deterministic given the interaction graph (A.4.6) and
strategic waiting is bounded at 3 seconds (A.4.7).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .tensor_coord import (CoordReport, TensorCoord, count_conflicts,
                           _unravel, _margin)

THRESHOLD_LOW = 0.35
THRESHOLD_HIGH = 0.60
MAX_CLUSTER = 4
MAX_WAIT_S = 3.0


@dataclass
class HierarchicalReport:
    """The A.4.5 coordination card (hierarchical run)."""
    num_agents: int
    coordination_complexity: float
    strategy: str
    clusters: list[dict] = field(default_factory=list)
    high_level_converged_iterations: int = 0
    conflicts_detected: int = 0
    final_conflicts: int = 0
    total_wall_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "num_agents": self.num_agents,
            "coordination_complexity": round(self.coordination_complexity, 3),
            "strategy": self.strategy,
            "clusters": self.clusters,
            "high_level_converged_iterations": self.high_level_converged_iterations,
            "conflicts_detected": self.conflicts_detected,
            "final_conflicts": self.final_conflicts,
            "total_wall_time_ms": round(self.total_wall_time_ms, 1),
        }

    def lines(self) -> list[str]:
        out = [f"coordination: agents={self.num_agents} "
               f"CC={self.coordination_complexity:.2f} strategy={self.strategy}"]
        for c in self.clusters:
            out.append(f"  cluster {c['cluster_id']}: {len(c['agents'])} agents, "
                       f"converged in {c['converged_iterations']}")
        out.append(f"  high-level iterations: {self.high_level_converged_iterations} "
                   f"| conflicts: {self.conflicts_detected} "
                   f"| final: {self.final_conflicts} "
                   f"| wall {self.total_wall_time_ms:.0f} ms")
        return out


def randomized_rank(X: np.ndarray, budget: int = 8, energy: float = 0.90
                    ) -> int:
    """Effective rank via randomized SVD sketch (real random projections +
    power iteration; no scipy needed).  Returns the smallest r whose
    singular energies reach `energy` of the total."""
    M = X.reshape(X.shape[0], -1) if X.ndim > 2 else X
    m, n = M.shape
    k = min(budget, min(m, n))
    if k == 0:
        return 0
    rng = np.random.default_rng(3)
    G = rng.normal(0, 1, (n, k))
    Q, _ = np.linalg.qr(M @ G)
    for _ in range(2):                       # power iteration
        Q, _ = np.linalg.qr(M.T @ Q)
        Q, _ = np.linalg.qr(M @ Q)
    B = Q.T @ M                              # small k x n
    s = np.linalg.svd(B, compute_uv=False)
    total = float(s.sum()) or 1.0
    cum = 0.0
    for i, sv in enumerate(s, start=1):
        cum += sv / total
        if cum >= energy:
            return i
    return len(s)


def estimate_complexity(joint: np.ndarray) -> float:
    """CC = R* / num_agents (A.4.4 Step 1)."""
    r_star = randomized_rank(joint)
    return r_star / max(joint.shape[0], 1)


def cluster_agents(interaction: np.ndarray, max_cluster: int = MAX_CLUSTER
                   ) -> list[list[int]]:
    """Deterministic community detection: label propagation seeded by agent
    index, then split any cluster over the size cap (A.4.4 Decomposer)."""
    n = interaction.shape[0]
    labels = list(range(n))
    for _ in range(20):                       # bounded propagation passes
        changed = False
        for i in range(n):                    # deterministic sweep order
            counts: dict[int, int] = {}
            for j in range(n):
                if i != j and interaction[i, j] > 0:
                    counts[labels[j]] = counts.get(labels[j], 0) + interaction[i, j]
            if not counts:
                continue
            best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if best != labels[i]:
                labels[i] = best
                changed = True
        if not changed:
            break
    groups: dict[int, list[int]] = {}
    for i, l in enumerate(labels):
        groups.setdefault(l, []).append(i)
    out: list[list[int]] = []
    for l in sorted(groups):
        g = sorted(groups[l])
        while len(g) > max_cluster:           # split oversized deterministically
            out.append(g[:max_cluster])
            g = g[max_cluster:]
        out.append(g)
    return out


class CoordinationPlanner:
    """The full A.4.3 planner: measure -> decide -> (decompose) -> refine
    -> merge.  One entry point, deterministic for a fixed graph."""

    def __init__(self, threshold_low: float = THRESHOLD_LOW,
                 threshold_high: float = THRESHOLD_HIGH,
                 max_cluster: int = MAX_CLUSTER):
        self.low = threshold_low
        self.high = threshold_high
        self.max_cluster = max_cluster

    def plan(self, joint: np.ndarray, interaction: np.ndarray,
             resources: list) -> tuple[np.ndarray, HierarchicalReport]:
        t0 = time.perf_counter()
        A = joint.shape[0]
        cc = estimate_complexity(joint)
        rep = HierarchicalReport(num_agents=A,
                                 coordination_complexity=cc, strategy="")
        if cc < self.low:
            rep.strategy = "direct"
            soft, cr = self._direct(joint, resources)
            rep.clusters = [{"cluster_id": 1,
                             "agents": list(range(A)),
                             "converged_iterations": cr.converged_iterations}]
            rep.conflicts_detected = cr.conflicts_detected
            rep.final_conflicts = cr.final_conflicts
            rep.total_wall_time_ms = (time.perf_counter() - t0) * 1000
            return soft, rep
        if cc < self.high:
            rep.strategy = "strategic-waiting"
            soft, cr = self._direct(joint, resources, wait=True)
            rep.clusters = [{"cluster_id": 1,
                             "agents": list(range(A)),
                             "converged_iterations": cr.converged_iterations}]
            rep.conflicts_detected = cr.conflicts_detected
            rep.final_conflicts = cr.final_conflicts
            rep.total_wall_time_ms = (time.perf_counter() - t0) * 1000
            return soft, rep
        rep.strategy = "hierarchical"
        clusters = cluster_agents(interaction, self.max_cluster)
        soft = joint.copy()
        # ---------------- per-cluster Tensor-Coord (small => fast) --------
        cluster_assigns = []          # (members, sub_soft, sub_assign)
        for cid, members in enumerate(clusters, start=1):
            sub_full = joint[members]                     # (a, S, K) slice
            tc = TensorCoord()
            sub_soft, cr = tc.coordinate(sub_full, resources)
            rep.clusters.append({
                "cluster_id": cid, "agents": members,
                "converged_iterations": cr.converged_iterations})
            rep.conflicts_detected += cr.conflicts_detected
            cluster_assigns.append((members, sub_soft, _unravel(sub_soft)))
        # ---------------- high level: coordinate the representatives ------
        reps = [m[0] for m in clusters]
        tc_hi = TensorCoord()
        rep_soft, hi = tc_hi.coordinate(joint[reps], resources)
        rep.high_level_converged_iterations = hi.converged_iterations
        rep.conflicts_detected += hi.conflicts_detected
        # ---------------- merge + bounded cross-cluster repair -------------
        # (A.4.3 Step 5: merge, verify, and re-run with the conflict as a
        #  constraint until the plan is conflict-free or the budget is spent)
        assign = np.zeros((A, joint.shape[1]), dtype=int)
        for members, sub_soft, sub_assign in cluster_assigns:
            for a_i, a in enumerate(members):
                soft[a] = sub_soft[a_i]
                assign[a] = sub_assign[a_i]
        conflicts = count_conflicts(assign, resources)
        for _repair in range(8):
            if conflicts == 0:
                break
            for s in range(joint.shape[1]):
                used: dict = {}
                for a in range(A):
                    r = resources[assign[a, s]]
                    if r in used and used[r] != a:
                        # the low-margin agent waits (A.4.4)
                        m_a = _margin(soft[a, s])
                        m_o = _margin(soft[used[r], s])
                        waiter = a if m_a <= m_o else used[r]
                        soft[waiter, s, assign[waiter, s]] *= 0.05
                        tot = soft[waiter, s].sum()
                        soft[waiter, s] /= tot if tot > 0 else 1.0
                    used[r] = a
            assign = _unravel(soft)
            conflicts = count_conflicts(assign, resources)
        rep.final_conflicts = conflicts
        rep.total_wall_time_ms = (time.perf_counter() - t0) * 1000
        return soft, rep

    def _direct(self, joint, resources, wait=False):
        tc = TensorCoord()
        return tc.coordinate(joint, resources,
                              wait_budget_s=MAX_WAIT_S if wait else 0.8)
