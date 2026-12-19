"""Acceptance tests — Countermeasure 3: hierarchical Tensor-Coord
(Appendix A.4.7) + the 4-tensor attention planner."""
import numpy as np
import pytest

from nlcl.tensor_mind import (cp_als, randomized_rank, estimate_complexity,
                             cluster_agents, CoordinationPlanner,
                             FourTensorPlanner, AgentFactory, TensorCoord,
                             count_conflicts)


def test_complexity_estimator():
    """A.4.7: the randomized rank estimate within 10% of the exact 90%-energy
    SVD rank on a realistic (low-rank + noise) joint plan tensor."""
    rng = np.random.default_rng(11)
    A0, B0, C0 = (rng.normal(0, 1, (12, 3)), rng.normal(0, 1, (6, 3)),
                  rng.normal(0, 1, (5, 3)))
    X = np.einsum("ar,sr,kr->ask", A0, B0, C0) + 0.02 * rng.random((12, 6, 5))
    est = randomized_rank(X, budget=6)
    s = np.linalg.svd(X.reshape(12, -1), compute_uv=False)
    exact = int(np.searchsorted(np.cumsum(s) / s.sum(), 0.90) + 1)
    assert abs(est - exact) <= max(1, int(0.1 * exact))
    assert estimate_complexity(X) == pytest.approx(est / 12, abs=1e-9)


def test_decomposition_correctness():
    """A.4.7: clusters partition the agent set without overlap."""
    rng = np.random.default_rng(3)
    inter = (rng.random((12, 12)) > 0.6).astype(float)
    inter = ((inter + inter.T) > 0).astype(float)
    clusters = cluster_agents(inter, max_cluster=4)
    flat = [a for c in clusters for a in c]
    assert sorted(flat) == list(range(12))          # partition, no overlap
    assert all(len(c) <= 4 for c in clusters)       # the <=4 agents rule
    assert len(clusters) >= 2                       # it actually decomposed


def _feasible_case(seed=7, agents=8, steps=5, resources=10):
    rng = np.random.default_rng(seed)
    joint = rng.random((agents, steps, resources))
    joint /= joint.sum(axis=2, keepdims=True)
    inter = (rng.random((agents, agents)) > 0.55).astype(float)
    inter = ((inter + inter.T) > 0).astype(float)
    res = [f"res{i}" for i in range(resources)]
    return joint, inter, res


def test_cluster_convergence_and_merge_no_conflicts():
    """A.4.7: every cluster converges in <= 6 iterations and the merged
    plan has zero conflicts (feasible case: resources >= agents)."""
    joint, inter, res = _feasible_case()
    soft, rep = CoordinationPlanner().plan(joint, inter, res)
    assert rep.strategy == "hierarchical"           # CC is high enough here
    for c in rep.clusters:
        assert c["converged_iterations"] <= 6
    assert rep.final_conflicts == 0


def test_strategic_waiting_bound():
    """A.4.7: no agent waits > 3 seconds — the refinement wall time is
    bounded by MAX_WAIT_S (checked via the reported wall time and the
    constant the loop enforces)."""
    from nlcl.tensor_mind.tensor_coord import MAX_WAIT_S
    assert MAX_WAIT_S == 3.0
    joint, inter, res = _feasible_case()
    tc = TensorCoord()
    _, rep = tc.coordinate(joint, res, wait_budget_s=MAX_WAIT_S)
    assert rep.wall_time_ms <= MAX_WAIT_S * 1000 + 500     # budget + epsilon


def test_cp_als_exact_rank():
    """The CP decomposition is a real ALS: an exact rank-2 tensor is
    reconstructed with < 1% relative error."""
    rng = np.random.default_rng(0)
    A0, B0, C0 = (rng.random((6, 2)), rng.random((5, 2)), rng.random((4, 2)))
    X = np.einsum("ar,sr,kr->ask", A0, B0, C0)
    _, _, _, err = cp_als(X, 2, iters=60)
    assert err < 0.01


def test_four_tensor_attention():
    """4-tensor attention: shapes, softmax normalisation, determinism."""
    planner = FourTensorPlanner(seed=5)
    steps = ["capture traffic", "diff actions", "infer protocol",
             "scaffold driver", "validate"]
    plan = planner.plan("build the sensor driver", steps,
                        agents=["capture", "synthesis", "verify"])
    assert plan.attention_shape == (3, 5, 4, 3)
    assert len(plan.steps) == 5
    assert all(0 < c <= 1 for c in plan.confidences)
    assert abs(sum(plan.confidences) - 1.0) < 1e-6     # softmax over P
    plan2 = FourTensorPlanner(seed=5).plan("build the sensor driver", steps,
                                           agents=["capture", "synthesis",
                                                   "verify"])
    assert plan.steps == plan2.steps                    # deterministic


@pytest.mark.parametrize("domain", ["usb", "power", "math"])
def test_agent_factory_zero_conflicts(domain):
    """The factory's coordinated joint plan is conflict-free."""
    rep = AgentFactory().spawn("test the swarm", domain=domain)
    assert rep.coordination["final_conflicts"] == 0
    assert rep.coordination["strategy"] in ("direct", "strategic-waiting",
                                           "hierarchical")


def test_direct_path_small_problems():
    """A.4.8: small problems (4 agents, rank-1 coupling, low complexity)
    skip decomposition and run Tensor-Coord directly."""
    rng = np.random.default_rng(1)
    a, b, c = rng.random((4, 1)), rng.random((4, 1)), rng.random((6, 1))
    joint = np.einsum("ar,sr,kr->ask", a, b, c)
    joint = np.clip(joint, 0.01, None)
    joint /= joint.sum(axis=2, keepdims=True)
    inter = np.zeros((4, 4))                     # no interaction edges
    res = [f"r{i}" for i in range(6)]
    soft, rep = CoordinationPlanner().plan(joint, inter, res)
    assert rep.strategy == "direct"
    assert rep.clusters[0]["converged_iterations"] <= 6
    assert rep.final_conflicts == 0
