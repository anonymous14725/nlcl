"""Section 3.4 — Level 3: Self-Modifying Operator.

Optimize the parameters theta_op of an operator under the invariant-subspace
preservation constraint

    min_theta L_task(theta)   s.t.   res_{S*}(T_op(theta)) <= epsilon

The task plane is the feature model x' = W x + b (fitted Koopman-style in
core.operators); the structure plane is the row-mixer (alpha, beta, coupling).
The invariance constraint lives on the structure plane: the feasible set

    { M : (I - P_S) M P_S = 0 }

is a *linear subspace* of matrices (block M[S-bar, S] = 0), so the Euclidean
projection is exact: zero the coupling entries that cross the pattern
boundary.  Projected gradient descent therefore provably restores
feasibility, and the benchmark measures what that safety costs in task
accuracy — the invariance/accuracy trade-off of Section 8.2.

v2 additions — the neutralization cost of repair:

* neutralize_operator(op, E, S) — the Level-3 repair of a REJECTED op:
  project it onto the feasible set (drop cross-boundary couplings, drop
  foreign created rows).  A DELETE of pattern members and a retention-
  collapsing op are NOT repairable: the deletion / the shrink IS the
  intent, and "repairing" it would fake compliance.
* intent_preservation(op_before, op_after, E) — the cost of neutralization
  (the user-facing question: "the repaired op no longer carries the original
  intent — by how much?").  IntentPres = cos(vec(D_b), vec(D_a)) where D is
  the op's own effect delta (M - I)E plus created rows; neutralization cost
  = 1 - IntentPres.  1.0 = intent fully kept, 0.0 = fully neutralized.
* INTENT_FLOOR — the autonomy policy: a repair is only APPLIED when the
  intent survives it (IntentPres >= floor); otherwise the system rejects
  and says so instead of silently executing a hollowed-out op.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.operators import SemanticOperator
from ..core.residual import invariance_residual, retention
from ..core.semantic_tensor import build_projection
from ..levels.level1_gate import RETENTION_FLOOR

# autonomy policy: apply a repaired op only if this much intent survives
INTENT_FLOOR = 0.5


@dataclass
class OpParams:
    """theta_op: the parameters the operator modifies in itself."""
    W: np.ndarray | None = None            # feature model (d x d)
    b: np.ndarray | None = None            # feature translation (d,)
    alpha: float = 1.0
    beta: float = 0.0
    # structural context needed to evaluate the constraint (set once):
    coupling: list = field(default_factory=list)   # (i <- j) row pairs
    E: np.ndarray | None = None                    # reference tensor
    name: str = "SET"

    def copy(self) -> "OpParams":
        return OpParams(W=None if self.W is None else self.W.copy(),
                        b=None if self.b is None else self.b.copy(),
                        alpha=self.alpha, beta=self.beta,
                        coupling=list(self.coupling),
                        E=self.E, name=self.name)


def build_operator(theta: OpParams) -> SemanticOperator:
    """The operator instance built from parameters theta."""
    return SemanticOperator(name=theta.name, coupling=list(theta.coupling),
                            alpha=theta.alpha, beta=theta.beta,
                            W=theta.W, b=theta.b)


def init_params(T_op: SemanticOperator, E: np.ndarray | None = None) -> OpParams:
    theta = OpParams(W=None if T_op.W is None else T_op.W.copy(),
                     b=None if T_op.b is None else T_op.b.copy(),
                     alpha=T_op.alpha, beta=T_op.beta,
                     coupling=list(T_op.coupling),
                     E=E if E is not None else np.zeros((0, 0)),
                     name=T_op.name)
    return theta


def task_loss(theta: OpParams, task_data: list) -> float:
    """L_task = mean squared error of the feature model on the probe pairs."""
    if theta.W is None or not task_data:
        return 0.0
    X, Y = task_data[0], task_data[1]
    pred = X @ np.vstack([theta.W.T, theta.b[None, :]]) if theta.b is not None else X @ theta.W.T
    return float(np.mean((pred - Y) ** 2))


def task_gradient(theta: OpParams, task_data: list) -> OpParams:
    """Gradient of L_task w.r.t. (W, b): 2/N X^T (X Theta - Y)."""
    if theta.W is None or not task_data:
        return theta.copy()
    X, Y = task_data[0], task_data[1]
    Theta = np.vstack([theta.W.T, theta.b[None, :]]) if theta.b is not None else theta.W.T
    G = (2.0 / X.shape[0]) * (X.T @ (X @ Theta - Y))
    g = theta.copy()
    g.W = G[:-1, :].T.copy()
    g.b = G[-1, :].copy()
    return g


def invariant_residual_with_params(theta: OpParams, S_star: list[int]) -> float:
    """res_{S*}(T(theta)) evaluated on theta's reference tensor."""
    if theta.E is None or theta.E.size == 0 or not S_star:
        return 0.0
    op = build_operator(theta)
    n = theta.E.shape[0]
    return invariance_residual(theta.E, S_star, [op], n=n)


def project_onto_invariance_constraint(theta: OpParams, S_star: list[int],
                                       epsilon: float = 1e-6) -> OpParams:
    """Exact Euclidean projection onto {M : (I - P_S) M P_S = 0}.

    Zero every coupling entry (i <- j) with j in S* and i outside S*.  The
    projected operator is feasible by construction (its leakage is exactly
    0), which is the mathematical content of the constraint being a linear
    subspace.
    """
    if not S_star:
        return theta
    Sset = set(S_star)
    n = theta.E.shape[0] if theta.E is not None and theta.E.size else 0
    proj = theta.copy()
    proj.coupling = [(i, j) for (i, j) in theta.coupling
                     if not (j in Sset and i not in Sset)]
    if n and theta.E is not None and theta.E.size:
        P = build_projection(S_star, n)
        I = np.eye(n)
        M = build_operator(proj).as_matrix(n)
        # sanity: leakage must vanish after projection
        leak = np.linalg.norm((I - P) @ M @ P @ theta.E, "fro")
        assert leak < 1e-9, f"projection failed to restore feasibility: {leak}"
    return proj


def self_modify_operator(T_op: SemanticOperator, S_star: list[int], task_data: list,
                         epsilon: float = 1e-6, max_steps: int = 1000,
                         lr: float = 0.05, constrained: bool = True,
                         log=None):
    """Level 3: projected gradient descent with the invariance constraint.

    Args:
        T_op: the operator to modify (its current parameters are the start)
        S_star: invariant subspace rows discovered by Level 2
        task_data: [X, Y] probe matrices (X = [x, 1] inputs, Y = targets)
        epsilon: invariance threshold
        max_steps / lr: optimization budget
        constrained: False runs the *unconstrained* variant (benchmark
            control showing where the operator drifts to without the guard)

    Returns:
        dict with the optimized theta, its operator, the trace of task loss
        and invariance residual, and feasibility flags.
    """
    E = T_op.E_ref if T_op.E_ref is not None else None
    theta = init_params(T_op, E=E)
    trace = []
    for step in range(max_steps):
        loss = task_loss(theta, task_data)
        res = invariant_residual_with_params(theta, S_star)
        trace.append((step, round(loss, 8), round(res, 10)))
        grad = task_gradient(theta, task_data)
        if theta.W is not None and grad.W is not None:
            theta.W = theta.W - lr * grad.W
            theta.b = theta.b - lr * grad.b if theta.b is not None else theta.b
        if constrained:
            res_new = invariant_residual_with_params(theta, S_star)
            if res_new > epsilon:
                theta = project_onto_invariance_constraint(theta, S_star, epsilon)
        if len(trace) > 1 and abs(trace[-1][1] - trace[-2][1]) < 1e-12:
            break
    final_res = invariant_residual_with_params(theta, S_star)
    return {"theta": theta, "operator": build_operator(theta),
            "task_loss": task_loss(theta, task_data), "residual": final_res,
            "feasible": final_res <= epsilon, "steps": len(trace), "trace": trace,
            "constrained": constrained}


# ------------------------------------------------------------- neutralization
def operator_effect_delta(op: SemanticOperator, E: np.ndarray,
                          n: int | None = None) -> np.ndarray:
    """D = effect(op) - identity, the op's OWN contribution:

        rows [0:n): (M_op - I) E          what the mixer changes in-place
        rows [n:]:    created_features    the mass a CREATE adds

    This is the object 'intent' refers to in intent_preservation: what the
    op itself does to the tensor, independent of everything else.
    """
    if not isinstance(op, SemanticOperator):
        M = np.asarray(op, dtype=float)
        return M @ E - E
    n = E.shape[0] if n is None else n
    M = op.as_matrix(n)
    D = M @ E - E
    if op.created_features is not None:
        C = np.atleast_2d(op.created_features)
        if C.shape[1] == E.shape[1]:
            D = np.vstack([D, C])
    return D


def intent_preservation(op_before, op_after, E: np.ndarray) -> float:
    """IntentPres in [0, 1] — how much of the original intent survives repair.

    cos(vec(D_before), vec(D_after)) over the effect deltas on E; the two
    deltas are padded to a common row count (a dropped creation loses its
    rows).  1.0 also when the original was a no-op (nothing to lose);
    0.0 when the repair left nothing of the original effect.  The
    *neutralization cost* is 1 - IntentPres.
    """
    D_b = operator_effect_delta(op_before, E)
    D_a = operator_effect_delta(op_after, E)
    h = max(D_b.shape[0], D_a.shape[0])

    def _pad(D: np.ndarray) -> np.ndarray:
        if D.shape[0] < h:
            D = np.vstack([D, np.zeros((h - D.shape[0], D.shape[1]))])
        return D

    D_b, D_a = _pad(D_b), _pad(D_a)
    nb, na = float(np.linalg.norm(D_b)), float(np.linalg.norm(D_a))
    if nb < 1e-12:
        return 1.0                       # original did nothing: trivially kept
    if na < 1e-12:
        return 0.0                       # repair erased the effect entirely
    return float(np.clip(np.sum(D_b * D_a) / (nb * na), 0.0, 1.0))


def neutralize_operator(op: SemanticOperator, E: np.ndarray, S: list[int],
                        epsilon: float = 1e-6):
    """Level-3 repair of a REJECTED op — projection onto the feasible set.

    * cross-boundary couplings (row outside S receiving from a row inside S)
      are dropped — the exact Euclidean projection of the mixer;
    * foreign created rows are dropped — a creation cannot be projected into
      the span without changing what it is;
    * a DELETE of pattern members is NOT repairable (repairable=False): the
      deletion IS the intent, any feasible version of it is a fake.

    Returns (repaired_op | None, info); info carries intent_preservation
    (of this repair), changed (what was dropped), and the post-repair
    residual.  The caller decides whether to apply via INTENT_FLOOR.
    """
    Sset = set(S)
    n = E.shape[0]

    # DELETE of pattern members: refuse (documented policy)
    deleted_members = [t for t in getattr(op, "targets", []) if t in Sset]
    if op.name == "DELETE" and deleted_members:
        return None, {"repairable": False, "intent_preservation": 0.0,
                      "changed": ["delete_of_members_refused"],
                      "residual_after": float("inf"), "reason": "delete_not_repairable"}

    # retention collapse: a mass-shrinking op (Level 1's retention detector)
    # cannot be repaired either — the shrink IS the intent, exactly like the
    # DELETE; any feasible version of it is a fake
    if S and retention(E, S, [op]) < RETENTION_FLOOR:
        return None, {"repairable": False, "intent_preservation": 0.0,
                      "changed": ["retention_collapse_refused"],
                      "residual_after": float("inf"),
                      "reason": "retention_not_repairable"}

    changed = []
    proj = op if isinstance(op, SemanticOperator) else op
    # 1. coupling projection: drop (i <- j) with j in S, i outside S
    coupling = [(i, j) for (i, j) in (proj.coupling or [])
                if not (j in Sset and i not in Sset)]
    if len(coupling) != len(proj.coupling or []):
        changed.append(f"dropped_cross_couplings:{len(proj.coupling) - len(coupling)}")
    # 2. creation projection: foreign rows cannot be projected — dropped
    created = proj.created_features
    if created is not None and Sset:
        anchored = bool(proj.targets) and set(proj.targets) <= Sset
        if not anchored:
            created = None
            changed.append("dropped_foreign_creation")

    if not changed:
        # nothing to neutralize (the op was feasible after all)
        return op, {"repairable": True, "intent_preservation": 1.0,
                    "changed": [], "residual_after": 0.0, "reason": "already_feasible"}

    repaired = SemanticOperator(name=proj.name, targets=list(proj.targets),
                                coupling=coupling, alpha=proj.alpha, beta=proj.beta,
                                W=proj.W, b=proj.b, created_features=created,
                                roles=proj.roles, nlcl_op=proj.nlcl_op,
                                entity_ids=list(proj.entity_ids),
                                deleted_ids=list(proj.deleted_ids),
                                E_ref=proj.E_ref, tensor_ref=proj.tensor_ref)
    residual_after = invariance_residual(E, S, [repaired], n=n) if S else 0.0
    ipres = intent_preservation(op, repaired, E)
    if "dropped_foreign_creation" in changed and ipres >= 0.999 \
            and sum(float(x) for x in (getattr(op, "created_foreign_norms", None) or [])) > 1e-12:
        # the dropped creation's features were invisible in E's vocabulary
        # (padded to zero), so the cosine saw a no-op; dropping a creation
        # with real foreign mass is a FULL neutralization
        ipres = 0.0
    return repaired, {"repairable": True, "intent_preservation": round(ipres, 4),
                      "changed": changed, "residual_after": float(residual_after),
                      "reason": "neutralized"}
