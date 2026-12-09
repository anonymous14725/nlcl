"""Section 3.2 — Level 1: Self-Maintaining Gate.

Before any operation is applied, check whether it breaks the current
invariant subspace.  If it does, reject (or escalate to Level 2, which the
benchmark counts separately).  The gate complements NLCL's existing Gated
Self-Repair: instead of only "did the test suite pass", it asks "does the
operation keep the pattern subspace closed".

v2 extensions (measured on the locked corpus, see docs/INVARIANCE.md §E):

* three-state decision — "accepted" | "rejected" | "blocked".  A fully
  type-blocked op is NOT reported as accepted any more: nothing admissible
  exists, so the op is *blocked* (not applied, not an invariance verdict).
* anchored growth (§2.2) — a CREATE whose parent row lies inside S gives
  birth inside the pattern: zero creation leakage by the anchor proof.
* cosine rule for non-anchored CREATE — a creation without an anchored
  parent must be *similar* to the pattern span.  Measured separation on the
  real corpus + sequential scenarios: in-pattern growth cos >= 0.552
  (enemies 0.552, clone 1.000, anchored 0.707) vs foreign creations
  <= 0.290 (python service 0.290, game shop 0.217, other domains 0.0);
  the threshold sits in the empty gap between the two families.
* retention floor — the leakage residual is blind to a DELETE that shrinks
  the pattern from inside, so retention < floor is now part of the gate's
  own reject decision (v1.0 only logged it).
* S_next — the projected subspace after an accepted anchored/similar
  growth, with the growth budget caps k_max / g_max.
"""
from __future__ import annotations

import numpy as np

from ..core.operators import SemanticOperator
from ..core.residual import invariance_residual, retention
from ..core.semantic_tensor import build_projection

# cosine threshold for non-anchored CREATE (measured gap: foreign <= 0.290,
# in-pattern growth >= 0.552 — see module docstring)
CREATE_COSINE_THRESHOLD = 0.45
# measured ceiling of every CROSS-DOMAIN creation on the locked corpus and the
# sequential scenarios (python service 0.290, game shop 0.217, other domains
# 0.0).  The gray zone (0.29, 0.45) is same-domain novelty — a light in a 3d
# scene (0.32), never cross-domain pollution — so a creation that shares the
# pattern's dom:* feature only has to clear the foreign ceiling.
FOREIGN_COSINE_CEILING = 0.29
# retention below this means the pattern's own mass collapsed (DELETE)
RETENTION_FLOOR = 0.95


def _dom_columns(names, d: int) -> list[int]:
    """Indices of the dom:* one-hot columns, when labels align with E."""
    if not names or len(names) != d:
        return []
    return [j for j, f in enumerate(names) if str(f).startswith("dom:")]


def _creation_leakage(op: SemanticOperator, E: np.ndarray, S: list[int],
                      threshold: float = CREATE_COSINE_THRESHOLD) -> float:
    """Mass a CREATE adds outside the span of S.

    Anchor proof: the created entity's parent (the op's target row) is inside
    S, so the child is born inside the pattern — no leakage by §2.2.  A
    non-anchored creation is judged by the cosine rule: similar enough to the
    pattern span (>= threshold) it is in-pattern growth (0), otherwise its
    full mass is foreign (||v||).

    Domain anchor (v2.6): a creation that shares the pattern's dom:* feature
    is same-domain novelty — a light joining a 3d scene, a second cad part.
    The measured gray zone (FOREIGN_COSINE_CEILING, threshold) contains only
    same-domain creations, so those only need to clear the foreign ceiling,
    and their unseen-kind mass (new kind:/p: columns) no longer vetoes:
    novelty inside the pattern's own domain is growth, not pollution.

    Foreign mass (v2): ``created_features`` is padded onto the CURRENT
    tensor's vocabulary, so a creation whose features live entirely OUTSIDE
    that vocabulary pads to the zero vector — norm 0, cosine 0 — and would
    slip through as a no-op.  ``created_foreign_norms`` carries the true
    norm of the dimensions the padding dropped; a creation with more foreign
    than shared mass is foreign regardless of the shared-space cosine (the
    padded cosine overstates similarity by ignoring the dropped dims).
    """
    if op.created_features is None or not S:
        return 0.0                       # nothing created / no pattern to pollute
    targets = set(getattr(op, "targets", None) or [])
    if targets and targets <= set(S):
        return 0.0                       # anchored growth (§2.2)
    V = np.atleast_2d(op.created_features)
    if V.shape[1] != E.shape[1]:
        return float(np.linalg.norm(V, "fro"))
    fnorms = list(op.created_foreign_norms or []) or [0.0] * len(V)
    span = E[list(S)]
    # pattern's domain footprint (dom:* one-hots of the S rows)
    dom_cols = _dom_columns(getattr(op, "feature_names", None), E.shape[1])
    s_doms = {j for j in dom_cols
              if any(abs(E[i, j]) > 1e-12 for i in S)}
    leak = 0.0
    for k, v in enumerate(V):
        nv = float(np.linalg.norm(v))
        foreign = float(fnorms[k]) if k < len(fnorms) else 0.0
        if nv < 1e-12 and foreign < 1e-12:
            continue                     # nothing measurable created
        same_domain = bool(s_doms and dom_cols
                           and any(abs(v[j]) > 1e-12 for j in s_doms))
        eff = FOREIGN_COSINE_CEILING if same_domain else threshold
        c = 0.0
        if nv > 1e-12:
            sims = []
            for x in span:
                nx = np.linalg.norm(x)
                sims.append(float(np.dot(v, x) / (nv * nx)) if nx > 1e-12 else 0.0)
            c = max(sims) if sims else 0.0
        if c < eff or (foreign > nv and not same_domain):
            # foreign creation — its FULL true mass leaks
            leak += float(np.sqrt(nv * nv + foreign * foreign))
    return float(leak)


def _s_next(op: SemanticOperator, S: list[int], E: np.ndarray,
            k_max: int | None = None, g_max: int | None = None) -> list[int]:
    """Projected subspace after an accepted op.

    An accepted creation is in-pattern by construction (anchor proof or
    cosine rule — foreign creations were rejected), so its new rows join
    S_next under the growth budget: at most g_max new rows per cycle and at
    most k_max members overall; beyond the budget the controller must
    re-discover instead of growing.
    """
    S_next = list(S)
    if op.created_features is None or not S:
        return S_next                    # no creation / no pattern yet
    new = list(range(E.shape[0], E.shape[0] + len(np.atleast_2d(op.created_features))))
    if g_max is not None:
        new = new[:g_max]
    if k_max is not None:
        new = new[:max(0, k_max - len(S_next))]
    return S_next + new


def self_maintaining_gate(E: np.ndarray, S: list[int], ops: list,
                          syntactic_guard, epsilon: float = 1e-6,
                          retention_floor: float = RETENTION_FLOOR,
                          create_threshold: float = CREATE_COSINE_THRESHOLD,
                          k_max: int | None = None, g_max: int | None = None):
    """Level 1: Self-Maintaining Gate.

    Args:
        E: semantic tensor, shape (n, d)
        S: candidate invariant subset, list[int]
        ops: list of semantic operators
        syntactic_guard: SyntacticGuardrail instance
        epsilon: invariance threshold
        retention_floor: pattern-mass survival floor (DELETE detector)
        create_threshold: cosine threshold for non-anchored CREATE
        k_max / g_max: growth budget for S_next (pattern size / per-cycle)

    Returns:
        (applied: bool, info: dict).  ``applied`` is True only for
        decision == "accepted"; info["decision"] is one of
        "accepted" | "rejected" | "blocked" and carries the residual, the
        per-op breakdown, retention, creation leakage, the reason and S_next.
    """
    n = E.shape[0]
    # 1. syntactic guardrail: filter inadmissible operators (type check first)
    admissible_ops, blocked_ops = [], []
    for op in ops:
        (admissible_ops if syntactic_guard.permits(op, S) else blocked_ops).append(op)

    if not admissible_ops:
        # nothing admissible: the op is BLOCKED at the type level (not an
        # invariance verdict, and no longer reported as accepted)
        return False, {"decision": "blocked", "residual": 0.0,
                       "reason": "no_admissible_ops",
                       "blocked": [getattr(o, "name", str(o)) for o in blocked_ops],
                       "per_op": {}, "retention": 1.0, "creation_leakage": 0.0,
                       "admissible": 0, "S_next": list(S), "S_next_ids": []}

    # 2. invariance residual over the admissible operators
    residual, per_op = invariance_residual(E, S, admissible_ops, n=n, per_op=True)

    # extension: creation leakage + pattern retention (both reported separately)
    creations = [o for o in admissible_ops if isinstance(o, SemanticOperator)
                 and o.created_features is not None]
    cre = sum(_creation_leakage(o, E, S, threshold=create_threshold) for o in creations)
    ret = retention(E, S, admissible_ops, n=n)

    info = {"residual": float(residual + cre), "leakage_only": float(residual),
            "creation_leakage": float(cre), "retention": float(ret),
            "per_op": per_op,
            "admissible": len(admissible_ops),
            "blocked": [getattr(o, "name", str(o)) for o in blocked_ops]}

    # 3. decision — leakage OR retention collapse rejects the op
    if info["residual"] < epsilon and ret >= retention_floor:
        info["decision"] = "accepted"
        info["reason"] = "invariant"
        # S_next: single-op calls (the universal pattern) grow the pattern on
        # anchored creation; multi-op calls keep S (the caller re-discovers)
        if len(admissible_ops) == 1:
            op = admissible_ops[0]
            info["S_next"] = _s_next(op, S, E, k_max=k_max, g_max=g_max)
            tref = getattr(op, "tensor_ref", None)
            tids = getattr(tref, "ids", None) if tref is not None else None
            info["S_next_ids"] = ([tids[i] for i in info["S_next"]
                                   if tids and 0 <= i < len(tids)]
                                  if tids else [])
        else:
            info["S_next"], info["S_next_ids"] = list(S), []
        return True, info
    info["decision"] = "rejected"
    info["reason"] = ("retention_collapse" if info["residual"] < epsilon
                      else "invariance_violated")
    info["S_next"], info["S_next_ids"] = list(S), []
    return False, info
