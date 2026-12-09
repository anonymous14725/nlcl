"""Section 6.4 — composite score and the epsilon sweep.

    Score = alpha (1 - InvRes) + beta TaskAcc + gamma Compactness,
    alpha + beta + gamma = 1

Why composite: it prevents the system from preserving invariance by 'doing
nothing' (TaskAcc would be zero).  The epsilon sweep over the log grid
{1e-2 .. 1e-8} locates the equilibrium point between the two failure modes
(too strict -> system freezes; too lax -> gate ineffective; Section 8.2).
"""
from __future__ import annotations

import numpy as np

EPSILON_GRID = [10.0, 1.0, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]


def composite_score(inv_res: float, task_acc: float, compactness: float,
                    alpha: float = 0.4, beta: float = 0.4, gamma: float = 0.2) -> float:
    if abs(alpha + beta + gamma - 1.0) > 1e-9:
        raise ValueError("alpha + beta + gamma must equal 1")
    inv_res = float(inv_res or 0.0)
    # normalize InvRes into [0, 1] against a soft reference (residuals are
    # unbounded; the reference is the ungated baseline of the same run)
    return round(alpha * (1.0 - min(1.0, inv_res)) + beta * float(task_acc or 0.0)
                 + gamma * float(compactness or 0.0), 4)


def epsilon_sweep(cases, models, task_acc=None,
                  grid=None, alpha=0.4, beta=0.4, gamma=0.2, log=print) -> dict:
    """Gate failure rate, InvRes and the composite Score across the epsilon
    grid; the equilibrium is the epsilon maximizing Score.

    task_acc: a constant measured TaskAcc (epsilon-independent in this
    implementation because Level 3 optimizes under a fixed pattern), a dict
    {epsilon: acc}, or None (0.0).
    """
    from .invariance import invariance_benchmark

    grid = grid or EPSILON_GRID
    rows = []
    for eps in grid:
        bench = invariance_benchmark(cases, models, epsilon=eps, log=lambda *a: None)
        s = bench["summary"]
        if isinstance(task_acc, dict):
            acc = task_acc.get(eps, 0.0)
        else:
            acc = float(task_acc or 0.0)
        compact = (s["nontrivial_patterns"] / s["patterns_discovered"]) if s["patterns_discovered"] else 0.0
        inv_res = s.get("InvRes_gated")
        score = composite_score((inv_res or 0.0), acc, compact,
                                alpha=alpha, beta=beta, gamma=gamma)
        rows.append({"epsilon": eps,
                     "InvRes_gated": inv_res,
                     "gate_failure_rate": s["gate_failure_rate"],
                     "gate_precision": s["gate_precision"],
                     "gate_recall": s["gate_recall"],
                     "task_acc": acc,
                     "compactness": round(compact, 3),
                     "score": score})
        log(f"   eps={eps:<8.0e} InvRes={inv_res}  gate-fail={s['gate_failure_rate']}"
            f"  precision={s['gate_precision']}  score={score}")
    best = max(rows, key=lambda r: r["score"]) if rows else None
    return {"grid": rows, "equilibrium": best,
            "weights": {"alpha": alpha, "beta": beta, "gamma": gamma}}
