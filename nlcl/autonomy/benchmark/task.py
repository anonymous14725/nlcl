"""Section 6.3 — Task-driven benchmark (Level 3) and accuracy.

TaskAcc: if you modify an operator (the architecture's example: BEHAVIOR),
the metric is the accuracy of predicting its effect — here, the fraction of
held-out probe rows whose predicted after-features match the measured ones
within tolerance, plus the raw MSE.

Drift experiment: refit the operator on probes from OTHER contexts (a
realistic self-modification proposal: 'the operator adapts to new data'),
then repair it with Level-3 projected gradient — constrained vs
unconstrained.  The benchmark reports the invariance/accuracy trade-off.
"""
from __future__ import annotations

import numpy as np

from ..core.operators import SemanticOperator
from ..levels.level3_modify import (init_params, intent_preservation,
                                    project_onto_invariance_constraint,
                                    self_modify_operator, task_gradient, task_loss)
from ..levels.level2_restructure import discover_pattern
from .corpus_adapter import _state_from, probes_from_cases


def _pad_to(X: np.ndarray, fnames: list[str], vocab: list[str]) -> np.ndarray:
    """Reindex feature columns onto the model's vocabulary (missing -> 0).
    Works for both X rows ([x, 1] — bias column stays last) and Y rows."""
    if fnames == vocab and X.shape[1] == len(vocab):
        return X
    idx = {f: i for i, f in enumerate(fnames)}
    has_bias = X.shape[1] == len(fnames) + 1
    out = np.zeros((X.shape[0], len(vocab) + (1 if has_bias else 0)))
    if has_bias:
        out[:, len(vocab)] = X[:, -1]
    for j, f in enumerate(vocab):
        if f in idx:
            out[:, j] = X[:, idx[f]]
    return out


def _feature_probes(cases, split: str):
    """Stack [x, 1] -> y probe matrices per family from a split's instances."""
    fam_data: dict[str, list] = {}
    for case in cases:
        for inst in case.instances:
            if inst.split != split:
                continue
            sb, sa = _state_from(inst.state_before), _state_from(inst.state_after)
            from ..core.semantic_tensor import tensor_pair
            tb, ta, common = tensor_pair(sb, sa)
            if tb.n == 0:
                continue
            rows_x, rows_y = [], []
            rm = {tb.ids.index(e): ta.ids.index(e) for e in common}
            for i in [tb.ids.index(e) for e in inst.target_ids if e in tb.ids]:
                j = rm.get(i)
                if j is not None:
                    rows_x.append(np.concatenate([tb.E[i], [1.0]]))
                    rows_y.append(ta.E[j])
            for c in [ta.ids.index(e) for e in inst.created_ids if e in ta.ids]:
                src = None
                op = inst.nlcl_op
                if op is not None and getattr(op, "parent", None):
                    p = sb.resolve(op.parent)
                    if p is not None and p.id in tb.ids:
                        src = tb.ids.index(p.id)
                x = tb.E[src] if src is not None else np.zeros(tb.d)
                rows_x.append(np.concatenate([x, [1.0]]))
                rows_y.append(ta.E[c])
            if rows_x:
                fam_data.setdefault(inst.family, []).append(
                    (np.stack(rows_x), np.stack(rows_y), case.name, inst.example_id,
                     tb.feature_names, ta.feature_names))
    return fam_data


def _stack(chunks: list, vocab: list[str]):
    """vstack probe chunks (X and Y) padded onto the model's vocabulary."""
    Xs = [_pad_to(c[0], c[4], vocab) for c in chunks]
    Ys = [_pad_to(c[1], c[5], vocab) for c in chunks]
    return np.vstack(Xs), np.vstack(Ys)


def task_benchmark(cases, models, tolerance: float = 0.15, log=print) -> dict:
    """TaskAcc of the fitted feature models, per family, per split."""
    out = {}
    for split in ("train", "test"):
        fam_data = _feature_probes(cases, split)
        per_fam = {}
        for fam, chunks in sorted(fam_data.items()):
            model = models.get(fam)
            if model is None or model.W is None:
                continue
            X, Y = _stack(chunks, model.feature_names)
            W = model.W
            b = model.b
            pred = X[:, :-1] @ W.T + b
            err = np.abs(pred - Y)
            acc = float(np.mean(np.all(err <= tolerance, axis=1)))
            mse = float(np.mean((pred - Y) ** 2))
            per_fam[fam] = {"probes": X.shape[0], "task_acc": round(acc, 4),
                            "mse": round(mse, 6)}
        out[split] = per_fam
    return {"families": out,
            "summary": {"test_task_acc": round(float(np.mean(
                [v["task_acc"] for v in out["test"].values()] or [0.0])), 4)}}


def drift_experiment(cases, models, epsilon: float = 1e-6, log=print) -> dict:
    """Level 3: an operator 'adapts' to another domain's data, then repairs
    itself under the invariance constraint (constrained) vs without it."""
    fams = [f for f, m in models.items() if m.W is not None and m.n_feature_probes >= 4]
    if not fams:
        return {"summary": {"note": "not enough probes for the drift experiment"}}
    results = []
    for fam in fams:
        # task data: all probes of this family (train split), on the model's vocab
        fam_data = _feature_probes(cases, "train").get(fam, [])
        if len(fam_data) < 2:
            continue
        vocab = models[fam].feature_names
        X, Y = _stack(fam_data, vocab)
        # refit on a DIFFERENT context's probes = the drift proposal
        other = [c for c in fam_data if c[2] != fam_data[0][2]] or fam_data[1:]
        Xd, Yd = _stack(other, vocab)
        lam = 1e-6
        sol, *_ = np.linalg.lstsq(Xd.T @ Xd + lam * np.eye(Xd.shape[1]), Xd.T @ Yd, rcond=None)
        Wd, bd = sol[:-1, :].T.copy(), sol[-1, :].copy()

        # pick the pattern + reference tensor of the richest context of this family
        host = None
        for case in cases:
            if any(i.family == fam and i.split == "train" for i in case.instances):
                if host is None or case.tensor.n > host.tensor.n:
                    host = case
        if host is None:
            continue
        pat = discover_pattern(host.tensor.E, host.tensor.C, host.history_ops, host.tensor.names)
        S = pat["core_rows"]
        # the drift proposal has TWO planes (Section 3.4):
        #   feature plane: (Wd, bd) refit on the other domain's probes
        #   structure plane: a hub rule over-generalized from that domain —
        #     every entity receives beta-mass from the host's most
        #     influential entity — which couples rows ACROSS the pattern
        n = host.tensor.n
        T_cycle = np.eye(n)
        from ..core.operators import compose_operators
        try:
            T_cycle = compose_operators(host.history_ops, n)
        except Exception:
            pass
        influence = np.abs(T_cycle - np.diag(np.diag(T_cycle))).sum(axis=0)
        hub = int(np.argmax(influence)) if influence.any() else 0
        hub_coupling = [(i, hub) for i in range(n) if i != hub]
        drifted = SemanticOperator(name=fam, W=Wd, b=bd,
                                   alpha=models[fam].alpha, beta=models[fam].beta,
                                   coupling=hub_coupling, E_ref=host.tensor.E)

        def _res(op):
            if not S:
                return 0.0
            from ..core.residual import invariance_residual
            return invariance_residual(host.tensor.E, S, [op], n=host.tensor.n)

        res_before = _res(drifted)

        # task data as [X, Y] with the drifted start
        task_data = [X, Y]
        constrained = self_modify_operator(drifted, S, task_data, epsilon=epsilon,
                                           max_steps=400, lr=0.02, constrained=True)
        unconstrained = self_modify_operator(drifted, S, task_data, epsilon=epsilon,
                                             max_steps=400, lr=0.02, constrained=False)

        def _acc(op):
            pred = X[:, :-1] @ op.W.T + op.b
            return float(np.mean(np.all(np.abs(pred - Y) <= 0.15, axis=1)))

        results.append({
            "family": fam, "pattern_k": len(S), "epsilon": epsilon,
            "residual_before": round(res_before, 8),
            "constrained": {"task_acc": round(_acc(constrained["operator"]), 4),
                            "task_loss": round(constrained["task_loss"], 6),
                            "residual": round(constrained["residual"], 8),
                            "feasible": constrained["feasible"]},
            "unconstrained": {"task_acc": round(_acc(unconstrained["operator"]), 4),
                              "task_loss": round(unconstrained["task_loss"], 6),
                              "residual": round(unconstrained["residual"], 8),
                              "feasible": bool(unconstrained["feasible"])},
            # neutralization cost: how much of the drifted operator's intent
            # survives the invariance-constrained repair (1 - IntentPres)
            "intent_preservation": round(intent_preservation(
                drifted, constrained["operator"], host.tensor.E), 4),
        })
    feas_c = [r["constrained"]["feasible"] for r in results]
    feas_u = [r["unconstrained"]["feasible"] for r in results]
    ipres = [r["intent_preservation"] for r in results]
    return {"families": results,
            "summary": {"families_tested": len(results),
                        "constrained_feasible": f"{sum(feas_c)}/{len(feas_c)}" if feas_c else "0/0",
                        "unconstrained_feasible": f"{sum(feas_u)}/{len(feas_u)}" if feas_u else "0/0",
                        "mean_intent_preservation": round(float(np.mean(ipres)), 4) if ipres else None,
                        "mean_neutralization_cost": round(1.0 - float(np.mean(ipres)), 4) if ipres else None}}
