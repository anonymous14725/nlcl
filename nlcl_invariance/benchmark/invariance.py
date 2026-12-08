"""Section 6.1 — Invariance benchmark (Levels 1 and 2).

Main metric  InvRes   mean invariance residual over discovered subspaces,
                      measured along the op trajectory each corpus example
                      applies — once ungated (baseline: only the current
                      unit-suite gate, i.e. everything applies) and once with
                      the Level-1 gate active.
Second       gate failure rate = rejections / op applications.
Extra        gate precision/recall against ground truth measured by dry-run:
             did the op really change the pattern's structure (member deleted,
             cross-boundary link touched, member parent moved outside)?

v2: the gate decision is three-state (accepted/rejected/blocked) and already
includes the retention detector, so gate_precision/recall are the *combined*
numbers; the leakage-only view is kept as `gate_precision_leakage` for
transparency.  Type-blocked ops are excluded from the confusion (they are a
syntactic verdict, not an invariance one) and reported separately.
"""
from __future__ import annotations

import numpy as np

from ..core.operators import SemanticOperator
from ..core.semantic_tensor import from_state
from ..guardrail.syntactic_guard import SyntacticGuardrail
from ..levels.level1_gate import self_maintaining_gate
from ..levels.level2_restructure import discover_pattern
from .corpus_adapter import _state_from


def structural_break(state_before, state_after, pattern_ids: list[str]) -> bool:
    """Ground truth: does the applied op CHANGE the pattern's structure?

    A break is a *change* caused by the op, not a pre-existing condition:
    a member was deleted; a link crossing the pattern boundary was added or
    removed; a member's parent moved across the boundary.  Property
    rewrites, member-internal links and untouched foreign parents are NOT
    breaks — exactly the operations the architecture calls closed.
    """
    S = set(pattern_ids)
    for eid in S:
        if eid not in state_after.entities:
            return True                                    # member deleted

    def _cross(state) -> set:
        out = set()
        for l in state.links.values():
            if l.src in S and l.dst not in S:
                out.add((l.src, l.dst))
            if l.dst in S and l.src not in S:
                out.add((l.dst, l.src))
        return out

    if _cross(state_after) != _cross(state_before):
        return True                                        # boundary link changed

    for eid in S:
        a = state_after.entities.get(eid)
        b = state_before.entities.get(eid)
        if a is None:
            continue
        pb = b.parent if b is not None else None
        if a.parent != pb and a.parent is not None and a.parent not in S \
                and a.parent in state_after.entities:
            return True                                    # parent moved outside
    return False


def invariance_benchmark(cases, models, epsilon: float = 1e-6, log=print) -> dict:
    """Run the Level-1/Level-2 invariance benchmark over all context cases."""
    guard = SyntacticGuardrail()
    rows, per_case = [], []
    inv_res_base_all, inv_res_gated_all = [], []
    for case in cases:
        tensor = case.tensor
        if tensor.n == 0:
            continue
        # ---- Level 2: discover the pattern on the context state
        pat = discover_pattern(tensor.E, tensor.C, case.history_ops, tensor.names)
        core_ids = [tensor.ids[i] for i in pat["core_rows"]]
        core_names = pat["core_entities"]
        S_rows = pat["core_rows"]
        case_rows = {"case": case.name, "entities": tensor.n, "pattern": core_names,
                     "method": pat["method"], "k": pat["k"],
                     "k_over_n": round(pat["k"] / max(1, tensor.n), 3),
                     "residual": round(pat["residual"], 8)}

        # ---- Level 1: gate every example's gold ops against the pattern
        counts = {"ops": 0, "rejected": 0, "blocked_by_type": 0}
        acc = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}       # full gate (leak + retention)
        acc_l = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}     # leakage-only view
        res_base, res_gated = [], []
        for inst in case.instances:
            if not inst.target_ids and not inst.created_ids and inst.family not in ("CONNECT",):
                continue                       # bookkeeping ops (FOCUS/DOMAIN)
            sb = _state_from(inst.state_before)
            tb = from_state(sb)
            if tb.n == 0:
                continue
            op = inst.operator(models, tb)
            S_here = [i for i, e in enumerate(tb.ids) if e in set(core_ids)]
            counts["ops"] += 1
            accepted, info = self_maintaining_gate(tb.E, S_here, [op], guard, epsilon)
            decision = info.get("decision", "accepted" if accepted else "rejected")
            blocked = decision == "blocked"
            if blocked:
                # type-level verdict: not applied, no invariance scoring
                counts["blocked_by_type"] += 1
                rows.append({"case": case.name, "example": inst.example_id, "split": inst.split,
                             "family": inst.family, "accepted": False, "blocked": True,
                             "decision": decision, "residual": 0.0, "retention": 1.0,
                             "creation_leakage": 0.0, "ground_truth_break": None})
                res_gated.append(0.0)
                continue
            sa = _state_from(inst.state_after)
            sbb = _state_from(inst.state_before)
            truth = structural_break(sbb, sa, core_ids) if core_ids else False
            pred = decision == "rejected"                 # gate decision (incl. retention)
            pred_leak = info["residual"] >= epsilon       # leakage-only view
            for a, p in ((acc, pred), (acc_l, pred_leak)):
                if p and truth:
                    a["tp"] += 1
                elif p and not truth:
                    a["fp"] += 1
                elif (not p) and truth:
                    a["fn"] += 1
                else:
                    a["tn"] += 1
            if pred:
                counts["rejected"] += 1
            res_base.append(info["residual"])               # ungated residual
            # gated run: a rejected op is NOT applied, so its leak never
            # happens — the gated trajectory only carries accepted residuals
            res_gated.append(info["residual"] if accepted else 0.0)
            rows.append({"case": case.name, "example": inst.example_id, "split": inst.split,
                         "family": inst.family, "accepted": accepted, "blocked": False,
                         "decision": decision,
                         "residual": round(info["residual"], 8),
                         "retention": round(info.get("retention", 1.0), 4),
                         "creation_leakage": round(info.get("creation_leakage", 0.0), 8),
                         "ground_truth_break": truth})
        if res_base:
            inv_res_base_all.append(float(np.mean(res_base)))
            inv_res_gated_all.append(float(np.mean(res_gated)))
        case_rows.update(counts)
        case_rows["invres_baseline"] = round(float(np.mean(res_base)), 8) if res_base else None
        case_rows["invres_gated"] = round(float(np.mean(res_gated)), 8) if res_gated else None
        case_rows["gate_precision"] = _pr(acc)[0]
        case_rows["gate_recall"] = _pr(acc)[1]
        case_rows["confusion"] = acc
        case_rows["gate_precision_leakage"] = _pr(acc_l)[0]
        case_rows["gate_recall_leakage"] = _pr(acc_l)[1]
        case_rows["confusion_leakage"] = acc_l
        per_case.append(case_rows)

    n_ops = sum(c["ops"] for c in per_case)
    n_rej = sum(c["rejected"] for c in per_case)
    tot = {"tp": sum(c["confusion"]["tp"] for c in per_case),
           "fp": sum(c["confusion"]["fp"] for c in per_case),
           "fn": sum(c["confusion"]["fn"] for c in per_case),
           "tn": sum(c["confusion"]["tn"] for c in per_case)}
    tot_l = {"tp": sum(c["confusion_leakage"]["tp"] for c in per_case),
             "fp": sum(c["confusion_leakage"]["fp"] for c in per_case),
             "fn": sum(c["confusion_leakage"]["fn"] for c in per_case),
             "tn": sum(c["confusion_leakage"]["tn"] for c in per_case)}
    return {
        "epsilon": epsilon,
        "patterns": per_case,
        "rows": rows,
        "summary": {
            "op_applications": n_ops,
            "gate_failure_rate": round(n_rej / n_ops, 4) if n_ops else 0.0,
            "blocked_by_type_system": sum(c["blocked_by_type"] for c in per_case),
            "InvRes_baseline": round(float(np.mean(inv_res_base_all)), 8) if inv_res_base_all else None,
            "InvRes_gated": round(float(np.mean(inv_res_gated_all)), 8) if inv_res_gated_all else None,
            "gate_precision": _pr(tot)[0], "gate_recall": _pr(tot)[1],
            "confusion": tot,
            "gate_precision_leakage": _pr(tot_l)[0], "gate_recall_leakage": _pr(tot_l)[1],
            "confusion_leakage": tot_l,
            "patterns_discovered": sum(1 for c in per_case if c["pattern"]),
            "nontrivial_patterns": sum(1 for c in per_case if 0 < c["k"] < c["entities"]),
        },
    }


def _pr(acc) -> tuple:
    tp, fp, fn = acc["tp"], acc["fp"], acc["fn"]
    prec = round(tp / (tp + fp), 4) if (tp + fp) else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) else None
    return prec, rec
