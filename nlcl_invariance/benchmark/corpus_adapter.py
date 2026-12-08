"""Benchmark adapter: drives the invariance layer on NLCL's LOCKED corpus.

Internal validity (Section 6.5): the test split stays untouched.  Context
states are built exactly the way the existing bench builds them (Evaluator
with rewrites=[]), operator families are FITTED on train-split probes only,
and every metric is reported per split so nothing can leak.

For every distinct corpus context we produce:

    ContextCase
      state            the persistent IR after the context sentences
      tensor           its SemanticTensor (E, C)
      history_ops      SemanticOperator instances of the context sentences
                      (this sequence is the cycle operator of Level 2)
      instances        per corpus example: gold-line op instances with
                      measured before/after states (probes + gate inputs)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.operators import SemanticOperator, fit_family_models
from ..core.semantic_tensor import from_state, tensor_pair


@dataclass
class OpInstance:
    family: str
    nlcl_op: Any                       # the underlying nlcl.ir.Op
    example_id: str
    split: str                         # train | test
    line: str                          # the gold sentence the op came from
    state_before: Any                  # SystemState snapshot (dict form)
    state_after: Any
    sentence: str = ""                 # the literal NLCL sentence (token-model training)
    target_ids: list[str] = field(default_factory=list)
    partner_ids: list[str] = field(default_factory=list)
    created_ids: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)

    def operator(self, models: dict, tensor: Any) -> SemanticOperator:
        """Matrix form on the *before* tensor, with train-fitted parameters."""
        from ..core.operators import FAMILY_DEFAULTS
        fam = self.family
        model = models.get(fam)
        if model is not None:
            alpha, beta, W, b = model.alpha, model.beta, model.W, model.b
        else:
            d = FAMILY_DEFAULTS.get(fam, {"alpha": 1.0, "beta": 0.0})
            alpha, beta, W, b = d["alpha"], d["beta"], None, None
        ids = tensor.ids
        targets = [ids.index(e) for e in self.target_ids if e in ids]
        if fam == "DELETE" and self.deleted_ids:
            # the cascade: every row the delete ACTUALLY removes (children die
            # with their parent) — the retention floor must see the true
            # member-mass loss, not just the directly named row
            targets = sorted(set(targets) | {ids.index(e) for e in self.deleted_ids
                                             if e in ids})
        coupling = []
        for tgt in self.target_ids:
            if tgt in ids:
                i = ids.index(tgt)
                for p in self.partner_ids:
                    if p in ids and p != tgt:
                        coupling.append((i, ids.index(p)))
        if fam == "CONNECT" and len(self.target_ids) == 2:
            i, j = (ids.index(e) for e in self.target_ids)
            coupling += [(i, j), (j, i)]
        created = None
        foreign_norms = None
        if self.created_ids and self.state_after is not None:
            sa_state = _state_from(self.state_after)
            ta_full = from_state(sa_state)          # full after-vocabulary
            rows_full = [ta_full.ids.index(e) for e in self.created_ids if e in ta_full.ids]
            ta = from_state(sa_state, tensor.feature_names)   # padded onto before-vocab
            rows = [ta.ids.index(e) for e in self.created_ids if e in ta.ids]
            if rows:
                created = ta.E[rows]
                # true mass of the dimensions the padding dropped (per row):
                # a creation entirely outside the tensor's vocabulary pads to
                # zero and would otherwise slip past the leakage check
                known = set(tensor.feature_names)
                foreign_norms = []
                for r in rows_full:
                    fv = {f: v for f, v in zip(ta_full.feature_names, ta_full.E[r])
                          if f not in known and v != 0.0}
                    foreign_norms.append(float(np.sqrt(sum(v * v for v in fv.values()))))
        op = SemanticOperator(name=fam, targets=targets, coupling=coupling,
                              alpha=0.0 if fam == "DELETE" else alpha, beta=beta,
                              W=W, b=b, created_features=created,
                              created_foreign_norms=foreign_norms,
                              feature_names=list(getattr(tensor, "feature_names", None) or []),
                              roles=_op_roles(self.nlcl_op), nlcl_op=self.nlcl_op,
                              entity_ids=list(self.target_ids),
                              deleted_ids=list(self.deleted_ids),
                              E_ref=tensor.E, tensor_ref=tensor)
        return op


def _state_from(x):
    """Instances store plain dicts (SystemState snapshots) or live states."""
    from nlcl.ir import SystemState
    if isinstance(x, SystemState):
        return x
    if isinstance(x, dict):
        return SystemState.from_dict(x)
    return None


def _op_roles(op) -> frozenset:
    from ..guardrail.signatures import op_instance_roles
    return op_instance_roles(op)


# --------------------------------------------------------------------- context cases
@dataclass
class ContextCase:
    name: str
    context_sentences: list[str]
    state: Any = None                   # SystemState after the context
    tensor: Any = None                  # SemanticTensor
    history_ops: list = field(default_factory=list)     # SemanticOperator (context seq)
    instances: list = field(default_factory=list)       # OpInstance (train+test)
    def pattern_rows_of(self, ids: list[str]) -> list[int]:
        return [i for i, e in enumerate(self.tensor.ids) if e in set(ids)]


def _state_actions_only(ops):
    from nlcl.ir import STATE_ACTIONS
    return [o for o in ops if o.action in STATE_ACTIONS]


def _resolve_target(state, op) -> list[str]:
    """Entity ids an op rewrites, resolved on the before-state (mirrors the
    interpreter's own resolution rules)."""
    ids = []
    if op.action in ("SET", "UNSET", "BEHAVIOR", "RENAME", "DELETE", "FOCUS"):
        e = state.resolve(op.target) or state.entities.get(state.focus)
        if e:
            ids.append(e.id)
    elif op.action == "CONNECT":
        a, b = state.resolve(op.target), state.resolve(op.dst)
        if a:
            ids.append(a.id)
        if b:
            ids.append(b.id)
    elif op.action == "DISCONNECT":
        a = state.resolve(op.target)
        if a:
            ids.append(a.id)
        b = state.resolve(op.dst) if op.dst else None
        if b:
            ids.append(b.id)
    elif op.action == "CREATE":
        if op.parent:
            p = state.resolve(op.parent)
            if p:
                ids.append(p.id)
    return ids


def _behavior_partners(state, op) -> list[str]:
    """Entities a BEHAVIOR references besides its target (collision partner,
    send destination) — the semantic coupling of Section 3.3."""
    out = []
    if not op.behavior:
        return out
    with_ = op.behavior.get("with")
    if with_:
        e = state.resolve(with_)
        if e:
            out.append(e.id)
    for a in op.behavior.get("do", []):
        if a.get("op") == "send" and a.get("to"):
            e = state.resolve(a["to"])
            if e:
                out.append(e.id)
    return out


def build_context_cases(examples, evaluator) -> list[ContextCase]:
    """Group the corpus into per-context cases with measured op instances."""
    from nlcl.ir import SystemState

    ctx_keys: list[tuple] = []
    by_ctx: dict[tuple, list] = {}
    for ex in examples:
        key = tuple(ex.context)
        if key not in by_ctx:
            ctx_keys.append(key)
            by_ctx[key] = []
        by_ctx[key].append(ex)

    cases: list[ContextCase] = []
    used_names: set[str] = set()
    for key in ctx_keys:
        exs = by_ctx[key]
        state = evaluator.context_state(list(key))
        name = _ctx_name(exs[0].intent, key, state)
        # guarantee uniqueness even when two contexts share domain+focus
        base_name, i = name, 2
        while name in used_names:
            name = f"{base_name}#{i}"
            i += 1
        used_names.add(name)
        case = ContextCase(name=name, context_sentences=list(key), state=state)
        case.tensor = from_state(state)

        # ---- history ops (the context's own sentence sequence -> T_cycle),
        # enriched with the TRAIN-split op dynamics the system has actually
        # processed on this state (train data only; the test split never
        # enters the cycle operator)
        hist: list[SemanticOperator] = []
        s = evaluator.session(rewrites=[])
        s.state = state.clone()
        s.interp = type(s.interp)(s.state)
        for ln in key:
            cands = s.interpret(ln)
            ops = _state_actions_only(cands[0].ops)
            for op in ops:
                hist.append(_instance_op(case, op, "context", "context", s.state,
                                         evaluator, example_id="context",
                                         sentence=ln).operator({}, case.tensor))
                try:
                    s.interp.apply_all([op])
                except Exception:
                    pass
        case.history_ops = hist
        case.state = state

        # ---- per-example gold op instances (train + test), dry-run measured
        for ex in exs:
            if not ex.gold:
                continue
            s = evaluator.session(rewrites=[])
            s.state = state.clone()
            s.interp = type(s.interp)(s.state)
            for gi, ln in enumerate(ex.gold):
                cand = s.interpret(ln)[0]
                ops = _state_actions_only(cand.ops)
                for op in ops:
                    inst = _instance_op(case, op, f"{ex.id}:g{gi}", ex.split,
                                        s.state, evaluator, example_id=ex.id,
                                        sentence=ln)
                    case.instances.append(inst)
                    try:
                        s.interp.apply_all([op])
                    except Exception:
                        pass

        # enrich the cycle operator with TRAIN op dynamics (row remapped onto
        # the context tensor; entities not yet created are skipped)
        ctx_ids = set(case.tensor.ids)
        for inst in case.instances:
            if inst.split != "train":
                continue
            sb = _state_from(inst.state_before)
            tb = from_state(sb)
            op = inst.operator({}, tb)
            remap = {tb.ids.index(e): case.tensor.ids.index(e)
                     for e in tb.ids if e in ctx_ids}
            targets = [remap[t] for t in op.targets if t in remap]
            coupling = [(remap[i], remap[j]) for i, j in op.coupling
                        if i in remap and j in remap]
            if targets or coupling:
                case.history_ops.append(SemanticOperator(
                    name=op.name, targets=targets, coupling=coupling,
                    alpha=op.alpha, beta=op.beta))
        cases.append(case)
    return cases


def _instance_op(case: ContextCase, op, line_id: str, split: str,
                 state_before, evaluator, example_id: str,
                 sentence: str = "") -> OpInstance:
    """Measure one op: dry-run it on a clone and diff the states."""
    before = state_before.clone()
    before_ids = set(before.entities)
    before_dict = before.to_dict()                     # snapshot BEFORE apply
    tids = _resolve_target(before, op)
    pids = _behavior_partners(before, op) if op.action == "BEHAVIOR" else []
    s = evaluator.session(rewrites=[])
    s.state = before
    s.interp = type(s.interp)(s.state)
    s.interactive = False
    s.auto_yes = True
    try:
        s.interp.apply_all([op])
        after = s.state
    except Exception:
        after = before
    created = [e for e in after.entities if e not in before_ids]
    deleted = [e for e in before_ids if e not in after.entities]
    inst = OpInstance(family=op.action, nlcl_op=op, example_id=example_id,
                      split=split, line=line_id, sentence=sentence,
                      state_before=before_dict, state_after=after.to_dict(),
                      target_ids=tids, partner_ids=pids,
                      created_ids=created, deleted_ids=deleted)
    return inst


def _ctx_name(intent: str, key: tuple, state) -> str:
    """Human-readable, collision-free context name: domains[depth]:focus."""
    if not key:
        return f"{intent}@empty"
    doms = set()
    for ln in key:
        for w in ("game", "python", "esp32", "hardware", "app", "3d", "cpp", "cad"):
            if w in ln:
                doms.add(w)
    base = ("+".join(sorted(doms)) or "ctx") + f"[{len(key)}]"
    focus = state.entities[state.focus].name if state.focus and state.focus in state.entities \
        else (list(state.entities)[0] if state.entities else "empty")
    return f"{base}:{focus}"


# --------------------------------------------------------------------- probes
def probes_from_cases(cases: list[ContextCase], split: str = "train") -> list[dict]:
    """Feature probes for family fitting: before/after tensors + alignment."""
    probes = []
    for case in cases:
        for inst in case.instances:
            if inst.split != split:
                continue
            sb, sa = _state_from(inst.state_before), _state_from(inst.state_after)
            if sb is None or sa is None:
                continue
            tb, ta, common = tensor_pair(sb, sa)
            if tb.n == 0 and ta.n == 0:
                continue
            # a probe is still valid when the before-state is empty (pure
            # CREATE): the created rows carry the signal
            row_map = {tb.ids.index(e): ta.ids.index(e) for e in common}
            created_from = None
            if inst.created_ids and inst.family == "CREATE":
                nlcl_op = inst.nlcl_op
                if nlcl_op is not None and nlcl_op.parent:
                    p = sb.resolve(nlcl_op.parent)
                    if p is not None and p.id in tb.ids:
                        created_from = tb.ids.index(p.id)
            probes.append(dict(family=inst.family,
                               E_before=tb.E if tb.n else np.zeros((0, ta.d)),
                               E_after=ta.E,
                               feature_names=tb.feature_names or ta.feature_names,
                               row_map=row_map,
                               targets=[tb.ids.index(e) for e in inst.target_ids if e in tb.ids],
                               coupling=[], created=[ta.ids.index(e) for e in inst.created_ids if e in ta.ids],
                               created_from=created_from))
    return probes


def fit_models(cases: list[ContextCase], split: str = "train") -> dict:
    """Fit family (alpha, beta, W, b) on the given split's probes."""
    return fit_family_models(probes_from_cases(cases, split))
