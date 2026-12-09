"""Section 2.1 — the NLCL IR as a sparse rank-2 semantic tensor.

    E in R^{n x d}   one row per entity, one column per semantic feature
    C in {0,1}^{n x n}   adjacency of CONNECT links (kept separate from E on
                     purpose: edges play a different role from features and
                     must be analyzable independently)

Feature columns are fully deterministic (sorted names), so the same state
always yields the same tensor and perturbation experiments are reproducible.
Feature vocabulary used per entity:

    dom:<domain>            one-hot domain
    kind:<kind>             one-hot kind
    p:<prop>                property presence (1.0)
    v:<prop>                numeric property value, scaled clip(v/100, -1, 1)
    b:<trigger family>      behaviours by trigger family (start/update/collision/
                            input/timer/change/message), min(count, 3)/3
    li:<via> / lo:<via>     in/out link counts by protocol, min(count, 3)/3
    par                     1.0 when the entity has a parent

The tensor is stored dense (corpus states have n <= ~12); large IRs can switch
E and C to scipy.sparse without changing any caller (see Section 9.5 note 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# roles an entity can play in the syntactic space V_Y (Section 2.3)
ROLE_SUBJECT = "subject"
ROLE_OBJECT = "object"
ROLE_PROPERTY = "property"
ROLE_BEHAVIOR = "behavior"
ROLE_CONNECTION = "connection"

TRIGGER_FAMILIES = ("start", "update", "collision", "input", "timer", "change", "message")


# --------------------------------------------------------------------------- helpers
def _trigger_family(on: str) -> str:
    return str(on).split(":", 1)[0].strip().lower() if on else "update"


def _scaled(v: Any) -> float:
    """Numeric property values scaled deterministically into [-1, 1]."""
    try:
        if isinstance(v, bool):
            return 1.0 if v else -1.0
        if isinstance(v, (int, float)):
            return float(np.clip(float(v) / 100.0, -1.0, 1.0))
    except (TypeError, ValueError):
        pass
    return 0.0


def _entity_features(entity: Any, state: Any) -> dict[str, float]:
    """Deterministic feature vector of one entity as a {name: value} dict."""
    f: dict[str, float] = {f"dom:{entity.domain}": 1.0, f"kind:{entity.kind}": 1.0}
    for k, v in entity.props.items():
        f[f"p:{k}"] = 1.0
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            f[f"v:{k}"] = _scaled(v)
        elif isinstance(v, bool):
            f[f"v:{k}"] = 1.0 if v else -1.0
    fams: dict[str, int] = {}
    for b in entity.behaviors:
        fams[_trigger_family(b.get("on"))] = fams.get(_trigger_family(b.get("on")), 0) + 1
        # cross-entity references inside the behaviour (collision partner, send target)
        for a in b.get("do", []):
            if a.get("op") == "send" and a.get("to"):
                fams[ROLE_CONNECTION] = fams.get(ROLE_CONNECTION, 0)  # marker only
    for fam, c in fams.items():
        f[f"b:{fam}"] = min(c, 3) / 3.0
    if entity.parent is not None:
        f["par"] = 1.0
    linked: set[str] = set()
    for l in state.links.values():
        if l.src == entity.id or l.dst == entity.id:
            via = l.via or "auto"
            key = ("lo:" if l.src == entity.id else "li:") + via
            f[key] = f.get(key, 0.0) + 1.0
            linked.add(l.via or "auto")
    for k in list(f):
        if k.startswith(("li:", "lo:")):
            f[k] = min(f[k], 3.0) / 3.0
    return f


def entity_roles(entity: Any, state: Any) -> frozenset[str]:
    """Which syntactic roles (Section 2.3) an entity currently plays."""
    roles = {ROLE_SUBJECT}                              # any entity can be acted on
    if entity.parent is not None or state.links_of(entity.id):
        roles.add(ROLE_OBJECT)                          # attached / connected
    if entity.props:
        roles.add(ROLE_PROPERTY)
    if entity.behaviors:
        roles.add(ROLE_BEHAVIOR)
    if state.links_of(entity.id):
        roles.add(ROLE_CONNECTION)
    return frozenset(roles)


# --------------------------------------------------------------------------- tensor
@dataclass
class SemanticTensor:
    """E (n x d) + C (n x n) view of a SystemState, with row/role bookkeeping."""
    E: np.ndarray
    C: np.ndarray
    names: list[str]                                    # entity names, row order
    ids: list[str]                                      # entity ids, row order
    feature_names: list[str]                            # column order
    roles: list[frozenset[str]] = field(default_factory=list)   # roles per row

    @property
    def n(self) -> int:
        return self.E.shape[0]

    @property
    def d(self) -> int:
        return self.E.shape[1]

    def row_of(self, eid: str) -> int | None:
        try:
            return self.ids.index(eid)
        except ValueError:
            return None

    def roles_of(self, rows: list[int]) -> frozenset[str]:
        out: set[str] = set()
        for i in rows:
            if 0 <= i < len(self.roles):
                out |= set(self.roles[i])
        return frozenset(out)

    def adjacency_with_parents(self, state: Any) -> np.ndarray:
        """C plus parent-child edges — used by the graph baselines (Section 6.2)."""
        A = self.C.copy()
        for j, eid in enumerate(self.ids):
            par = getattr(state.entities.get(eid), "parent", None)
            if par is not None and par in self.ids:
                i = self.ids.index(par)
                A[i, j] = 1.0
        return A


def _feature_matrix(state: Any, feature_names: list[str] | None,
                    feats: dict[str, dict[str, float]] | None):
    """Assemble E over a fixed column vocabulary (missing features stay 0:
    a missing property legitimately means 'absent', so zero-padding is
    semantically correct and keeps before/after tensors aligned)."""
    ids = list(state.entities)
    if feature_names is None:
        names: set[str] = set()
        for eid in ids:
            names |= set(feats[eid])
        feature_names = sorted(names)
    E = np.zeros((len(ids), len(feature_names)))
    for i, eid in enumerate(ids):
        fv = feats[eid]
        for j, fn in enumerate(feature_names):
            v = fv.get(fn)
            if v is not None:
                E[i, j] = v
    return ids, feature_names, E


def from_state(state: Any, feature_names: list[str] | None = None) -> SemanticTensor:
    """Convert a nlcl.ir.SystemState into a SemanticTensor."""
    feats = {eid: _entity_features(e, state) for eid, e in state.entities.items()}
    ids, feature_names, E = _feature_matrix(state, feature_names, feats)
    idx = {eid: i for i, eid in enumerate(ids)}
    C = np.zeros((len(ids), len(ids)))
    for l in state.links.values():
        i, j = idx.get(l.src), idx.get(l.dst)
        if i is not None and j is not None:
            C[i, j] = 1.0
            C[j, i] = 1.0                                  # undirected adjacency
    names = [state.entities[eid].name for eid in ids]
    roles = [entity_roles(state.entities[eid], state) for eid in ids]
    return SemanticTensor(E=E, C=C, names=names, ids=ids,
                          feature_names=feature_names, roles=roles)


def tensor_pair(state_before: Any, state_after: Any) -> tuple[SemanticTensor, SemanticTensor, list[str]]:
    """Aligned (before, after) tensors over the UNION of both feature sets and
    the intersection of entity rows (created rows are reported separately)."""
    fb = {eid: _entity_features(e, state_before) for eid, e in state_before.entities.items()}
    fa = {eid: _entity_features(e, state_after) for eid, e in state_after.entities.items()}
    vocab = sorted({f for d in fb.values() for f in d} | {f for d in fa.values() for f in d})
    tb = from_state(state_before, vocab)
    ta = from_state(state_after, vocab)
    # realign rows of ta onto tb's row order (new rows appended after)
    order_b = list(tb.ids)
    order_a = [eid for eid in order_b if eid in ta.ids] + [eid for eid in ta.ids if eid not in order_b]
    perm = [ta.ids.index(eid) for eid in order_a]
    ta.E, ta.C = ta.E[perm], ta.C[np.ix_(perm, perm)]
    ta.ids, ta.names, ta.roles = [ta.ids[i] for i in perm], [ta.names[i] for i in perm], [ta.roles[i] for i in perm]
    common = [eid for eid in order_b if eid in state_after.entities]
    return tb, ta, common


def build_projection(S: list[int], n: int) -> np.ndarray:
    """P_S — the orthogonal projector onto the rows of subset S (Section 3.2)."""
    P = np.zeros((n, n))
    for i in S:
        if 0 <= i < n:
            P[i, i] = 1.0
    return P
