"""Section 6.2 — Pattern-discovery benchmark (Level 2).

  coverage     fraction of entities that fall into discovered subspaces
  compactness  k/n (smaller = more compact patterns)
  robustness   subspace stability under graph perturbation (edge deletion /
               addition + property noise), measured by principal-angle
               affinity  ||U^H U'||_F / sqrt(k)

Baselines (the architecture asks whether the tensor method is better than or
complementary to them):
  (a) equitable partition via 1-WL colour refinement on the entity graph
  (b) strongly connected components (networkx when available)
"""
from __future__ import annotations

import numpy as np

from ..core.semantic_tensor import from_state
from ..levels.level2_restructure import discover_pattern
from .corpus_adapter import _state_from


# ------------------------------------------------------------------ baselines
def wl_partition(A: np.ndarray, feats: list[tuple]) -> list[int]:
    """1-WL colour refinement (equitable-partition approximation).

    A: adjacency; feats: initial node colours (domain, kind) per entity.
    Returns the stable colouring as class labels.
    """
    n = A.shape[0]
    colors = {f: i for i, f in enumerate(sorted(set(feats)))}
    lab = np.array([colors[f] for f in feats])
    for _ in range(n):
        sig = [(int(lab[i]), tuple(sorted(int(lab[j]) for j in np.nonzero(A[i])[0])))
               for i in range(n)]
        uniq = {}
        new = np.zeros(n, dtype=int)
        for i, s in enumerate(sig):
            if s not in uniq:
                uniq[s] = len(uniq)
            new[i] = uniq[s]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab.tolist()


def scc_partition(A: np.ndarray) -> list[int]:
    """Strongly connected components of the directed graph (networkx)."""
    try:
        import networkx as nx
        G = nx.DiGraph()
        G.add_nodes_from(range(A.shape[0]))
        G.add_edges_from((int(i), int(j)) for i, j in zip(*np.nonzero(A)) if A[i, j] > 0)
        comp = {}
        for i, c in enumerate(nx.strongly_connected_components(G)):
            for v in c:
                comp[v] = i
        return [comp[i] for i in range(A.shape[0])]
    except ImportError:                                     # pragma: no cover
        return list(range(A.shape[0]))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _best_agreement(core: set, labels: list[int]) -> tuple[float, int]:
    """Best Jaccard between the tensor core and any baseline class."""
    classes: dict[int, set] = {}
    for i, l in enumerate(labels):
        classes.setdefault(l, set()).add(i)
    best, best_lab = 0.0, -1
    for l, mem in classes.items():
        j = _jaccard(core, mem)
        if j > best:
            best, best_lab = j, l
    return best, best_lab


# ------------------------------------------------------------------ robustness
def perturb(state, rng: np.random.Generator, p_edge: float = 0.2, p_add: float = 0.05,
            p_prop: float = 0.3) -> None:
    """In-place perturbation: toggle existing links, add random links, flip
    one boolean-ish property per entity with the given probabilities."""
    links = list(state.links.values())
    for l in links:
        if rng.random() < p_edge:
            del state.links[l.id]
    ids = list(state.entities)
    if len(ids) > 1:
        for _ in range(2):
            if rng.random() < p_add:
                i, j = rng.choice(len(ids), size=2, replace=False)
                from nlcl.ir import Link
                lid = state.new_id("link")
                state.links[lid] = Link(id=lid, src=ids[int(i)], dst=ids[int(j)], via="http")
    for e in state.entities.values():
        if e.props and rng.random() < p_prop:
            k = rng.choice(list(e.props))
            v = e.props[k]
            e.props[k] = (not v) if isinstance(v, bool) else (v + 1 if isinstance(v, (int, float)) else v)


def subspace_affinity(U1: np.ndarray, U2: np.ndarray) -> float:
    """Principal-angle affinity in [0, 1]: ||U1^H U2||_F / sqrt(k)."""
    if U1 is None or U2 is None or U1.size == 0 or U2.size == 0:
        return 0.0
    k = min(U1.shape[1], U2.shape[1])
    S = np.linalg.svd(np.conj(U1.T) @ U2, compute_uv=False)
    return float(np.linalg.norm(S[:k]) / np.sqrt(max(1, k)))


# ------------------------------------------------------------------ benchmark
def discovery_benchmark(cases, models, n_perturbations: int = 20, seed: int = 7, log=print) -> dict:
    results = []
    for case in cases:
        tensor = case.tensor
        if tensor.n == 0:
            continue
        pat = discover_pattern(tensor.E, tensor.C, case.history_ops, tensor.names)
        basis = pat.pop("basis", None)
        core = set(pat["core_rows"])
        state = case.state
        A = tensor.adjacency_with_parents(state)
        feats = [(state.entities[e].domain, state.entities[e].kind) for e in tensor.ids]
        wl = wl_partition(A, feats)
        scc = scc_partition(tensor.C)
        wl_j, _ = _best_agreement(core, wl)
        scc_j, _ = _best_agreement(core, scc)

        # robustness: perturbed copies -> re-discover -> subspace affinity
        affinities = []
        rng = np.random.default_rng(seed)
        for _ in range(n_perturbations):
            st = state.clone()
            perturb(st, rng)
            t2 = from_state(st)
            if t2.n == 0:
                continue
            # remap history ops onto the perturbed tensor's row space
            pat2 = discover_pattern(t2.E, t2.C, case.history_ops, t2.names)
            U2 = pat2.pop("basis", None)
            affinities.append(subspace_affinity(basis, U2))
        results.append({
            "case": case.name, "entities": tensor.n,
            "method": pat["method"], "k": pat["k"],
            "coverage": round(len(core) / tensor.n, 3),
            "compactness": round(pat["k"] / tensor.n, 3),
            "core": pat["core_entities"], "trivial": pat["trivial"],
            "residual": round(pat["residual"], 8),
            "wl_classes": len(set(wl)), "scc_classes": len(set(scc)),
            "agreement_wl_jaccard": round(wl_j, 3),
            "agreement_scc_jaccard": round(scc_j, 3),
            "robustness_affinity": round(float(np.mean(affinities)), 4) if affinities else None,
        })
    ok = [r for r in results if not r["trivial"]]
    return {"cases": results,
            "summary": {"contexts": len(results),
                        "nontrivial": len(ok),
                        "mean_coverage": round(float(np.mean([r["coverage"] for r in results])), 3) if results else None,
                        "mean_compactness": round(float(np.mean([r["compactness"] for r in results])), 3) if results else None,
                        "mean_robustness": round(float(np.mean([r["robustness_affinity"] for r in results if r["robustness_affinity"] is not None])), 4) if results else None,
                        "mean_wl_agreement": round(float(np.mean([r["agreement_wl_jaccard"] for r in results])), 3) if results else None,
                        "mean_scc_agreement": round(float(np.mean([r["agreement_scc_jaccard"] for r in results])), 3) if results else None}}
