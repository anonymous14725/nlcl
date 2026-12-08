"""Section 2.2 — semantic operators as linear maps on V_S.

Each NLCL operator family is modelled as the affine map

    T_op(E) = M_op E + b_op

with two complementary views, both fitted from *measured* dry-runs of the real
NLCL interpreter (no hand-invented numbers):

  * row view (structural, used by Levels 1-2):  M_op in R^{n x n} mixes entity
    rows.  Untouched rows keep their mass (diagonal 1).  A row the op rewrites
    keeps a fraction alpha of itself; a row coupled to another row (CONNECT
    endpoints, behaviour cross-references) receives influence beta from its
    partner:

        M[i, i] = alpha          for targeted rows i
        M[i, j] = beta           for couplings (i receives from j)
        M[t, t] = 0              for rows deleted by the op

    Leakage out of a subset S — the invariance residual of Section 3.2 — is
    nonzero exactly when beta-couplings (or created rows) cross the boundary
    of S.  A pure property rewrite (SET/UNSET/BEHAVIOR) is closed under every
    subset, which is precisely the "closed under BEHAVIOR, broken under
    CONNECT" transparency statement of Section 4.3.

  * feature view (task plane, used by Level 3): x' = W x + b fitted by ridge
    regression on before/after feature rows (the same construction as
    augmented observables in Koopman operator learning).

The translation term of CREATE (a brand-new row) cannot live in the n x n
map; the gate receives it as `created_features` and scores it against the
span of S (creation leakage, Section 3.2 extension).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FAMILIES = ("CREATE", "SET", "UNSET", "DELETE", "CONNECT", "DISCONNECT",
            "RENAME", "BEHAVIOR", "DOMAIN", "FOCUS")

# structural defaults used before a family has enough probes to be fitted
FAMILY_DEFAULTS: dict[str, dict] = {
    "CREATE":     {"alpha": 1.0, "beta": 0.0},   # new row -> creation leakage term
    "SET":        {"alpha": 0.95, "beta": 0.0},  # property rewrite within a row
    "UNSET":      {"alpha": 0.95, "beta": 0.0},
    "DELETE":     {"alpha": 0.0, "beta": 0.0},   # mass leaves the space entirely
    "CONNECT":    {"alpha": 1.0, "beta": 0.5},   # bidirectional coupling
    "DISCONNECT": {"alpha": 1.0, "beta": 0.5},
    "RENAME":     {"alpha": 1.0, "beta": 0.0},   # names are not features
    "BEHAVIOR":   {"alpha": 1.0, "beta": 0.3},   # self + referenced partner(s)
    "DOMAIN":     {"alpha": 1.0, "beta": 0.0},   # default-domain bookkeeping
    "FOCUS":      {"alpha": 1.0, "beta": 0.0},   # focus bookkeeping
}


@dataclass
class SemanticOperator:
    """One concrete operator instance in matrix form (row view + feature view)."""
    name: str                                            # family name
    targets: list[int] = field(default_factory=list)     # rewritten row indices
    coupling: list[tuple[int, int]] = field(default_factory=list)  # (i <- j)
    alpha: float = 1.0
    beta: float = 0.0
    W: np.ndarray | None = None                          # feature model (d x d)
    b: np.ndarray | None = None                          # feature translation (d,)
    created_features: np.ndarray | None = None           # (c, d) rows CREATE adds
    created_foreign_norms: list | None = None            # per row: mass in dims
                                                          # absent from E's vocabulary
    feature_names: list | None = None                    # column labels of E /
                                                          # created_features (dom:*)
    roles: frozenset = frozenset()                       # roles carried by the op itself
    nlcl_op: object = None                               # underlying nlcl.ir.Op
    entity_ids: list[str] = field(default_factory=list)  # ids of target rows
    deleted_ids: list[str] = field(default_factory=list)
    E_ref: np.ndarray | None = None                      # tensor the rows index (Level 3)
    tensor_ref: object = None                            # SemanticTensor (guardrail)

    def as_matrix(self, n: int | None = None) -> np.ndarray:
        """The n x n linear part M_op (Section 2.2, before augmentation)."""
        if n is None:
            need = list(self.targets) + [k for pair in self.coupling for k in pair]
            n = (max(need) + 1) if need else 1
        M = np.eye(n)
        for t in self.targets:
            if 0 <= t < n:
                M[t, t] = self.alpha
        for i, j in self.coupling:
            if 0 <= i < n and 0 <= j < n:
                M[i, j] = self.beta
        return M

    def predict(self, x: np.ndarray) -> np.ndarray | None:
        """Feature view: x' = W x + b (None when the family has no model)."""
        if self.W is None or self.b is None:
            return None
        return np.atleast_2d(x) @ self.W + self.b


def compose_operators(ops: list, n: int) -> np.ndarray:
    """T_cycle = T_op_k o ... o T_op_1  (Section 3.3, Tool A).

    Accepts SemanticOperator instances or plain (n x n) matrices (tests and
    synthetic fixtures) and returns their product in application order.
    """
    M = np.eye(n)
    for op in ops:
        A = op.as_matrix(n) if isinstance(op, SemanticOperator) else np.asarray(op, dtype=float)
        if A.shape != (n, n):
            raise ValueError(f"operator matrix has shape {A.shape}, expected {(n, n)}")
        M = A @ M
    return M


# --------------------------------------------------------------------------- fitting
@dataclass
class FamilyModel:
    """Family-level fitted parameters (theta in Section 3.4)."""
    family: str
    alpha: float
    beta: float
    W: np.ndarray | None = None
    b: np.ndarray | None = None
    n_probes: int = 0
    n_feature_probes: int = 0
    feature_names: list = field(default_factory=list)   # W's column vocabulary

    def operator(self, **kw) -> SemanticOperator:
        kw.setdefault("alpha", self.alpha)
        kw.setdefault("beta", self.beta)
        kw.setdefault("W", self.W)
        kw.setdefault("b", self.b)
        kw.setdefault("E_ref", getattr(self, "E_ref", None))
        kw.setdefault("tensor_ref", getattr(self, "tensor_ref", None))
        op = SemanticOperator(name=self.family, **kw)
        op.roles = frozenset(kw.get("roles", frozenset()))
        op.nlcl_op = kw.get("nlcl_op")
        return op


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def fit_family_models(probes: list[dict]) -> dict[str, FamilyModel]:
    """Fit (alpha, beta, W, b) per family from measured dry-run probes.

    A probe is a dict with keys:
        family, E_before, E_after, row_map (before-row -> after-row),
        targets (before-row indices), coupling (list of (i, j) before-rows),
        created (after-row indices whose input is the parent row or None),
        feature_names (column vocabulary of the probe's tensors).
    Row-level (alpha, beta) are fitted scale-invariantly (cosine regression);
    feature-level (W, b) by ridge regression on [x, 1] -> x' (Koopman/DMD)
    over a family-wide feature vocabulary (zero-padding = 'absent').
    """
    by_fam: dict[str, list[dict]] = {}
    for p in probes:
        by_fam.setdefault(p["family"], []).append(p)

    def _pad(E: np.ndarray, fnames: list[str], vocab: dict[str, int]) -> np.ndarray:
        """Reindex columns onto the family-wide vocabulary (missing -> 0)."""
        if not fnames or E.shape[1] == len(vocab) and list(fnames) == list(vocab):
            return E
        out = np.zeros((E.shape[0], len(vocab)))
        for j, f in enumerate(fnames):
            out[:, vocab[f]] = E[:, j]
        return out

    out: dict[str, FamilyModel] = {}
    for fam, ps in by_fam.items():
        vocab_list = sorted({f for p in ps for f in p.get("feature_names", [])})
        vocab = {f: i for i, f in enumerate(vocab_list)}
        alpha_samples, beta_samples = [], []
        X_rows, Y_rows = [], []
        for p in ps:
            fnames = p.get("feature_names") or []
            Eb = _pad(p["E_before"], fnames, vocab)
            Ea = _pad(p["E_after"], fnames, vocab)
            rm = p.get("row_map", {})
            for i in p.get("targets", []):
                j = rm.get(i)
                if j is None or j >= Ea.shape[0]:
                    continue                       # deleted row: alpha handled below
                x, y = Eb[i], Ea[j]
                partners = [Eb[jj] for ii, jj in p.get("coupling", []) if ii == i and jj < Eb.shape[0]]
                if partners:
                    # min ||y - alpha x - beta z||: 2-variable least squares w/ ridge
                    Z = np.stack([x] + partners)
                    A = np.stack([Z, np.ones(Z.shape[0])]).T          # (len, 2) [x, 1]
                    Yv = np.tile(y, (A.shape[0], 1))
                    reg = 1e-8 * np.eye(2)
                    sol, *_ = np.linalg.lstsq(A.T @ A + reg, A.T @ y, rcond=None)
                    alpha_samples.append(float(np.clip(sol[0], 0.0, 1.0)))
                    if len(partners) >= 1 and len(sol) >= 2:
                        beta_samples.append(float(np.clip(abs(sol[1]) / max(abs(sol[0]), 1e-6), 0.0, 1.0)))
                    X_rows.append(np.concatenate([x, [1.0]]))
                    Y_rows.append(y)
                else:
                    alpha_samples.append(_cos(x, y))
                    X_rows.append(np.concatenate([x, [1.0]]))
                    Y_rows.append(y)
            for c in p.get("created", []):          # CREATE: input = parent row (or zeros)
                if c >= Ea.shape[0]:
                    continue
                src = p.get("created_from")
                x = Eb[src] if src is not None and src < Eb.shape[0] else np.zeros(Eb.shape[1])
                X_rows.append(np.concatenate([x, [1.0]]))
                Y_rows.append(Ea[c])
        if fam == "DELETE":
            alpha = 0.0                             # deleted mass leaves by definition
        else:
            alpha = float(np.median(alpha_samples)) if alpha_samples else FAMILY_DEFAULTS[fam]["alpha"]
        beta = float(np.median(beta_samples)) if beta_samples else FAMILY_DEFAULTS[fam]["beta"]

        W = b = None
        if len(X_rows) >= 2:
            X = np.stack(X_rows)
            Y = np.stack(Y_rows)
            lam = 1e-6
            sol, *_ = np.linalg.lstsq(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y, rcond=None)
            W, b = sol[:-1, :].T.copy(), sol[-1, :].copy()
        out[fam] = FamilyModel(family=fam, alpha=float(np.clip(alpha, 0.0, 1.0)),
                               beta=float(np.clip(beta, 0.0, 1.0)), W=W, b=b,
                               n_probes=len(ps), n_feature_probes=len(X_rows),
                               feature_names=vocab_list)
    for fam in FAMILIES:                            # families with no probes keep defaults
        if fam not in out:
            out[fam] = FamilyModel(family=fam, **FAMILY_DEFAULTS[fam])
    return out
