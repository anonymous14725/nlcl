"""Section 2.1-E — sentences as tensors of syntactic x semantic tokens.

The NLCL grammar already tokenizes words into ATOMIC semantic tokens
(nlcl.tokens: create/make/build -> CREATE, ...).  A sentence therefore has
two channels:

    syntactic channel   x_syn in R^{V_syn}   counts of ATOMIC grammar tokens
                        (CREATE, SET, TO, WITH, NAMED, ARTICLE, WHEN, ...)
    semantic channel    x_sem in R^{V_sem}   counts of the remaining content
                        words: entity names, property names, values
                        (numbers collapse to #num, quoted strings to #str)

The token tensor of a sentence is the rank-1 object x_syn (x) x_sem; the
model is its CP-factorized bilinear contraction onto the semantic feature
space — what the sentence DOES to the entities it touches:

    y_hat = sum_{r=1}^{R} (u_r . x~_syn)(v_r . x~_sem) w_r + b
            in R^{d},   x~ = [x; 1] (bias folded in)

Training (fit): plain-vanilla SGD with momentum on the measured dry-run
instances of the locked corpus's TRAIN split — for each instance the target
is the summed post-op feature profile of the entities the op touches
(targets + created rows), over the global feature vocabulary.  The TEST
split is never trained on and is used for the held-out metrics.

Uses:
    predict(sentence)              the predicted semantic profile
    off_pattern(sentence, E, S)    input detector: 1 - max_i cos(y_hat, E_i)
                                   over pattern rows — how far the sentence's
                                   meaning lives from the pattern subspace,
                                   computable BEFORE any op is built
    intent_vector(sentence)        the R factor activations (u_r.x~)(v_r.x~)
                                   — a compact, inspectable intent signature
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ tokenizer
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+(?:\.\d+)?|\"[^\"]*\"|'[^']*'")


def _atomic_map() -> dict[str, str]:
    """word -> NLCL ATOMIC grammar token (the interpreter's own layer)."""
    from nlcl.tokens import ATOMIC
    out = {}
    for tok, words in ATOMIC.items():
        for w in words:
            out[w] = tok
    return out


def tokenize_sentence(sentence: str, atomic: dict[str, str] | None = None):
    """Split into (syntactic tokens, semantic tokens).

    Syntactic = NLCL ATOMIC grammar tokens (CREATE, SET, TO, ...);
    semantic = content words, with numbers collapsed to #num and quoted
    strings to #str.  Punctuation is dropped; case is normalized.
    """
    atomic = atomic if atomic is not None else _atomic_map()
    syn, sem = [], []
    for raw in _WORD_RE.findall(str(sentence or "")):
        w = raw.lower().strip("\"'")
        if not w:
            continue
        if raw.startswith(("\"", "'")):
            sem.append("#str")
        elif re.fullmatch(r"\d+(?:\.\d+)?", w):
            sem.append("#num")
        elif w in atomic:
            syn.append(atomic[w])
        else:
            sem.append(w)
    return syn, sem


# ------------------------------------------------------------------ model
@dataclass
class TokenTensorModel:
    """CP-factorized bilinear map: (syntactic x semantic tokens) -> features."""

    rank: int = 8
    seed: int = 0
    lr: float = 0.02
    epochs: int = 60
    l2: float = 1e-4
    clip: float = 5.0
    # fitted state
    syn_vocab: list[str] = field(default_factory=list)
    sem_vocab: list[str] = field(default_factory=list)
    out_vocab: list[str] = field(default_factory=list)
    U: np.ndarray | None = None         # (V_syn+1, R)
    V: np.ndarray | None = None         # (V_sem+1, R)
    W: np.ndarray | None = None         # (d, R)
    b: np.ndarray | None = None         # (d,)
    history: list = field(default_factory=list)

    # ------------------------------------------------------------------ fit
    def fit(self, pairs: list[tuple[str, np.ndarray]],
            val_pairs: list[tuple[str, np.ndarray]] | None = None,
            feature_names: list[str] | None = None) -> "TokenTensorModel":
        """pairs: (sentence, target feature vector) — TRAIN split only."""
        rng = np.random.default_rng(self.seed)
        atomic = _atomic_map()
        toks = [tokenize_sentence(s, atomic) for s, _ in pairs]
        self.syn_vocab = sorted({t for ts, _ in toks for t in ts})
        self.sem_vocab = sorted({t for _, ts in toks for t in ts})
        d_out = pairs[0][1].shape[0] if pairs else 0
        self.out_vocab = list(feature_names) if feature_names is not None else \
            [f"f{i}" for i in range(d_out)]
        sidx = {t: i for i, t in enumerate(self.syn_vocab)}
        midx = {t: i for i, t in enumerate(self.sem_vocab)}
        Xs = np.zeros((len(pairs), len(self.syn_vocab) + 1))
        Xm = np.zeros((len(pairs), len(self.sem_vocab) + 1))
        Y = np.zeros((len(pairs), d_out))
        for k, ((ss, ms), (_, y)) in enumerate(zip(toks, pairs)):
            for t in ss:
                Xs[k, sidx[t]] += 1.0
            for t in ms:
                Xm[k, midx[t]] += 1.0
            Xs[k, -1] = 1.0
            Xm[k, -1] = 1.0
            Y[k] = y
        # normalize counts so long sentences don't dominate
        for M in (Xs, Xm):
            nrm = np.linalg.norm(M[:, :-1], axis=1, keepdims=True)
            M[:, :-1] /= np.maximum(nrm, 1e-9)

        R = self.rank
        self.U = rng.normal(0, 0.1, (Xs.shape[1], R))
        self.V = rng.normal(0, 0.1, (Xm.shape[1], R))
        self.W = rng.normal(0, 0.1, (d_out, R))
        self.b = np.zeros(d_out)
        mU = np.zeros_like(self.U); mV = np.zeros_like(self.V)
        mW = np.zeros_like(self.W); mb = np.zeros_like(self.b)
        mom = 0.9
        n = len(pairs)
        self.history = []
        for ep in range(self.epochs):
            order = rng.permutation(n)
            ep_loss = 0.0
            for i in order:
                xs, xm, y = Xs[i], Xm[i], Y[i]
                # forward: factors f_r = (u_r.xs)(v_r.xm)
                a = self.U.T @ xs                       # (R,)
                c = self.V.T @ xm                       # (R,)
                f = a * c                               # (R,)
                yh = self.W @ f + self.b
                err = yh - y
                if not np.all(np.isfinite(yh)):
                    # diverged step: skip and shrink (safety net; clipping
                    # should prevent this from ever firing)
                    self.lr *= 0.5
                    continue
                ep_loss += float(err @ err) / n
                # gradients (per-sample SGD, clipped — CP factors multiply
                # gradients, so unclipped updates can spiral)
                gW = np.outer(err, f) + self.l2 * self.W
                gb = err
                gU = np.outer(xs, (self.W.T @ err) * c) + self.l2 * self.U
                gV = np.outer(xm, (self.W.T @ err) * a) + self.l2 * self.V
                for g in (gW, gU, gV):
                    ng = np.linalg.norm(g)
                    if ng > self.clip:
                        g *= self.clip / ng
                ng = np.linalg.norm(gb)
                if ng > self.clip:
                    gb = gb * self.clip / ng
                mU = mom * mU - self.lr * gU; self.U += mU
                mV = mom * mV - self.lr * gV; self.V += mV
                mW = mom * mW - self.lr * gW; self.W += mW
                mb = mom * mb - self.lr * gb; self.b += mb
            self.history.append(round(ep_loss, 6))
        return self

    # ------------------------------------------------------------------ predict
    def _featurize(self, sentence: str):
        atomic = _atomic_map()
        syn, sem = tokenize_sentence(sentence, atomic)
        xs = np.zeros((len(self.syn_vocab) + 1,))
        xm = np.zeros((len(self.sem_vocab) + 1))
        sidx = {t: i for i, t in enumerate(self.syn_vocab)}
        midx = {t: i for i, t in enumerate(self.sem_vocab)}
        for t in syn:
            if t in sidx:
                xs[sidx[t]] += 1.0
        for t in sem:
            if t in midx:
                xm[midx[t]] += 1.0
        xs[-1] = xm[-1] = 1.0
        nrm = np.linalg.norm(xs[:-1])
        if nrm > 0:
            xs[:-1] /= nrm
        nrm = np.linalg.norm(xm[:-1])
        if nrm > 0:
            xm[:-1] /= nrm
        return xs, xm

    def predict(self, sentence: str) -> np.ndarray:
        xs, xm = self._featurize(sentence)
        f = (self.U.T @ xs) * (self.V.T @ xm)
        return self.W @ f + self.b

    def intent_vector(self, sentence: str) -> np.ndarray:
        """The R CP-factor activations — a compact intent signature."""
        xs, xm = self._featurize(sentence)
        return (self.U.T @ xs) * (self.V.T @ xm)

    def off_pattern(self, sentence: str, E: np.ndarray, S: list[int],
                    feature_names: list[str] | None = None) -> float:
        """Input detector: 1 - max cosine(y_hat, E_i) over pattern rows.

        0.0 = the sentence's meaning lives inside the pattern; 1.0 = it is
        orthogonal to every member.  Computable before any op is built.
        ``feature_names`` (the live tensor's column vocabulary) reindexes E
        onto the model's output vocabulary; state features unseen in
        training are dropped from the comparison (documented limitation).
        """
        if self.W is None or not S:
            return float("nan")
        y = self.predict(sentence)
        ny = np.linalg.norm(y)
        if ny < 1e-12:
            return float("nan")
        if feature_names is not None and list(feature_names) != list(self.out_vocab):
            col = {f: j for j, f in enumerate(feature_names)}
            Em = np.zeros((E.shape[0], len(self.out_vocab)))
            for j, f in enumerate(self.out_vocab):
                if f in col:
                    Em[:, j] = E[:, col[f]]
            # coverage guard: how much of the live tensor's mass is
            # representable in the model's (train-built) vocabulary; below
            # 0.5 the comparison is not meaningful -> not reportable
            live = float(np.linalg.norm(E, "fro"))
            kept = float(np.linalg.norm(Em, "fro"))
            if live > 1e-12 and kept / live < 0.5:
                return float("nan")
            E = Em
        best = 0.0
        for i in S:
            x = E[i]
            nx = np.linalg.norm(x)
            if nx < 1e-12:
                continue
            best = max(best, float(np.dot(y, x) / (ny * nx)))
        return float(1.0 - best)


# ------------------------------------------------------------------ training data
def training_pairs(cases, split: str = "train",
                   feature_vocab: list[str] | None = None):
    """(sentence, target) pairs from the corpus cases' measured instances.

    Target = summed post-op feature profile of the entities the op touches
    (targets + created), over the global feature vocabulary.  The vocabulary
    is built from the TRAIN split only; unseen test features stay zero.
    """
    from ..core.semantic_tensor import _entity_features
    from ..benchmark.corpus_adapter import _state_from

    if feature_vocab is None:
        names = set()
        for case in cases:
            for inst in case.instances:
                if inst.split != "train":
                    continue
                sa = _state_from(inst.state_after)
                if sa is None:
                    continue
                for eid in list(inst.target_ids) + list(inst.created_ids):
                    e = sa.entities.get(eid)
                    if e is not None:
                        names |= set(_entity_features(e, sa))
        feature_vocab = sorted(names)
    fidx = {f: i for i, f in enumerate(feature_vocab)}

    pairs = []
    for case in cases:
        for inst in case.instances:
            if inst.split != split or not inst.sentence:
                continue
            sa = _state_from(inst.state_after)
            if sa is None:
                continue
            y = np.zeros(len(feature_vocab))
            touched = list(inst.target_ids) + list(inst.created_ids)
            if not touched:
                continue
            for eid in touched:
                e = sa.entities.get(eid)
                if e is None:
                    continue
                for f, v in _entity_features(e, sa).items():
                    if f in fidx:                    # unseen test features stay 0
                        y[fidx[f]] += v
            if np.linalg.norm(y) < 1e-12:
                continue
            pairs.append((inst.sentence, y))
    return pairs, feature_vocab


def fit_token_model(cases, rank: int = 8, epochs: int = 60, seed: int = 0,
                    log=print) -> tuple[TokenTensorModel, list[str], dict]:
    """Fit the token tensor model on TRAIN instances; score on TEST."""
    train_pairs, vocab = training_pairs(cases, "train")
    if not train_pairs:
        return TokenTensorModel(rank=rank, seed=seed), vocab, {"note": "no training pairs"}
    model = TokenTensorModel(rank=rank, seed=seed, epochs=epochs)
    model.fit(train_pairs, feature_names=vocab)
    # held-out metrics on the test split
    test_pairs, _ = training_pairs(cases, "test", feature_vocab=vocab)
    metrics = {"train_pairs": len(train_pairs), "test_pairs": len(test_pairs),
               "rank": model.rank, "epochs": model.epochs,
               "final_train_mse": model.history[-1] if model.history else None}
    if test_pairs:
        sims, mses = [], []
        for s, y in test_pairs:
            yh = model.predict(s)
            mses.append(float(np.mean((yh - y) ** 2)))
            ny, nh = np.linalg.norm(y), np.linalg.norm(yh)
            if ny > 1e-12 and nh > 1e-12:
                sims.append(float(np.dot(y, yh) / (ny * nh)))
        metrics["test_mse"] = round(float(np.mean(mses)), 6)
        metrics["test_cosine"] = round(float(np.mean(sims)), 4) if sims else None
    return model, vocab, metrics
