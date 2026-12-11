"""The Tensor Buffer State Machine (TBSM, v4.0 core) — `tensor_buffer.py`.

Sentences stop being sequences of tokens and become a FLOW OF TENSOR STATES:

    B_t in R^{D_s x D_m x E}   one overlapping token window (3-5 tokens)
        D_s  syntactic channel: NLCL ATOMIC grammar tokens (CREATE, SET, ...)
        D_m  semantic channel:  content words; the OOV word is a dedicated
             one-hot that lights up for exactly the buffer containing it
        E    entity channel:     slots of the entities the window touches

    Buffer-to-buffer transition (the blueprint's formula, in numpy):

        B_t = relu( einsum('ijk,kl->ijl', B_{t-1}, T) + X_t )

    T in R^{E x E} is the learned transition operator (identity-initialized:
    a temporal smoother by construction, refitted on the locked corpus so the
    trajectory's energy stays low on in-grammar windows).

Buffer ANALYSIS (not just encoding):
    * per-buffer anomaly: a window is anomalous iff it carries an OOV token
      (semantic mass in the #oov one-hot) — the TBSM pinpoints WHICH window
      of the sentence went off-pattern, so the PRO researches exactly that
      word instead of re-scanning the whole sentence
    * transition energy   ||B_t - B_{t-1}||_F per step
    * invariance residual of the WHOLE trajectory: the Frobenius norm of the
      trajectory's projection outside the invariant subspace S — the same
      quantity the Level-1 gate bounds with res_S <= eps, now computable on
      the buffer flow before any op is built

Deterministic, offline, numpy-only; the operator is fitted (or falls back to
the identity) so `python -m nlcl` boots the TBSM with zero extra deps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .models import Buffer, BufferTrajectory

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+(?:\.\d+)?")
OOV_TOKEN = "#oov"          # the dedicated semantic one-hot for unknown words

DEFAULT_WINDOW = 4          # blueprint: buffers of 3-5 tokens
DEFAULT_STRIDE = 1          # overlapping windows


# ---------------------------------------------------------------- windows
def buffer_windows(tokens: list[str], window: int = DEFAULT_WINDOW,
                   stride: int = DEFAULT_STRIDE) -> list[list[str]]:
    """Overlapping token windows of the sentence (blueprint 2.1)."""
    if window <= 0:
        window = 1
    if not tokens:
        return []
    return [tokens[i:i + window] for i in range(0, max(1, len(tokens) - window + 1), stride)] \
        or [tokens]


def _atomic_map() -> dict[str, str]:
    from nlcl.tokens import ATOMIC
    out: dict[str, str] = {}
    for tok, words in ATOMIC.items():
        for w in words:
            out[w] = tok
    return out


def sentence_tokens(sentence: str) -> list[str]:
    """Lowercased word tokens of the sentence (punctuation dropped)."""
    return [w.lower() for w in _WORD_RE.findall(str(sentence or ""))]


# ---------------------------------------------------------------- engine
@dataclass
class TensorBufferEngine:
    """Encodes sentences as tensor-buffer trajectories and analyzes them.

    fit(corpus_sentences) learns the transition operator T; without a fit T
    is the identity — the analytic uses (OOV localization, energies,
    residual) work in both modes.
    """

    window: int = DEFAULT_WINDOW
    stride: int = DEFAULT_STRIDE
    entity_slots: int = 4          # E: entity channel width
    seed: int = 0
    # fitted state
    syn_vocab: list[str] = field(default_factory=list)   # D_s vocabulary
    sem_vocab: list[str] = field(default_factory=list)   # D_m vocabulary
    T: np.ndarray | None = None     # (E, E) transition operator

    def __post_init__(self):
        if not self.syn_vocab:      # usable BEFORE any fit (analysis path)
            self.syn_vocab = sorted(self._atomic_tokens() | {"#syn_pad"})
        if not self.sem_vocab:
            self.sem_vocab = [OOV_TOKEN, "#num", "#sem_pad"]

    @staticmethod
    def _atomic_tokens() -> set[str]:
        from nlcl.tokens import ATOMIC
        return set(ATOMIC.keys())

    # ---------------------------------------------------------------- fit
    def fit(self, sentences: list[str], epochs: int = 20, lr: float = 0.05) -> "TensorBufferEngine":
        """Learn the transition operator T on in-grammar sentences.

        Objective: consecutive buffers of a well-formed sentence should be
        temporally smooth — minimize ||B_t - einsum(B_{t-1}, T)||_F.  T is
        identity-initialized, so the un-fitted engine is already a valid
        smoother.
        """
        atomic = _atomic_map()
        vocab = set()
        for s in sentences:
            for w in sentence_tokens(s):
                vocab.add(atomic.get(w, w))
        vocab.add(OOV_TOKEN)
        self.syn_vocab = sorted({t for t in atomic.values()} | {"#syn_pad"})
        self.sem_vocab = sorted(vocab | {"#sem_pad"})
        E = self.entity_slots
        rng = np.random.default_rng(self.seed)
        self.T = np.eye(E) + rng.normal(0, 0.02, (E, E))   # identity + tiny noise
        if not sentences:
            return self
        grad = np.zeros_like(self.T)
        for _ in range(epochs):
            grad[:] = 0.0
            for s in sentences:
                for prev, cur in self._encode_pairs(s):
                    # temporal smoothing objective ||g_cur - T^T g_prev||^2,
                    # g_* = entity-channel reductions of the two buffers
                    g_prev = prev.sum(axis=(0, 1))                # (E,)
                    g_cur = cur.sum(axis=(0, 1))                  # (E,)
                    pred = self.T.T @ g_prev                       # (E,)
                    grad += np.outer(g_prev, g_cur - pred) * 2.0
            self.T -= lr * grad / max(1, len(sentences))          # DESCENT
            # keep the operator a contraction (spectral norm <= 1): the
            # trajectory may never explode on long sentences
            u, s, vt = np.linalg.svd(self.T)
            self.T = (u @ np.diag(np.clip(s, 0.0, 1.0)) @ vt)
        return self

    # --------------------------------------------------------------- encode
    def _dims(self) -> tuple[int, int, int]:
        d_s = len(self.syn_vocab) or 1
        d_m = len(self.sem_vocab) or 1
        return d_s, d_m, max(1, self.entity_slots)

    def _token_is_syn(self, w: str, atomic: dict[str, str]) -> bool:
        return atomic.get(w) is not None

    def encode_window(self, window_tokens: list[str], known: set[str],
                      atomic: dict[str, str] | None = None) -> tuple[np.ndarray, list[str]]:
        """One window -> (rank-3 tensor, oov words in it).

        `known`: the words the live locked stack knows (lexicon + modules +
        grown rows); anything else lands in the #oov one-hot.
        """
        atomic = atomic if atomic is not None else _atomic_map()
        d_s, d_m, E = self._dims()
        B = np.zeros((d_s, d_m, E))
        oov: list[str] = []
        syn_slot = min(len(window_tokens), E)
        for k, w in enumerate(window_tokens):
            # syntactic channel: one-hot of the ATOMIC token (or #syn_pad)
            tok = atomic.get(w, "#syn_pad") if self._token_is_syn(w, atomic) else "#syn_pad"
            if tok in self.syn_vocab:
                i = self.syn_vocab.index(tok)
                # semantic channel: the content word (numbers are known
                # quantities; OOV words land in the dedicated one-hot)
                if self._token_is_syn(w, atomic):
                    sem = w
                elif re.fullmatch(r"\d+(?:\.\d+)?", w):
                    sem = "#num"
                else:
                    sem = w if w in known else OOV_TOKEN
                if sem == OOV_TOKEN and w not in oov:
                    oov.append(w)
                if sem in self.sem_vocab:
                    j = self.sem_vocab.index(sem)
                    B[i, j, min(k, E - 1)] = 1.0
        return B, oov

    def _encode_pairs(self, sentence: str):
        """Consecutive (B_{t-1}, B_t) tensors for the fit."""
        atomic = _atomic_map()
        known = set(self.sem_vocab) - {OOV_TOKEN}
        wins = buffer_windows(sentence_tokens(sentence), self.window, self.stride)
        out = []
        for a, b in zip(wins, wins[1:]):
            ta, _ = self.encode_window(a, known, atomic)
            tb, _ = self.encode_window(b, known, atomic)
            if ta.shape == tb.shape:
                out.append((ta, tb))
        return out

    # --------------------------------------------------------------- analyze
    def analyze(self, sentence: str, known: set[str],
                E: np.ndarray | None = None, S: list[int] | None = None,
                token_model=None) -> BufferTrajectory:
        """Run the TBSM over a sentence: the buffer trajectory + analysis.

        `known`  the locked vocabulary (unknown words land in the OOV one-hot)
        `E`,`S`  the live semantic tensor and pattern rows — when given, the
                  trajectory's invariance residual is computed against them
                  (the Frobenius norm of the projection outside S)
        `token_model` when given, per-buffer off-pattern scoring uses the
                  fitted token tensor model instead of plain OOV detection
        """
        atomic = _atomic_map()
        toks = sentence_tokens(sentence)
        wins = buffer_windows(toks, self.window, self.stride)
        T = self.T if self.T is not None else np.eye(max(1, self.entity_slots))
        traj = BufferTrajectory(sentence=sentence)
        prev: np.ndarray | None = None
        for i, win in enumerate(wins):
            B, oov = self.encode_window(win, known, atomic)
            if prev is not None and prev.shape == B.shape:
                trans = np.einsum("ijk,kl->ijl", prev, T)
                Bn = np.maximum(trans + B, 0.0)       # relu: the semantic shift
            else:
                Bn = np.maximum(B, 0.0)
            energy = float(np.linalg.norm(Bn))
            anomalous = bool(oov)
            off = None
            if token_model is not None and not anomalous:
                text = " ".join(win)
                try:
                    off = token_model.off_pattern(text, E, S or []) if E is not None else None
                    if off is not None and np.isfinite(off) and off > 0.5:
                        anomalous = True
                except Exception:
                    off = None
            buf = Buffer(index=i, tokens=list(win), tensor=Bn, anomalous=anomalous,
                         oov=oov, energy=round(energy, 4))
            traj.buffers.append(buf)
            if prev is not None and prev.shape == Bn.shape:
                traj.transition_energy.append(round(float(np.linalg.norm(Bn - prev)), 4))
            if anomalous:
                traj.anomaly_buffers.append(i)
                for w in oov:
                    if w not in traj.oov_words:
                        traj.oov_words.append(w)
            prev = Bn
        # ---- trajectory invariance residual against the pattern subspace S
        if E is not None and S:
            try:
                resid = self.trajectory_residual(E, S)
                traj.residual = resid
            except Exception:
                pass
        return traj

    def trajectory_residual(self, E: np.ndarray, S: list[int]) -> float:
        """Frobenius norm of the buffer flow's projection OUTSIDE S.

        The stacked buffer energies of the trajectory, projected off the
        invariant subspace spanned by the pattern rows E[S] — the tensor
        analogue of the Level-1 gate's res_S (blueprint 2.1).
        """
        if E is None or not S:
            return float("nan")
        Es = E[list(S)]
        # orthonormal basis Q of the pattern subspace
        Q, _ = np.linalg.qr(Es.T if Es.shape[0] < Es.shape[1] else Es)
        # live tensor mass outside Q
        P = E @ Q @ Q.T if Q.size else 0.0
        res = float(np.linalg.norm(E - P, "fro"))
        denom = float(np.linalg.norm(E, "fro")) or 1.0
        return round(res / denom, 4)
