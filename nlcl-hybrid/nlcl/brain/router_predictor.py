"""Router Predictor — Countermeasure 1 (Appendix A.2.4).

A tiny surrogate that predicts the NEXT layer's expert selection from the
current layer's routing distribution, the token's hidden state, and a
one-hot of the layer index (each MoE layer has its own routing map, so
the head must know which layer it is forecasting for).  It is trained
ONLINE on the router's own decisions with softmax cross-entropy SGD.

Architecture: one linear head per layer over [prev_probs, hidden] —
the minimal sufficient surrogate, because the true next-layer logits are
themselves a linear map of those features; the head converges to the
router's behaviour quickly and stays far below the 10 MB bound (A.2.4),
never competing with the experts for VRAM.

Its rolling top-1 accuracy drives the adaptive prefetch depth (A.2.4):

  accuracy >= 0.95  ->  prefetch top-1
  accuracy >= 0.80  ->  prefetch top-2
  below that        ->  prefetch top-3 (and the streamer's latency
                        budget falls back to synchronous, A.2.8)
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

MAX_WEIGHT_BYTES = 10 * 1024 * 1024      # the "<10 MB" bound of A.2.4


@dataclass
class PredictorReport:
    """The live predictor card shown in the Glass Box (A.2.5)."""
    input_dim: int = 0
    output_dim: int = 0
    weight_bytes: int = 0
    top1_accuracy: float = 0.0
    window_size: int = 0
    samples_seen: int = 0
    last_retrain: str = ""
    depth_recommendation: int = 1

    def to_dict(self) -> dict:
        return {
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "weight_bytes": self.weight_bytes,
            "top_k_accuracy": round(self.top1_accuracy, 4),
            "window": self.window_size, "samples": self.samples_seen,
            "last_retrain": self.last_retrain,
            "prefetch_depth": self.depth_recommendation,
        }


class RouterPredictor:
    """Per-layer linear heads, trained online, evaluated on a rolling window.

    observe(layer, prev_probs, hidden, next_top) records and lazily trains;
    topk(layer, prev_probs, hidden, k) predicts; score() feeds the rolling
    window whose accuracy the prefetch depth is derived from.
    """

    def __init__(self, hidden_dim: int, num_experts: int,
                 num_layers: int = 8, lr: float = 0.15,
                 train_every: int = 16, eval_window: int = 1024,
                 seed: int = 7):
        self.hidden_dim, self.num_experts = hidden_dim, num_experts
        self.num_layers = num_layers
        self.in_dim = hidden_dim + num_experts
        self.lr = lr
        self.train_every = max(1, int(train_every))
        self.eval_window = max(16, int(eval_window))
        rng = np.random.default_rng(seed)
        # one (W, b) head per layer transition: predicts routing of layer
        # l+1 while layer l computes; index l in [0, num_layers)
        self.heads = {
            l: (rng.normal(0, 0.05, (num_experts, self.in_dim)),
                np.zeros(num_experts))
            for l in range(num_layers)
        }
        self._buf: dict[int, tuple[list, list]] = {l: ([], []) for l in self.heads}
        self._hits = 0
        self._evals = 0
        self._recent: deque = deque(maxlen=self.eval_window)
        self.samples_seen = 0
        self.last_retrain = ""
        self._gen = rng
        self.weight_bytes = sum(w.nbytes + b.nbytes
                                for w, b in self.heads.values())
        if self.weight_bytes > MAX_WEIGHT_BYTES:            # pragma: no cover
            raise ValueError("router predictor exceeds the 10 MB bound")

    # ---------------------------------------------------------------- train
    def _train_head(self, layer: int, X: np.ndarray, Y: np.ndarray) -> float:
        W, b = self.heads[layer]
        logits = X @ W.T + b
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        P = e / e.sum(axis=1, keepdims=True)
        n = len(X)
        loss = -np.log(np.clip(P[np.arange(n), Y], 1e-9, None)).mean()
        G = P
        G[np.arange(n), Y] -= 1.0                  # dL/dlogits (softmax+CE)
        W -= self.lr * (G.T @ X) / n               # in-place SGD step
        b -= self.lr * G.mean(axis=0)
        return float(loss)

    def observe(self, layer: int, prev_probs: np.ndarray, hidden: np.ndarray,
                next_top: list[int]) -> None:
        """Record one routing event for this layer; retrain when full."""
        x = np.concatenate([np.asarray(prev_probs, dtype=np.float64).ravel(),
                            np.asarray(hidden, dtype=np.float64).ravel()])
        xs, ys = self._buf[layer]
        xs.append(x)
        ys.append(int(next_top[0]))
        self.samples_seen += 1
        if len(xs) >= self.train_every:
            # one SGD step per batch; keep the newest half as replay so
            # consecutive batches overlap (fast online convergence)
            self._train_head(layer, np.vstack(xs), np.array(ys))
            self.last_retrain = time.strftime("%Y-%m-%dT%H:%M:%S")
            cut = len(xs) // 2
            self._buf[layer] = (xs[cut:], ys[cut:])

    # --------------------------------------------------------------- predict
    def predict(self, layer: int, prev_probs: np.ndarray,
                hidden: np.ndarray) -> np.ndarray:
        W, b = self.heads[layer]
        x = np.concatenate([np.asarray(prev_probs, dtype=np.float64).ravel(),
                            np.asarray(hidden, dtype=np.float64).ravel()])
        logits = W @ x + b
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def topk(self, layer: int, prev_probs: np.ndarray, hidden: np.ndarray,
             k: int) -> list[int]:
        p = self.predict(layer, prev_probs, hidden)
        return list(np.argsort(p)[::-1][:k])

    # ---------------------------------------------------------------- report
    def score(self, layer: int, prev_probs: np.ndarray, hidden: np.ndarray,
              next_top: list[int]) -> bool:
        """Rolling top-1 evaluation used by the acceptance test A.2.7."""
        hit = int(self.topk(layer, prev_probs, hidden, 1)[0]) == int(next_top[0])
        self._evals += 1
        self._hits += int(hit)
        self._recent.append(hit)
        return hit

    def _recent_prune(self, window: int) -> None:
        """Keep the rolling window bounded (called by the streamer)."""
        while len(self._recent) > window:
            self._recent.popleft()

    def top1_accuracy(self) -> float:
        """Accuracy over the last `eval_window` scored tokens (rolling)."""
        if not self._recent:
            return 0.0
        return sum(self._recent) / len(self._recent)

    def rolling_top1_accuracy(self) -> float:
        if self._evals == 0:
            return 0.0
        return self._hits / self._evals

    def recommended_depth(self) -> int:
        """Adaptive prefetch depth (A.2.4): top-1 when >=0.95, top-3 when
        <0.80, otherwise top-2."""
        acc = self.top1_accuracy()
        if len(self._recent) < self.eval_window // 4:
            return 3                              # cold start: be safe
        if acc >= 0.95:
            return 1
        if acc >= 0.80:
            return 2
        return 3

    def report(self) -> PredictorReport:
        return PredictorReport(
            input_dim=self.in_dim,
            output_dim=self.num_experts,
            weight_bytes=self.weight_bytes,
            top1_accuracy=self.top1_accuracy(),
            window_size=len(self._recent),
            samples_seen=self.samples_seen,
            last_retrain=self.last_retrain,
            depth_recommendation=self.recommended_depth(),
        )
