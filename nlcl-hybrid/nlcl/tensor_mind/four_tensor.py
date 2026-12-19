"""4-Tensor Attention — Layer 4, the Tensor Mind (v9.0 §3, Layer 4).

The planner represents the system's state as a 4-dimensional tensor

    S in R^{B x P x F x T}
      B — batch: the agents/plan candidates being coordinated
      P — position: the steps of the plan window
      F — semantic fiber: what kind of thing each step is
      T — temporal-context fiber: when in the schedule it happens

and performs ONE softmax attention over the whole window: the query is
the goal embedding, the keys are the (F,T) slices of every position, and
the values are the step features.  The result is a relevance-weighted
ranking of the steps — the plan — plus per-step confidences.

This is a real attention computation (numpy): dot-product scores, one
softmax over the flattened window, weighted value aggregation.  No
transformer dependency, no torch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plan:
    """Attention-derived plan: ranked steps with confidences."""
    goal: str
    steps: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    attention_shape: tuple = (0, 0, 0, 0)

    def to_dict(self) -> dict:
        return {"goal": self.goal, "steps": self.steps,
                "confidences": [round(c, 4) for c in self.confidences],
                "attention_shape": list(self.attention_shape)}

    def lines(self) -> list[str]:
        out = [f"plan for '{self.goal}' (4-tensor attention "
               f"{self.attention_shape}):"]
        for s, c in zip(self.steps, self.confidences):
            out.append(f"  [{c:.3f}] {s}")
        return out


class FourTensorPlanner:
    """Thinks in tensor space: state in, ranked plan out."""

    def __init__(self, seed: int = 5):
        self.rng = np.random.default_rng(seed)
        self._emb: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------- embed
    def embed(self, text: str, dim: int = 16) -> np.ndarray:
        """Deterministic feature embedding for a step/goal description."""
        if text not in self._emb:
            h = np.zeros(dim)
            for tok in text.lower().split():
                v = np.frombuffer(
                    abs(hash((tok, self.rng.integers(0, 1 << 30)))).to_bytes(
                        8, "little"), dtype=np.uint8).astype(float)
                h += np.resize(v, dim)
            n = np.linalg.norm(h)
            self._emb[text] = h / n if n else h
        return self._emb[text]

    # --------------------------------------------------------- attention
    def attend(self, state: np.ndarray, goal: str) -> tuple[np.ndarray, np.ndarray]:
        """One softmax attention of the goal query over the (P,F,T) window.

        state: (B, P, F, T) tensor of step features (B agents share the
        window).  Returns (weights (B,P), aggregated values (B,F,T)).
        """
        B, P, F, T = state.shape
        q = self.embed(goal, dim=F)                          # (F,)
        # keys: every position's (F,T) slice, compared through the fiber
        # axis -> scores (B, P)
        keys = state.transpose(0, 1, 3, 2)                   # (B,P,T,F)
        scores = np.einsum("bptf,f->bp", keys, q) / np.sqrt(F)
        w = np.exp(scores - scores.max(axis=1, keepdims=True))
        w = w / w.sum(axis=1, keepdims=True)                 # softmax over P
        # values: the full slices, weighted by attention
        vals = np.einsum("bp,bpft->bft", w, state)
        return w, vals

    # -------------------------------------------------------------- plan
    def plan(self, goal: str, steps: list[str], agents: list[str] | None = None,
             semantic_fibers: int = 4, temporal_contexts: int = 3) -> Plan:
        """Build the 4-tensor state for a candidate step list and attend."""
        agents = agents or ["solo"]
        B, P = len(agents), len(steps)
        state = np.zeros((B, P, semantic_fibers, temporal_contexts))
        for p, step in enumerate(steps):
            e = self.embed(step, dim=semantic_fibers)
            for b in range(B):
                for t in range(temporal_contexts):
                    state[b, p, :, t] = e * (1.0 - 0.12 * t)  # temporal decay
        w, _ = self.attend(state, goal)
        order = np.argsort(-w[0])                            # first agent's view
        return Plan(goal=goal,
                    steps=[steps[i] for i in order],
                    confidences=[float(w[0][i]) for i in order],
                    attention_shape=(B, P, semantic_fibers, temporal_contexts))
