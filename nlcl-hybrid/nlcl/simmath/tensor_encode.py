"""Tensor Encoder — Layer 5 -> Layer 4 (v9.0 §3, Layers 4-5).

Simulation trajectories and symbolic results are encoded as tensors the
Tensor Mind can attend over: every step becomes a position, features
become semantic fibers, and the encoder tags temporal context — the same
(B, P, F, T) shape the 4-Tensor planner expects.
"""
from __future__ import annotations

import numpy as np


def encode_trajectory(trajectory: list[list[float]], fibers: int = 4,
                      temporal_contexts: int = 3) -> np.ndarray:
    """(steps) -> (1, P, F, T): positions = steps, fibers = the trajectory
    dims padded/truncated to `fibers`, contexts = time decay views."""
    P = max(len(trajectory), 1)
    F, T = fibers, temporal_contexts
    out = np.zeros((1, P, F, T))
    for p, row in enumerate(trajectory[:P]):
        row = list(row)[:F] or [0.0]
        for f, v in enumerate(row):
            for t in range(T):
                out[0, p, f, t] = float(v) * (1.0 - 0.12 * t)
    # normalise per-fiber so attention scores are comparable
    mag = np.abs(out).max(axis=(1, 3), keepdims=True)
    mag[mag == 0] = 1.0
    return out / mag


def encode_expression(result) -> np.ndarray:
    """A symbolic result encoded as a small tensor: the parsed coefficients
    become a semantic fiber."""
    coeffs = []
    if hasattr(result, "simplified"):
        import re
        for m in re.finditer(r"(-?\d+(?:\.\d+)?)\*?x?\*?\*?(\d+)?",
                             result.simplified.replace(" ", "")):
            c = float(m.group(1))
            coeffs.append(c)
    arr = np.array(coeffs[:8] or [0.0])
    out = np.zeros((1, 1, 8, 3))
    out[0, 0, :len(arr), :] = arr[:, None]
    return out
