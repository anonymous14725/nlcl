"""finalize — post-parse calibration of every SET op (recover / correct / refuse).

Vendored from the v5.3 semantic gate: glued-key recovery, near-miss property
correction, entity fuzzy resolution, unknown-key refusal with reasons.
"""
from __future__ import annotations

from .core.semantic_gate import finalize as _finalize, damerau, _fuzzy_match  # noqa: F401


def finalize(res, state, modules: dict | None = None) -> None:
    """Calibrate every SET op in place; refuse-with-reason what cannot be read."""
    _finalize(res, state, modules or {})


__all__ = ["finalize", "damerau"]
