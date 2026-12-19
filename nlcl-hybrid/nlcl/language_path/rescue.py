"""rescue — the doubt-only fallback re-parse (politeness stripping / canonicalisation).

Vendored from the v5.3 semantic gate: ``rescue()``, ``rescue_needed()``,
``wordish_key()`` / ``wordish_ops()``.
"""
from __future__ import annotations

from .core.semantic_gate import (  # noqa: F401
    rescue,
    rescue_needed,
    wordish_key,
    wordish_ops,
)

__all__ = ["rescue", "rescue_needed", "wordish_key", "wordish_ops"]
