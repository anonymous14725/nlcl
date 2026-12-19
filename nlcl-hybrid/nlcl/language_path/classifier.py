"""classifier — whole-sentence pre-classification (QUESTION / NEGATED / HYPOTHETICAL / COMMAND).

Vendored from the v5.3 semantic gate (unchanged regexes and decision order).
"""
from __future__ import annotations

from enum import Enum

from .core.semantic_gate import classify as _classify


class SentenceClass(str, Enum):
    COMMAND = "COMMAND"
    QUESTION = "QUESTION"
    NEGATED = "NEGATED"
    HYPOTHETICAL = "HYPOTHETICAL"


def classify(text: str) -> SentenceClass:
    return SentenceClass(_classify(text))
