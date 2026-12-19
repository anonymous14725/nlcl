"""semantic_gate — the three-layer language safety gate (blueprint §6.3).

classify → rule core (`_parse_core`, byte-for-byte v5.3) → rescue → finalize,
with the QUERY read-only path for questions. The v5.3 implementation already
integrates these layers inside ``RuleParser.parse`` (classify runs on the
normalized sentence, then the untouched rule core, then the doubt-only rescue
re-read, then SET calibration) — this orchestrator is the blueprint's named
facade over exactly that flow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .classifier import SentenceClass, classify
from .rule_engine import RuleParser


@dataclass
class SemanticDecision:
    classification: SentenceClass
    parse_result: object | None = None
    operations: list = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    query_answered_read_only: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return bool(self.refusals) or (not self.operations and not self.query_answered_read_only)


class SemanticGate:
    """Per-sentence safety decision. Pure; owns no mutable state."""

    def __init__(self, parser: RuleParser, modules: dict | None = None):
        self.parser = parser
        self.modules = modules or {}

    def parse(self, sentence: str, state) -> SemanticDecision:
        # the v5.3 safety-gated parse: normalize -> classify (questions are
        # ANSWERED, negated/hypothetical refused) -> rule core -> rescue ->
        # finalize, all inside parser.parse()
        pr = self.parser.parse(sentence, state)
        ops = list(pr.ops) if pr is not None else []
        refusals = list(pr.errors) if pr is not None else ["could not parse the sentence"]
        notes = list(pr.notes) if pr is not None else []
        answered = any(getattr(o, "action", "") == "QUERY" for o in ops)
        cls = classify(self.parser.normalize(sentence))
        return SemanticDecision(cls, pr, ops, refusals, answered, notes)
