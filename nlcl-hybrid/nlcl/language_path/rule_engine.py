"""rule_engine — the offline NLCL rule core (byte-for-byte v5.3 parser).

The RuleParser, RewriteTable, frames and the deterministic fuzzy layer are
NOT reimplemented here: they are vendored unchanged under
``nlcl/language_path/core/`` (the v5.3 files), and this module is the
blueprint's named facade over them.
"""
from __future__ import annotations

from .core.parser import ParseResult, RuleParser, RewriteTable, apply_rewrites  # noqa: F401
from .core.tokens import Vocabulary  # noqa: F401


def make_parser(vocab: Vocabulary | None = None, modules: dict | None = None) -> RuleParser:
    """A parser bound to the offline vocabulary (modules dict may be empty)."""
    vocab = vocab or Vocabulary()
    return RuleParser(vocab, modules or {})


def parse_core(parser: RuleParser, sentence: str, state, tier: int = 2):
    """The single entry point of the rule core: text -> ParseResult."""
    return parser._parse_core(sentence, state, tier)
