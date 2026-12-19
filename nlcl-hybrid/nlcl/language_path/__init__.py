"""NLCL language path — the Language Safety Path of the hybrid AgentOS.

Layers (blueprint §6.3): classifier → rule engine (`_parse_core`, vendored
v5.3, byte-for-byte) → rescue → finalize → QUERY read-only path, wrapped by
the confidence gate, the gated LLM translation path (LAG1–LAG4), the
distillation engine and the failure ledger.
"""
from .classifier import SentenceClass, classify
from .rule_engine import RuleParser, make_parser, parse_core
from .semantic_gate import SemanticGate, SemanticDecision
from .failure_ledger import FailureLedger
from .pipeline import SentencePipeline
from .applier import Interpreter, Outcome
from . import query_operator, rescue, finalize

__all__ = [
    "SentenceClass", "classify", "RuleParser", "make_parser", "parse_core",
    "SemanticGate", "SemanticDecision", "FailureLedger",
    "SentencePipeline", "Interpreter", "Outcome",
    "query_operator", "rescue", "finalize",
]
