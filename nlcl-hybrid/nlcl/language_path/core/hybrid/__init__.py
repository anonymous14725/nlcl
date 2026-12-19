"""NLCL v5.3 — the Hybrid English Layer (the "unlimited English" plane).

Architecture (docs/NLCL_Hybrid_AgentOS_v5.3.md):

    sentence -> [v5.1 semantic gate] -> rule core (_parse_core) -> Confidence Gate
                    |                                        |
                                            RULE_CONFIDENT   LLM_REQUIRED
                    |                                        |
                                              LLM Intent Translator (schema +
                    |                          vocabulary lock, temp 0, seed)
                    |                                        |
                                          Symbolic Validator + ONE repair
                    |                                        |
                                          LAG1-LAG4 (LLM-specific gates)
                    |                                        |
                                          execute on live state (same LG path
                    |                       as the rule core)
                                              |
                                    Distillation Engine (queued, gated admission)

The LLM never touches live state (I9): its output is a *candidate* that must
survive schema validation, the vocabulary lock, semantic re-checks and a shadow
execution before anything executes.  Repair is bounded at one attempt (I10) and
the vocabulary is locked to the live registry (I11).

Modules:
    confidence_gate     routing decision (rule path vs LLM path)
    vocabulary_lock      the live registry snapshot the LLM is locked to
    llm_translator      schema-constrained translation + bounded repair
    symbolic_validator  IR validation (schema, ops, references)
    llm_gates           LAG1-LAG4
    distillation        LLM -> rule distillation proposals (gated)
    metrics             routing/translation/success rates
"""
from .confidence_gate import RoutingDecision, decide, tier, THRESHOLDS
from .vocabulary_lock import VocabularyLock
from .llm_translator import LLMTranslation, LLMTranslator, MockBackend
from .symbolic_validator import ValidationReport, validate
from .llm_gates import lag1_determinism, lag2_schema, lag3_semantic, lag4_compatibility
from .distillation import DistillationEngine
from .metrics import HybridMetrics

__all__ = [
    "RoutingDecision", "decide", "tier", "THRESHOLDS",
    "VocabularyLock", "LLMTranslation", "LLMTranslator", "MockBackend",
    "ValidationReport", "validate",
    "lag1_determinism", "lag2_schema", "lag3_semantic", "lag4_compatibility",
    "DistillationEngine", "HybridMetrics",
]
