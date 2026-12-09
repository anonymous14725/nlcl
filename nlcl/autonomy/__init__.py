"""nlcl.autonomy — the three-level autonomy layer, built INTO the nlcl package.

Implements the "Three-Level Autonomy Architecture for NLCL based on Semantic
and Syntactic Tensor Tokens": NLCL's symbolic core is NOT rewritten, only
instrumented.  `python -m nlcl` boots the live gate by default; this module
exposes the layer's API for programs that want it directly.

    Level 1  self_maintaining_gate   runtime invariance gate  (levels/level1_gate.py)
    Level 2  self_restructure        invariant-subspace discovery via ordered Schur
                                     + Krylov  (levels/level2_restructure.py)
    Level 3  self_modify_operator    constrained operator self-modification
                                     (levels/level3_modify.py)

plus the syntactic guardrail (type system, Section 5), the invariance
transparency matrix (Section 4) and the benchmark suite (Section 6).

Dependencies: numpy, scipy (schur).  networkx is used for the SCC baseline
when available.  The core linear-algebra layer works on plain arrays.
"""
from .core.residual import invariance_residual, retention
from .core.semantic_tensor import SemanticTensor, build_projection, from_state
from .core.operators import SemanticOperator, compose_operators
from .guardrail.signatures import OPERATOR_SIGNATURES, ROLES, ROLE_INDEX
from .guardrail.syntactic_guard import SyntacticGuardrail
from .levels.level1_gate import self_maintaining_gate
from .levels.level2_restructure import self_restructure, krylov_subspace, pattern_entities
from .levels.level3_modify import self_modify_operator
from .transparency.matrix import invariance_transparency_matrix, transparency_report

__version__ = "0.2.0"

__all__ = [
    "SemanticTensor", "from_state", "build_projection", "SemanticOperator",
    "compose_operators", "invariance_residual", "retention",
    "OPERATOR_SIGNATURES", "ROLES", "ROLE_INDEX", "SyntacticGuardrail",
    "self_maintaining_gate", "self_restructure", "krylov_subspace",
    "pattern_entities", "self_modify_operator",
    "invariance_transparency_matrix", "transparency_report",
    "__version__",
]
