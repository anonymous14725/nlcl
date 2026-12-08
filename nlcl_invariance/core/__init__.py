"""Core: semantic tensors, operators, invariance residual (Sections 2 and 3.2)."""
from .semantic_tensor import SemanticTensor, from_state, build_projection, tensor_pair
from .operators import SemanticOperator, compose_operators, fit_family_models, FAMILY_DEFAULTS
from .residual import invariance_residual, retention

__all__ = [
    "SemanticTensor", "from_state", "build_projection", "tensor_pair",
    "SemanticOperator", "compose_operators", "fit_family_models", "FAMILY_DEFAULTS",
    "invariance_residual", "retention",
]
