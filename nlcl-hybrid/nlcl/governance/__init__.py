"""Governance plane: gates, quorum, audit, risk, verification, BRB.

v3.0 adds the unfireable Safety Kernel (Appendix A.6): a separate
process with a structurally unique decision path, signed IPC, and
fail-closed semantics the autonomous agent cannot bypass.
"""
from .gate_service import GovernanceService  # noqa: F401
from .risk_classifier import RiskClassifier  # noqa: F401
from .formal_verifier import FormalVerifier  # noqa: F401
from .big_red_button import BigRedButton  # noqa: F401
from . import meta_testing  # noqa: F401
from ._rust import gates  # noqa: F401
from .safety_kernel import SafetyKernel  # noqa: F401
from .safety_kernel_logic import (kernel_decide, model_check,  # noqa: F401
                                   CAPABILITY_MATRIX, RISK_POLICY,
                                   RESOURCE_LIMITS)
