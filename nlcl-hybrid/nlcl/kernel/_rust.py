"""The Rust boundary of the hybrid AgentOS.

Tries the compiled PyO3 extension ``nlcl_rust`` first; when it is not built,
the pure-Python fallback plane (``nlcl/_py_fallback``) provides the same
classes and method signatures, so every plane above runs unchanged.  The
Rust core is the production hot path; the fallback is correctness-first
(same hashes per backend, real Ed25519 via PyNaCl, same fail-closed rules)
and is clearly reported through ``BACKEND``.
"""
from __future__ import annotations

import os

_BACKEND = None
_MODULE = None


def _load():
    global _BACKEND, _MODULE
    if _MODULE is not None:
        return _MODULE
    if os.environ.get("NLCL_NO_RUST", "") != "1":
        try:
            import nlcl_rust  # noqa: F401  (the compiled extension)
            _MODULE, _BACKEND = nlcl_rust, "rust"
            return _MODULE
        except ImportError:
            pass
    from .. import _py_fallback
    _MODULE, _BACKEND = _py_fallback, "python-fallback"
    return _MODULE


def rust():
    """The active backend module (nlcl_rust or the fallback)."""
    return _load()


def backend() -> str:
    _load()
    return _BACKEND or "python-fallback"


from .lifecycle_manager import LifecycleManager, AgentManifest, AgentState  # noqa: F401,E402
from .health_monitor import HealthMonitor  # noqa: F401,E402
from .security_policy import SecurityPolicy  # noqa: F401,E402
from .observability_analyzer import ObservabilityAnalyzer  # noqa: F401,E402

__all__ = [
    "rust", "backend",
    "LifecycleManager", "AgentManifest", "AgentState",
    "HealthMonitor", "SecurityPolicy", "ObservabilityAnalyzer",
]
