"""determinism_sentinel — five-seed pinning of the language path.

The computation itself lives in Rust (``DeterminismSentinelPy`` via the
PyO3 binding); the pure-Python fallback plane provides the same API when the
compiled extension is not built.
"""
from __future__ import annotations

from ..kernel._rust import rust  # noqa: F401  (loads nlcl_rust or the fallback)


def check_canonical_hash(fn) -> dict:
    """Run ``fn(seed) -> str`` for seeds 0..4 and report divergence."""
    report = rust().DeterminismSentinelPy.check(fn)
    return report
