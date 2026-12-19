"""Shared fixtures: every test file runs against the ACTIVE backend
(nlcl_rust or the pure-Python fallback) so both planes stay equivalent.

`_isolated_kernel_gate` (autouse) keeps the process-wide Safety-Kernel
gate clean between tests: boot() installs its kernel there and a halted
one must never leak into the next test's fail-closed path.
"""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def backend_name():
    from nlcl.kernel._rust import backend
    return backend()


@pytest.fixture()
def rust():
    from nlcl.kernel._rust import rust
    return rust()


@pytest.fixture()
def tmp_home(tmp_path):
    return str(tmp_path / "nlcl-home")


@pytest.fixture()
def pipeline(tmp_home):
    from nlcl.language_path import SentencePipeline
    return SentencePipeline(tmp_home)


@pytest.fixture(autouse=True)
def _isolated_kernel_gate():
    """Nothing a test does to the shared Safety-Kernel gate leaks into
    the next test (stale/halted kernels poison fail-closed paths)."""
    from nlcl.governance import enforcement
    enforcement.clear_shared_kernel()
    yield
    enforcement.clear_shared_kernel()
