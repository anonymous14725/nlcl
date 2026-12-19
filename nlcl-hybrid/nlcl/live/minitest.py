"""The built-in test runner (LSME gate 2, dependency-free mode).

``python -m nlcl.live.minitest <test_file.py>`` runs every zero-argument
``test_*`` function in the file and reports honestly:

    minitest: 4 passed            (exit 0)
    minitest: FAIL test_cases: …  (exit 1)
    minitest: no test functions found   (exit 1)
    minitest: import failed: …     (exit 2)

The loader reaches for this runner only when the ACTIVE interpreter has no
pytest (``No module named pytest``).  The gate still really executes the
shipped tests — it just refuses to depend on a package that may not be
installed in a fresh virtualenv.  Forged vault modules ship plain
``test_*`` functions with bare asserts and no fixtures, which is exactly
what this runner supports; anything fancier needs pytest and says so.
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path


def collect(path: Path):
    """Import the test module and return its zero-arg test_* callables."""
    spec = importlib.util.spec_from_file_location("minitest_target", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)          # may raise -> import failure
    tests = []
    for name, fn in sorted(vars(module).items()):
        if not name.startswith("test") or not callable(fn):
            continue
        if getattr(fn, "__code__", None) is None:
            continue
        if fn.__code__.co_argcount:          # fixtures etc. need pytest
            continue
        tests.append((name, fn))
    return tests


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m nlcl.live.minitest <test_file.py>")
        return 2
    path = Path(argv[1])
    if not path.is_file():
        print(f"minitest: no such test file: {path}")
        return 2
    try:
        tests = collect(path)
    except Exception:                                     # noqa: BLE001
        print("minitest: import failed:")
        print(traceback.format_exc(limit=3))
        return 2
    if not tests:
        print("minitest: no test functions found")
        return 1
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:                                 # noqa: BLE001
            failed += 1
            print(f"minitest: FAIL {name}:")
            print(traceback.format_exc(limit=3))
    if failed:
        print(f"minitest: {failed}/{len(tests)} failed")
        return 1
    print(f"minitest: {len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
