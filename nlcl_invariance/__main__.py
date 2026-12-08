"""python -m nlcl_invariance — the three-level autonomy layer for NLCL.

    python -m nlcl_invariance            # run the full invariance benchmark
    python -m nlcl_invariance gate       # Level-1 gate demo on a sample IR
    python -m nlcl_invariance discover   # Level-2 discovery demo
    python -m nlcl_invariance selftest   # quick self-check of the three levels
    python -m nlcl_invariance autonomy   # scripted scenario showcase (default:
                                         # adversarial-world; --all, --scenario
                                         # NAME, --list)
    python -m nlcl_invariance autonomy -i [--seed NAME]
                                         # LIVE loop: type your own NLCL
                                         # sentences, the three levels decide
                                         # each one (":help" inside)
"""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    cmd = args[0] if args else "bench"
    rest = args[1:]
    if cmd == "bench":
        from .benchmark.run import main as m
        return m(rest)
    if cmd == "gate":
        from .demos import gate_demo
        return gate_demo(rest)
    if cmd == "discover":
        from .demos import discover_demo
        return discover_demo(rest)
    if cmd == "selftest":
        from .demos import selftest
        return selftest(rest)
    if cmd == "autonomy":
        from .demos import autonomy_demo
        return autonomy_demo(rest)
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
