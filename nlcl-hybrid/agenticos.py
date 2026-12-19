#!/usr/bin/env python3
"""AgenticOS — the standalone NLCL launcher.

Run the NLCL hybrid AgentOS as a *program*, not as `python -m nlcl`:

    AgenticOS                # interactive REPL (profile mid)
    AgenticOS boot           # POST + login + autonomous cycle
    AgenticOS web            # the Glass Box Workbench (HTTP+SSE)
    ...

This file needs nothing installed: it puts its own directory on sys.path
(so the `nlcl` package ships next to it) and enters the same CLI
(`nlcl.__main__:main`).  On Windows use `AgenticOS.bat`; on Unix use
`./agenticos` or `python3 agenticos.py`.  After `pip install .` the same
entry point is installed as the `AgenticOS` console script, so all three
paths run identical code.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv: list[str] | None = None) -> int:
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    try:
        from nlcl.__main__ import main as nlcl_main
    except ImportError as e:                               # pragma: no cover
        sys.stderr.write(
            f"AgenticOS: cannot import the nlcl package from {_HERE}: {e}\n"
            "  install dependencies first:  pip install numpy pynacl\n"
            "  or install everything:       pip install .\n")
        return 2
    return nlcl_main(argv)


if __name__ == "__main__":
    sys.exit(main())
