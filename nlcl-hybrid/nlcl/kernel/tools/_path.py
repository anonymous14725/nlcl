"""Path scoping for the tool layer: writes never escape the node home.

Reads may target absolute paths anywhere (read-only mounts in the container
sense); writes and creations must stay inside the node workspace root, which
is ``NLCL_HOME/workspace`` when set, else ``~/.nlcl/workspace``.  Every escape
attempt raises PermissionError and lands in the trace.
"""
from __future__ import annotations

import os
from pathlib import Path


def workspace_root() -> Path:
    root = os.environ.get("NLCL_HOME")
    return Path(root).expanduser() / "workspace" if root \
        else Path.home() / ".nlcl" / "workspace"


def safe_path(path: str, create: bool = False) -> Path:
    """Resolve `path`; refuse write-mode escapes from the workspace root."""
    p = Path(os.path.expandvars(str(path or ""))).expanduser()
    root = workspace_root().resolve()
    if p.is_absolute():
        target = p.resolve() if p.exists() else p
        if create and not str(target).startswith(str(root)):
            raise PermissionError(
                f"path escapes the node workspace ({root}): {path}")
        return p
    target = (root / p).resolve()
    if create and not str(target).startswith(str(root)):
        raise PermissionError(
            f"path escapes the node workspace ({root}): {path}")
    if not target.exists():
        return target
    return target
