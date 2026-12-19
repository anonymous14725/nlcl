"""State recovery on boot: last verified snapshot, else cold-start from the chain."""
from __future__ import annotations

import json
from pathlib import Path


def recover_state(state_dir: str | Path, snapshot_manager=None) -> dict | None:
    """Try the last snapshot; else return None so the boot falls back to a
    cold-start replay of the audit chain."""
    sm = snapshot_manager
    if sm is None:
        from ..kernel._rust import rust
        sm = rust().PySnapshotManager(str(Path(state_dir) / "snapshots"))
    # a synthetic agent id namespace: the kernel stores one snapshot per agent;
    # the "project" agent is the language-path state
    snap = sm.load("00000000-0000-0000-0000-000000000000")
    if snap is not None:
        try:
            return json.loads(json.dumps(snap)) if isinstance(snap, dict) else None
        except (TypeError, ValueError):
            return None
    return None
