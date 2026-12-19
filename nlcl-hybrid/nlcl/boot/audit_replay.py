"""Audit replay on boot: the chain must verify before evolution is allowed."""
from __future__ import annotations


def replay_audit(audit_chain) -> tuple[bool, str | None]:
    """Fail-closed: any broken link or invalid signature refuses the boot."""
    err = audit_chain.replay_error() if hasattr(audit_chain, "replay_error") else None
    if err is None and not audit_chain.replay():
        err = "audit chain replay returned false"
    return (err is None), err


def cold_start_rebuild(audit_chain, on_leaf) -> int:
    """Rebuild admitted state from the chain alone (cold start)."""
    count = 0
    for leaf in getattr(audit_chain, "leaves", []) or []:
        try:
            if leaf.get("verdict") == "admitted":
                on_leaf(leaf)
                count += 1
        except Exception:                                  # noqa: BLE001
            continue
    return count
