"""Disaster recovery: snapshot cadence + recovery points."""
from __future__ import annotations


class DisasterRecovery:
    def __init__(self, state_dir: str, interval_s: int = 300):
        self.state_dir = state_dir
        self.interval = interval_s
        self.recovery_points: list[str] = []

    def checkpoint(self, state: dict) -> str | None:
        from ..kernel._rust import rust
        import time
        sm = rust().PySnapshotManager(self.state_dir)
        snap = {"agent_id": "00000000-0000-0000-0000-000000000000",
                "seq": int(time.time()), "content_hash": str(hash(str(state)) & 0xffffffffffff),
                "state": state, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
        p = sm.save(snap)
        self.recovery_points.append(p)
        return p

    def latest(self) -> dict | None:
        from ..kernel._rust import rust
        sm = rust().PySnapshotManager(self.state_dir)
        return sm.load("00000000-0000-0000-0000-000000000000")

    def rpo_seconds(self) -> int:
        return self.interval
