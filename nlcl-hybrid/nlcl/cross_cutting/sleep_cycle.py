"""Sleep cycle: idle-time housekeeping (sweep, checkpoint, compaction)."""
from __future__ import annotations

import time


class SleepCycle:
    def __init__(self, data_governance=None, disaster_recovery=None):
        self.dg = data_governance
        self.dr = disaster_recovery
        self.last_cycle = 0.0
        self.log: list[dict] = []

    def should_sleep(self, idle_s: float) -> bool:
        return idle_s > 60

    def cycle(self, state: dict | None = None) -> list[str]:
        did = []
        if self.dg is not None:
            did += self.dg.sweep()
        if self.dr is not None and state is not None:
            p = self.dr.checkpoint(state)
            if p:
                did.append("checkpoint")
        self.last_cycle = time.time()
        self.log.append({"ts": self.last_cycle, "did": did})
        return did
