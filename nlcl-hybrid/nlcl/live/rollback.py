"""The Rollback Controller (LSME §9): undo is a first-class operation."""
from __future__ import annotations

import time

from .swap import SwapRecord


class RollbackWindowExpired(PermissionError):
    pass


class RollbackController:
    def __init__(self, supervisor, router, vault, history: dict[str, list[SwapRecord]],
                 audit_sink=None):
        self.supervisor = supervisor
        self.router = router
        self.vault = vault
        self.history = history                       # shared with SwapManager
        self.audit = audit_sink or (lambda e: None)

    def can_rollback(self, agent_name: str) -> bool:
        last = self.history.get(agent_name, [])
        return bool(last and last[-1].rollback_deadline
                    and time.time() < last[-1].rollback_deadline)

    def rollback(self, agent_name: str, reason: str) -> bool:
        """Restore the previous version of an agent (within the window)."""
        if not self.can_rollback(agent_name):
            raise RollbackWindowExpired(
                f"no active rollback window for '{agent_name}'")
        last = self.history[agent_name][-1]
        # 1. respawn the old code if it is still in the vault
        old = self.supervisor.current(agent_name)
        if old is None or old.version == last.to_version:
            prev_code = self._previous_code(agent_name, last)
            if prev_code is not None:
                self.supervisor.spawn_version(agent_name, prev_code,
                                               last.from_version)
        # 2. switch the router to the old version
        self.router.rollback(agent_name, last.from_version)
        # 3. destroy the promoted version
        self.supervisor.destroy_version(agent_name, last.to_version)
        # 4. archive the failed file (evidence is kept, never deleted)
        if last.vault_path:
            self.vault.archive(last.vault_path, reason=reason)
            self.vault.mark_swap(last.vault_path, "rolled_back")
        # 5. record
        self.audit({"type": "rollback", "agent": agent_name,
                    "from_version": last.to_version,
                    "to_version": last.from_version, "reason": reason})
        return True

    def _previous_code(self, agent_name: str, last: SwapRecord):
        """Look for the .prev backup or an earlier vault file of this agent."""
        if last.vault_path:
            prev = self.vault.path_of(last.vault_path).with_suffix(".py.prev")
            if prev.exists():
                return prev
            arch = self.vault.archive_dir
            if arch.is_dir():
                cands = sorted(arch.glob(f"*-{last.vault_path.split('/')[-1]}"))
                if cands:
                    return cands[-1]
        rt = self.supervisor.versions(agent_name)
        for rt_v in rt:
            if rt_v.version == last.from_version:
                return rt_v.code_path
        return None
