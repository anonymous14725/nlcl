"""LiveEnvironment: the whole LSME wired together (LSME §19 module map).

boot() builds one of these and the workbench/REPL share it:
  vault -> watcher -> loader (8 gates) -> swap manager -> canary router
  supervisor owns every agent process; rollback is first-class.
"""
from __future__ import annotations

from pathlib import Path

from .loader import ModuleLoader
from .rollback import RollbackController
from .router import CanaryRouter
from .supervisor import AgentSupervisor
from .swap import SwapManager
from .trace import TraceHub
from .vault import CodeVault
from .watcher import FileWatcher


class LiveEnvironment:
    def __init__(self, home: Path | str, state, capability_checker=None,
                 audit_sink=None, hub: TraceHub | None = None,
                 canary_weight: float = 0.05,
                 monitoring_window_s: float = 24 * 3600.0,
                 watch: bool = True):
        self.home = Path(home)
        self.hub = hub or TraceHub()
        self.state = state
        self.audit = audit_sink or (lambda e: self.hub.emit(
            "vault", "audit", e) if e.get("type") else None)
        self.vault = CodeVault(self.home / "evolved",
                               capability_checker=capability_checker,
                               audit_sink=audit_sink)
        self.loader = ModuleLoader(self.vault, state, self.home,
                                   audit_sink=audit_sink)
        self.supervisor = AgentSupervisor(audit_sink=audit_sink)
        self.router = CanaryRouter()
        self.swap = SwapManager(self.supervisor, self.router, self.vault,
                                audit_sink=audit_sink)
        self.rollback_ctl = RollbackController(self.supervisor, self.router,
                                               self.vault, self.swap.history,
                                               audit_sink=audit_sink)
        self.canary_weight = canary_weight
        self.monitoring_window_s = monitoring_window_s
        self.watcher = FileWatcher(self.vault.root, self._on_vault_change) \
            if watch else None
        if watch:
            self.watcher.start()

    # ------------------------------------------------------------- the live flow
    def _on_vault_change(self, event):
        """Watcher sees a new vault file -> validate -> propose the swap.

        Companion test files (test_<module>.py) are the module's gate-2
        evidence, not loadable modules of their own — they are validated
        together with the module they ship with."""
        if event.kind not in ("created", "modified") \
                or not event.rel_path.endswith(".py") \
                or Path(event.rel_path).name.startswith("test_"):
            return
        self.hub.emit("vault", "watch_event", {"path": event.rel_path,
                                                "kind": event.kind})
        try:
            result = self.loader.validate(event.rel_path)
        except Exception as e:                                  # noqa: BLE001
            self.hub.emit("vault", "validate_error",
                          {"path": event.rel_path, "error": str(e)[:200]})
            return
        for ln in result.lines():
            self.hub.emit("vault", "gate", {"path": event.rel_path,
                                             "verdict": ln})
        if result.passed:
            proposal = self.swap.propose_swap(
                event.rel_path, canary_weight=self.canary_weight,
                monitoring_window_s=self.monitoring_window_s)
            if proposal is not None:
                self.hub.emit("swap", "canary_started",
                              {"agent": proposal.agent_name,
                               "proposal": proposal.proposal_id,
                               "from": proposal.from_version,
                               "to": proposal.to_version,
                               "weight": proposal.canary_weight})
        else:
            self.hub.emit("swap", "rejected",
                          {"path": event.rel_path,
                           "failed": [c.line() for c in result.checks
                                      if not c.passed]})

    # ------------------------------------------------------------------- writes
    def evolve_write(self, rel_path: str, content: str, author: str,
                     rationale: str):
        """The evolution plane's only way to write code: through the vault."""
        record = self.vault.write_file(rel_path, content, author, rationale)
        self.hub.emit("vault", "write", {"path": record.path,
                                         "author": author,
                                         "hash": record.content_hash[:12]})
        result = self.loader.validate(record.path)
        for ln in result.lines():
            self.hub.emit("vault", "gate", {"path": record.path,
                                            "verdict": ln})
        if result.passed:
            proposal = self.swap.propose_swap(
                record.path, canary_weight=self.canary_weight,
                monitoring_window_s=self.monitoring_window_s)
            if proposal:
                self.hub.emit("swap", "canary_started",
                              {"agent": proposal.agent_name,
                               "proposal": proposal.proposal_id})
        return record, result

    # -------------------------------------------------------------------- views
    def tick(self) -> list[str]:
        return self.swap.tick()

    def status(self) -> dict:
        return {
            "vault": self.vault.list(),
            "agents": self.supervisor.status(),
            "routes": self.router.snapshot(),
            "pending": self.swap.pending_lines(),
            "history": {a: [f"v{r.from_version}->v{r.to_version} {r.outcome}"
                            for r in rs] for a, rs in self.swap.history.items()},
            "ledger": self.loader.ledger[-10:],
        }

    def shutdown(self) -> None:
        if self.watcher:
            self.watcher.stop()
        self.supervisor.shutdown()
