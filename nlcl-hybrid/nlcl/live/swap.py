"""The Swap Manager (LSME §7): propose -> canary -> monitor -> promote/rollback.

The monitoring window is configurable (24h in production, seconds in tests);
`tick()` advances every proposal in the window without needing a live event
loop, and the workbench calls it from its own loop — the swap never depends on
a thread nobody watches.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from .router import CanaryRouter


@dataclass
class SwapProposal:
    proposal_id: str
    agent_name: str
    from_version: int
    to_version: int
    vault_path: str
    canary_weight: float = 0.05
    monitoring_window_s: float = 24 * 3600.0
    rollback_deadline_s: float = 7 * 24 * 3600.0
    started_at: float = field(default_factory=time.time)
    status: str = "canary"               # canary|promoted|rolled_back
    regressions: list[str] = field(default_factory=list)

    @property
    def promoted_at(self):
        return self.started_at + self.monitoring_window_s

    @property
    def rollback_deadline(self):
        return self.started_at + self.rollback_deadline_s


@dataclass
class SwapRecord:
    agent_name: str
    from_version: int
    to_version: int
    vault_path: str
    from_code: str
    outcome: str
    at: float = field(default_factory=time.time)
    rollback_deadline: float = 0.0
    proposal_id: str = ""


class SwapManager:
    def __init__(self, supervisor, router: CanaryRouter, vault,
                 audit_sink=None, metrics=None):
        self.supervisor = supervisor
        self.router = router
        self.vault = vault
        self.audit = audit_sink or (lambda e: None)
        # metrics: fn(from_version, to_version) -> dict with 'regressed'
        self.metrics = metrics or (lambda a, f, t: {"regressed": False})
        self.pending: dict[str, SwapProposal] = {}
        self.history: dict[str, list[SwapRecord]] = {}

    # ------------------------------------------------------------------ propose
    def propose_swap(self, vault_path: str, *, agent_name: str | None = None,
                     canary_weight: float = 0.05,
                     monitoring_window_s: float = 24 * 3600.0) -> SwapProposal | None:
        """Called with a VALIDATED vault file; spawns v+1 and starts the canary."""
        agent_name = agent_name or self._resolve_agent(vault_path)
        current = self.supervisor.current(agent_name)
        new_version = (current.version + 1) if current else 1
        new_rt = self.supervisor.spawn_version(
            agent_name, self.vault.path_of(vault_path), new_version)
        ok, why = new_rt.selftest()
        if not ok:
            self.audit({"type": "swap", "agent": agent_name, "path": vault_path,
                        "status": "SELF_TEST_FAILED", "detail": why[:200]})
            new_rt.destroy()
            return None
        proposal = SwapProposal(
            proposal_id=uuid.uuid4().hex[:12], agent_name=agent_name,
            from_version=current.version if current else 0,
            to_version=new_version, vault_path=vault_path,
            canary_weight=canary_weight,
            monitoring_window_s=monitoring_window_s)
        self.pending[proposal.proposal_id] = proposal
        self.router.set_canary(agent_name, proposal.from_version,
                               proposal.to_version, canary_weight)
        self.vault.mark_swap(vault_path, "canary")
        self.audit({"type": "swap", "agent": agent_name, "path": vault_path,
                    "status": "CANARY_STARTED",
                    "proposal": proposal.proposal_id,
                    "canary_weight": canary_weight})
        return proposal

    # -------------------------------------------------------------------- ticks
    def tick(self) -> list[str]:
        """One monitoring step for every pending proposal (idempotent)."""
        events = []
        for pid, p in list(self.pending.items()):
            if p.status != "canary":
                continue
            m = self.metrics(p.agent_name, p.from_version, p.to_version)
            if m.get("regressed"):
                self.rollback(p, reason=f"regression: {m.get('why', 'metrics')}")
                events.append(f"proposal {pid}: rolled back ({m.get('why', '')})")
                continue
            if time.time() >= p.promoted_at:
                self.promote(p)
                events.append(f"proposal {pid}: promoted to 100%")
        return events

    # ------------------------------------------------------------ promote/undo
    def promote(self, proposal: SwapProposal):
        self.router.promote(proposal.agent_name, proposal.to_version)
        self.supervisor.drain_old_version(proposal.agent_name,
                                          proposal.to_version)
        proposal.status = "promoted"
        record = SwapRecord(proposal.agent_name, proposal.from_version,
                            proposal.to_version, proposal.vault_path,
                            str(self.supervisor.current(proposal.agent_name)
                                .code_path if self.supervisor.current(
                                proposal.agent_name) else ""),
                            "PROMOTED", time.time(),
                            time.time() + proposal.rollback_deadline_s,
                            proposal.proposal_id)
        self.history.setdefault(proposal.agent_name, []).append(record)
        self.vault.mark_swap(proposal.vault_path, "promoted")
        self.audit({"type": "swap", "agent": proposal.agent_name,
                    "path": proposal.vault_path, "status": "PROMOTED",
                    "proposal": proposal.proposal_id})
        self.pending.pop(proposal.proposal_id, None)

    def promote_now(self, proposal_id: str) -> bool:
        """The human's [Promote now] button."""
        p = self.pending.get(proposal_id)
        if p is None:
            return False
        self.promote(p)
        return True

    def rollback(self, proposal: SwapProposal, reason: str):
        self.router.rollback(proposal.agent_name, proposal.from_version)
        self.supervisor.destroy_version(proposal.agent_name,
                                         proposal.to_version)
        proposal.status = "rolled_back"
        proposal.regressions.append(reason)
        self.vault.mark_swap(proposal.vault_path, "rolled_back")
        self.vault.archive(proposal.vault_path, reason=reason)
        record = SwapRecord(proposal.agent_name, proposal.from_version,
                            proposal.to_version, proposal.vault_path, "",
                            f"ROLLED_BACK: {reason}", time.time())
        self.history.setdefault(proposal.agent_name, []).append(record)
        self.audit({"type": "swap", "agent": proposal.agent_name,
                    "path": proposal.vault_path,
                    "status": "ROLLED_BACK", "reason": reason,
                    "proposal": proposal.proposal_id})
        self.pending.pop(proposal.proposal_id, None)

    # ------------------------------------------------------------------ helper
    def _resolve_agent(self, vault_path: str) -> str:
        """parsers/fast_parser_v2.py -> agent 'parser' (first path segment)."""
        head = vault_path.replace("\\", "/").split("/")[0]
        return head.rstrip("s") or "agent"

    def can_rollback(self, agent_name: str) -> bool:
        last = self.history.get(agent_name, [])
        return bool(last and time.time() < (last[-1].rollback_deadline or 0))

    def pending_lines(self) -> list[str]:
        out = []
        for p in self.pending.values():
            out.append(f"{p.agent_name} v{p.from_version}->v{p.to_version} "
                       f"canary {p.canary_weight:.0%} "
                       f"({int(p.promoted_at - time.time())}s left) "
                       f"[{p.proposal_id}]")
        return out
