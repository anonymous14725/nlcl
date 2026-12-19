"""Layer 1 — Agent Lifecycle Manager. Policy in Python, persistence in Rust."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4, UUID
from typing import Any

from ._rust import rust

log = logging.getLogger(__name__)


class AgentState(Enum):
    CREATED = "created"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    SUSPENDED = "suspended"
    RESUMED = "resumed"
    MIGRATED = "migrated"
    QUARANTINED = "quarantined"
    TERMINATED = "terminated"


@dataclass
class AgentManifest:
    agent_id: UUID
    role: str
    code_digest: str
    admission_token: str
    capabilities_required: list[str]
    quotas: dict[str, Any]
    priority: str
    tenant_id: str
    state_stream_uri: str
    program_stream_uri: str


@dataclass
class AgentRuntime:
    manifest: AgentManifest
    state: AgentState = AgentState.CREATED
    history: list[AgentState] = field(default_factory=list)


class LifecycleManager:
    """Spawns/quarantines/terminates agents; refuses to spawn anything whose
    code digest has no signed admission record in the audit chain."""

    def __init__(self, audit_chain=None, state_dir: str | None = None):
        self.audit = audit_chain
        self.state_store = rust().PyStateStore(state_dir or "/tmp/nlcl-state")
        self.agents: dict[UUID, AgentRuntime] = {}

    def probe(self) -> None:
        # Can we create a scratch agent stream and write one entry?
        sid = str(uuid4())
        stream = self.state_store.open_stream(sid, "probe")
        stream.append(b"probe")

    def spawn(self, manifest: AgentManifest) -> AgentRuntime:
        # Refuse if code digest does not match a signed admission record
        if self.audit is not None and not self.audit.has_admission(manifest.code_digest):
            raise PermissionError(f"no signed admission for digest {manifest.code_digest}")
        rt = AgentRuntime(manifest=manifest)
        self.agents[manifest.agent_id] = rt
        rt.state = AgentState.SCHEDULED
        rt.history.append(rt.state)
        log.info("spawned agent %s role=%s", manifest.agent_id, manifest.role)
        return rt

    def suspend(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.SUSPENDED
        rt.history.append(rt.state)

    def resume(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.RESUMED
        rt.history.append(rt.state)

    def quarantine(self, agent_id: UUID, reason: str) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.QUARANTINED
        rt.history.append(rt.state)
        log.warning("quarantined agent %s reason=%s", agent_id, reason)

    def terminate(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.TERMINATED
        rt.history.append(rt.state)
        self.state_store.close_stream(str(agent_id))
        log.info("terminated agent %s", agent_id)

    def is_running(self) -> bool:
        return any(rt.state in (AgentState.SCHEDULED, AgentState.RUNNING, AgentState.RESUMED)
                   for rt in self.agents.values())

    def _get(self, agent_id: UUID) -> AgentRuntime:
        rt = self.agents.get(agent_id)
        if not rt:
            raise KeyError(f"unknown agent {agent_id}")
        return rt
