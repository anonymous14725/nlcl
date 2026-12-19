"""The Agent Supervisor (LSME §4.3): lifecycle of every live agent."""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

from .runtime import LiveAgentRuntime


class AgentSupervisor:
    """Owns every agent runtime; the swap manager drives versions through it."""

    def __init__(self, audit_sink=None):
        self.agents: dict[str, LiveAgentRuntime] = {}        # name -> current
        self.all_versions: dict[str, dict[int, LiveAgentRuntime]] = {}
        self.audit = audit_sink or (lambda e: None)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ spawn
    def spawn(self, name: str, code_path: Path) -> str:
        with self._lock:
            agent_id = uuid.uuid4().hex[:12]
            rt = LiveAgentRuntime(agent_id, Path(code_path), 1, name)
            self.agents[name] = rt
            self.all_versions.setdefault(name, {})[1] = rt
            self.audit({"type": "agent_spawn", "agent": name,
                        "id": agent_id, "version": 1,
                        "ok": rt.status == "running"})
            return agent_id

    def spawn_version(self, name: str, code_path: Path,
                      version: int) -> LiveAgentRuntime:
        with self._lock:
            rt = LiveAgentRuntime(uuid.uuid4().hex[:12], Path(code_path),
                                  version, name)
            self.all_versions.setdefault(name, {})[version] = rt
            self.audit({"type": "agent_spawn", "agent": name,
                        "id": rt.agent_id, "version": version,
                        "ok": rt.status == "running"})
            return rt

    # ------------------------------------------------------------------ lookup
    def current(self, name: str) -> LiveAgentRuntime | None:
        return self.agents.get(name)

    def versions(self, name: str) -> list[LiveAgentRuntime]:
        return list(self.all_versions.get(name, {}).values())

    # ---------------------------------------------------------------- lifecycle
    def promote_version(self, name: str, version: int) -> None:
        with self._lock:
            rt = self.all_versions.get(name, {}).get(version)
            if rt is not None:
                self.agents[name] = rt

    def drain_old_version(self, name: str, keep_version: int) -> None:
        with self._lock:
            for v, rt in list(self.all_versions.get(name, {}).items()):
                if v != keep_version and rt.status in ("running", "starting"):
                    rt.drain()
                    self.audit({"type": "agent_drained", "agent": name,
                                "version": v})
        self.promote_version(name, keep_version)

    def destroy_version(self, name: str, version: int) -> None:
        with self._lock:
            rt = self.all_versions.get(name, {}).pop(version, None)
            if rt is not None:
                rt.destroy()
                self.audit({"type": "agent_destroyed", "agent": name,
                            "version": version})
            if self.agents.get(name) is rt:
                self.agents.pop(name, None)

    def shutdown(self) -> None:
        with self._lock:
            for name, versions in self.all_versions.items():
                for rt in versions.values():
                    if rt.status != "destroyed":
                        rt.destroy()

    # ----------------------------------------------------------------- display
    def status(self) -> list[dict]:
        rows = []
        for name, rt in sorted(self.agents.items()):
            row = rt.describe()
            row["others"] = [v for v in sorted(
                self.all_versions.get(name, {})) if v != rt.version]
            rows.append(row)
        return rows
