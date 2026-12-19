"""The Tool Registry (Glass Box §4): environment-aware, signed, fail-closed.

At boot the registry probes the machine and registers ONLY the tools that can
actually run (a tool that cannot run is not registered — the system is honest
about its body).  Every registration is signed with the node key and recorded
on the audit sink.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .manifest import Tool, verify_manifest, FS, NET, PROC, PURE


class RegistryError(Exception):
    pass


class ToolRegistry:
    def __init__(self, node_key_hex: str = "", audit_sink=None):
        self.tools: dict[str, Tool] = {}
        self.key_hex = node_key_hex
        self.audit_sink = audit_sink or (lambda event: None)
        self.environment: dict = {}
        self.registered_at: dict[str, float] = {}

    # ------------------------------------------------------------- environment
    def probe_environment(self, hardware_profile=None) -> dict:
        if hardware_profile is not None:
            self.environment = hardware_profile.to_dict()
        return dict(self.environment)

    # ------------------------------------------------------------- registration
    def register(self, tool: Tool, *, sign: bool = True) -> Tool:
        if tool.name in self.tools:
            raise RegistryError(f"tool already registered: {tool.name}")
        if not tool.capability:
            raise RegistryError(f"tool {tool.name} declares no capability")
        # undeclared side effects = refuse (the body stays honest)
        allowed = {PURE, FS, NET, PROC}
        for effect in tool.side_effects:
            if effect not in allowed:
                raise RegistryError(
                    f"tool {tool.name} declares unknown side effect {effect!r}")
        if sign:
            tool.sign(self.key_hex)
            if not verify_manifest(tool.manifest(), tool.signature, self.key_hex):
                raise RegistryError(f"signature failed for {tool.name}")
        self.tools[tool.name] = tool
        self.registered_at[tool.name] = time.time()
        self.audit_sink({"type": "tool_registered", "tool": tool.name,
                         "version": tool.version,
                         "capability": tool.capability,
                         "side_effects": tool.side_effects,
                         "signature": tool.signature[:24] + "…"})
        return tool

    def register_builtins(self, tools: list[Tool]) -> dict:
        """Register only what this machine can run; report what was skipped."""
        outcome = {"registered": [], "skipped": []}
        for t in tools:
            try:
                if t.available is not None and not t.available(self.environment):
                    outcome["skipped"].append(
                        {"tool": t.name, "reason": "environment_unavailable"})
                    continue
                self.register(t)
                outcome["registered"].append(t.name)
            except RegistryError as e:
                outcome["skipped"].append({"tool": t.name, "reason": str(e)})
        return outcome

    # ------------------------------------------------------------------ lookup
    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def by_capability(self, capability: str) -> list[Tool]:
        return [t for t in self.tools.values() if t.capability == capability]

    def by_verb(self, verb: str) -> list[Tool]:
        verb = (verb or "").lower()
        return [t for t in self.tools.values()
                if t.name.startswith(verb + ".")]

    def list(self) -> list[dict]:
        return [{"name": t.name, "version": t.version,
                 "capability": t.capability, "side_effects": t.side_effects,
                 "sandbox": t.sandbox, "description": t.description}
                for t in sorted(self.tools.values(), key=lambda x: x.name)]

    def snapshot_path(self) -> dict:
        return {name: {"capability": t.capability,
                       "side_effects": t.side_effects,
                       "registered_at": self.registered_at.get(name)}
                for name, t in self.tools.items()}
