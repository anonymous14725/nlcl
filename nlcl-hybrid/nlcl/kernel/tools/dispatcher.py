"""The Tool Dispatcher (Glass Box §5): IR operation -> real tool invocation.

Resolution is deterministic and recorded: verb + argument type + environment
context + capability table.  When nothing resolves, the user gets a structured
UnresolvedOperation with a suggestion — never a silent failure.  Every
invocation is audited with principal, trace id, exit code and duration.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .capability import CapabilityTable
from .manifest import Tool
from .registry import ToolRegistry
from .sandbox import Sandbox, ToolResult


@dataclass
class UnresolvedOperation:
    op: str
    reason: str
    environment: dict = field(default_factory=dict)
    suggestion: str = ""

    def to_dict(self) -> dict:
        return {"op": self.op, "reason": self.reason,
                "environment": self.environment, "suggestion": self.suggestion}


class Dispatcher:
    def __init__(self, registry: ToolRegistry, capabilities: CapabilityTable,
                 sandbox: Sandbox | None = None, audit_sink=None,
                 trace_sink=None, principal: str = "kernel"):
        self.registry = registry
        self.capabilities = capabilities
        self.sandbox = sandbox or Sandbox()
        self.audit = audit_sink or (lambda event: None)
        self.trace = trace_sink or (lambda event: None)
        self.principal = principal
        self.history: list[dict] = []

    # ----------------------------------------------------------------- resolve
    def _candidates(self, action: str, target="", state=None) -> list[Tool]:
        """Deterministic op -> candidate tools, most specific first."""
        action = (action or "").upper()
        target = (target or "").strip().lower()
        candidates: list[Tool] = []

        def pick(name):
            t = self.registry.get(name)
            if t is not None:
                candidates.append(t)

        if action == "RUN":
            if "test" in target:
                pick("cargo.test"); pick("pytest.run")
            if state is not None and state.entities:
                pick("domain.run")
            if not candidates:
                pick("domain.run"); pick("pytest.run")
        elif action == "BUILD":
            pick("domain.run")
            if Path("Cargo.toml").exists() or self.registry.environment.get(
                    "toolchains", {}).get("cargo"):
                pick("cargo.build")
            if Path("package.json").exists():
                pick("npm.build")
        elif action == "TEST":
            pick("cargo.test"); pick("pytest.run")
        elif action == "FIX":
            pick("cargo.test"); pick("pytest.run")
        elif action == "FETCH" or action == "FETCHURL":
            pick("net.fetch")
        elif action == "SHELL":
            pick("shell.exec")
        elif action == "SHOW":
            pick("env.read")
        return candidates

    def resolve(self, action: str, target="", state=None) -> list[Tool]:
        """Candidates filtered by capability: a tool the principal cannot use
        is not a candidate."""
        return [t for t in self._candidates(action, target, state)
                if self.capabilities.has(self.principal, t.capability)]

    # ---------------------------------------------------------------- dispatch
    def dispatch_op(self, action: str, target="", args: dict | None = None,
                    state=None, principal: str | None = None,
                    on_line=None) -> list[str]:
        """Resolve, capability-check, sandbox-execute, audit. Returns user lines."""
        principal = principal or self.principal
        trace_id = uuid.uuid4().hex[:12]
        args = dict(args or {})
        act = (action or "").upper()
        self.trace({"step": "resolve", "op": f"{act}({target or ''})",
                    "trace_id": trace_id, "principal": principal})
        raw = self._candidates(act, target, state)
        tools = [t for t in raw
                 if self.capabilities.has(principal, t.capability)]
        if not tools:
            if raw:
                # the environment CAN do this, but THIS principal may not
                req = self.capabilities.request_grant(
                    principal, raw[0].capability,
                    reason=f"dispatch of {raw[0].name} for {act}")
                self.trace({"step": "capability_denied",
                            "tool": raw[0].name,
                            "request_id": req.request_id})
                self.audit({"type": "tool_capability_denied",
                            "tool": raw[0].name, "op": act,
                            "principal": principal})
                return [f"? {act}({target or ''}): capability "
                        f"'{raw[0].capability}' is not granted to {principal}",
                        f"  grant it via the workbench (request {req.request_id})"]
            u = UnresolvedOperation(
                f"{act}({target or ''})",
                "no_tool_for_environment",
                {"toolchains": self.registry.environment.get("toolchains", {}),
                 "registered": sorted(self.registry.tools)},
                suggestion=self._suggestion(act, target))
            self.trace({"step": "unresolved", **u.to_dict()})
            self.audit({"type": "tool_unresolved", "op": u.op,
                        "reason": u.reason, "principal": principal})
            lines = [f"? {u.op}: {u.reason}"]
            if u.suggestion:
                lines.append(f"  suggestion: {u.suggestion}")
            lines.append("  note: attach the tool layer (boot does this) "
                         "or install the missing toolchain")
            return lines

        results: list[ToolResult] = []
        for tool in tools:
            if not self.capabilities.has(principal, tool.capability):
                req = self.capabilities.request_grant(
                    principal, tool.capability,
                    reason=f"dispatch of {tool.name} for {act}")
                self.trace({"step": "capability_denied", "tool": tool.name,
                            "request_id": req.request_id})
                results.append(ToolResult(tool.name, False,
                             error=f"capability denied: {tool.capability}"))
                continue
            self.trace({"step": "capability", "tool": tool.name,
                         "granted": True})
            if act in ("RUN", "TEST", "FIX") and tool.name in (
                    "cargo.test", "pytest.run") and "path" not in args:
                args.setdefault("path", "tests/python"
                                if tool.name == "pytest.run" else "")
            # Safety Kernel gate: executing external tools is a dangerous
            # action (A.6 'unique path') — the kernel must say ALLOW for
            # the spawn to happen at all; fail-closed when it cannot.
            gate_ok, gate_reason = self._kernel_gate(
                principal, act, tool)
            if not gate_ok:
                results.append(ToolResult(tool.name, False,
                             error=f"kernel refused: {gate_reason}"))
                self.audit({"type": "tool_kernel_denied", "tool": tool.name,
                            "op": act, "principal": principal,
                            "reason": gate_reason})
                continue
            res = self.sandbox.execute(tool, principal, args, on_line=on_line)
            res.tool = tool.name
            results.append(res)
            self.audit({"type": "tool_invocation", "tool": tool.name,
                        "op": act, "principal": principal, "trace_id": trace_id,
                        "ok": res.ok, "exit_code": res.exit_code,
                        "duration_ms": res.duration_ms})
            self.trace({"step": "tool_result", "tool": tool.name, "ok": res.ok,
                        "duration_ms": res.duration_ms})
            if res.ok:
                break                     # first success satisfies the op
        return self._render(act, target, results)

    # ------------------------------------------------------------------ gate
    def _kernel_gate(self, principal: str, act: str, tool: Tool
                     ) -> tuple[bool, str]:
        """Ask the Safety Kernel for the spawn (proc.spawn, risk B).

        Tools whose handler runs IN-PROCESS and is PURE (no side
        effects beyond the entity store) do not ask — the kernel gates
        effects on the world, not pure functions.  Everything that
        reaches a subprocess or a container asks.
        """
        from .manifest import PURE
        if tool.handler is not None and PURE in tool.side_effects \
                and self.sandbox.level_for(tool) == "in-process":
            return True, "pure in-process handler"
        from ...governance import enforcement
        return enforcement.gate().ask(
            principal=principal if principal.startswith("agent") else "agent",
            action=f"dispatch {act} -> {tool.name}",
            capability="code.exec", risk_class="A",
            resource={"tool": tool.name})

    # ------------------------------------------------------------------ render
    def _suggestion(self, action, target) -> str:
        if action == "BUILD":
            if not self.registry.environment.get("toolchains", {}).get("cargo"):
                return "install the Rust toolchain, or run inside a project"
            return "cd into the project root, or create entities first"
        if action == "RUN" and "test" in (target or ""):
            return "install cargo/pytest, or point the op at a test dir"
        return "say 'show the environment' to list what this node can do"

    def _render(self, act, target, results: list[ToolResult]) -> list[str]:
        if not results:
            return [f"? {act}: nothing ran"]
        lines = []
        ok_any = any(r.ok for r in results)
        for r in results:
            tag = "✓" if r.ok else "✗"
            lines.append(f"  {tag} {r.tool} "
                         f"({'ok' if r.ok else 'failed'}"
                         f"{f', {r.duration_ms}ms' if r.duration_ms else ''})")
            body = (r.output or r.error or "").strip()
            if body:
                tail = body.splitlines()[-12:]
                lines += [f"    {ln}" for ln in tail]
            if r.artifacts:
                lines.append(f"    artifacts: {len(r.artifacts)} file(s)")
        if not ok_any:
            lines.append(f"  ? {act}({target or ''}) failed; "
                         "the trace shows each tool's verdict")
        return lines

    # -------------------------------------------------------------- op adapter
    def dispatch_ir(self, op, state=None, principal=None, on_line=None):
        """Adapt an IR Op (RUN/BUILD/FIX/TEST/SHELL/SHOW) to the dispatcher."""
        args = {}
        text = getattr(op, "text", None) or ""
        target = getattr(op, "target", None) or text or ""
        if (op.action or "").upper() == "SHELL" and text:
            args["cmd"] = text
        return self.dispatch_op(op.action, target, args, state, principal,
                               on_line)
