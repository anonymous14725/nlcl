"""The Sandbox (Glass Box §6): every tool invocation is isolated.

Levels: in-process (Pure tools only), subprocess (default — a real OS process
with cwd scoping, timeout and best-effort memory caps), container (docker/
podman when present and the policy demands it).  A tool can request a HIGHER
level but never a lower one.  Output is captured and streamed line by line to
a callback so the workbench feels alive.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field

from .manifest import PURE, Tool


@dataclass
class ToolResult:
    tool: str
    ok: bool
    exit_code: int = 0
    output: str = ""
    duration_ms: int = 0
    artifacts: list[str] = field(default_factory=list)
    error: str = ""

    def lines(self) -> list[str]:
        return [ln for ln in self.output.splitlines() if ln.strip()]


class SandboxTimeout(TimeoutError):
    pass


def _memory_cap_preexec(memory_mb: int):
    """POSIX-only best-effort RLIMIT; ignored where unsupported."""
    def _apply():
        try:
            import resource
            lim = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except (OSError, ImportError, ValueError):
            pass
    return _apply if sys.platform != "win32" else None


class Sandbox:
    def __init__(self, container_runtime: str | None = None):
        self.runtime = container_runtime          # "docker" | "podman" | None

    def level_for(self, tool: Tool) -> str:
        policy_level = (tool.sandbox or {}).get("level", "subprocess")
        if PURE in tool.side_effects and policy_level == "in-process":
            return "in-process"
        return "container" if policy_level == "container" and self.runtime \
            else "subprocess"

    # ------------------------------------------------------------- execution
    def execute(self, tool: Tool, principal: str, args: dict,
                on_line=None, cwd: str | None = None, env: dict | None = None):
        """Run a tool; returns ToolResult. Builtin handlers run in-process."""
        level = self.level_for(tool)
        started = time.time()
        try:
            if tool.handler is not None and level == "in-process":
                res = self._run_handler(tool, principal, args)
            elif level == "container":
                res = self._run_container(tool, args, cwd)
            elif tool.implemented_by == "command":
                res = self._run_command(tool, args, cwd, on_line)
            elif tool.handler is not None:
                res = self._run_handler(tool, principal, args)
            else:
                res = ToolResult(tool.name, False,
                                error=f"tool has no runnable implementation")
            res.duration_ms = int((time.time() - started) * 1000)
            return res
        except SandboxTimeout as e:
            r = ToolResult(tool.name, False, error=str(e))
            r.duration_ms = int((time.time() - started) * 1000)
            return r

    # ------------------------------------------------------------ in-process
    def _run_handler(self, tool, principal, args):
        try:
            out = tool.handler(principal=principal, sandbox=self, **args)
            if isinstance(out, ToolResult):
                return out
            return ToolResult(tool.name, True, output=str(out))
        except PermissionError as e:
            return ToolResult(tool.name, False, error=f"denied: {e}")
        except Exception as e:                                  # noqa: BLE001
            return ToolResult(tool.name, False, error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------- subprocess
    def _run_command(self, tool, args, cwd, on_line):
        cmd = args.get("cmd")
        if not isinstance(cmd, list) or not cmd:
            return ToolResult(tool.name, False, error="cmd must be a list")
        timeout = int((tool.sandbox or {}).get("timeout_s", 300))
        mem = int((tool.sandbox or {}).get("memory_mb", 0) or 0)
        preexec = _memory_cap_preexec(mem) if mem else None
        try:
            proc = subprocess.Popen(
                cmd, cwd=args.get("cwd") or cwd, capture_output=True,
                text=True, shell=False,
                preexec_fn=preexec,               # type: ignore[arg-type]
                env=args.get("env") or None)
        except OSError as e:
            return ToolResult(tool.name, False, error=f"spawn failed: {e}")
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise SandboxTimeout(
                f"{tool.name} exceeded {timeout}s and was killed")
        if on_line:
            for ln in out.splitlines():
                on_line(ln)
        return ToolResult(tool.name, proc.returncode == 0, proc.returncode,
                          output=out, error=err)

    # -------------------------------------------------------------- container
    def _run_container(self, tool, args, cwd):
        cmd = args.get("cmd")
        if not isinstance(cmd, list):
            return ToolResult(tool.name, False, error="cmd must be a list")
        policy = tool.sandbox or {}
        workdir = args.get("cwd") or cwd or "."
        run = [self.runtime, "run", "--rm",
               "--network", policy.get("network", "none"),
               "--memory", f"{policy.get('memory_mb', 512)}m",
               "-v", f"{str(workdir)}:/workspace",
               "-w", "/workspace",
               policy.get("image", "python:3.12-slim"), *cmd]
        try:
            proc = subprocess.run(run, capture_output=True, text=True,
                                  timeout=int(policy.get("timeout_s", 600)))
            return ToolResult(tool.name, proc.returncode == 0,
                              proc.returncode, proc.stdout, error=proc.stderr)
        except subprocess.TimeoutExpired:
            raise SandboxTimeout(f"{tool.name} container exceeded timeout")
        except OSError as e:
            return ToolResult(tool.name, False, error=f"container failed: {e}")
