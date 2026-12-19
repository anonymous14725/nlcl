"""LiveAgentRuntime (LSME §4): one agent = one isolated OS process.

The architecture prefers Python 3.12+ subinterpreters; because the package
supports 3.10+ on every OS (including Windows, where subinterpreters with
channels are not usable), the honest portable isolation is process-per-agent:
the same protocol, the same lifecycle, the same guarantees (a crash or a bad
import in an agent can never touch the kernel).  The swap manager only ever
talks to this interface.
"""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

WORKER = ["-m", "nlcl.live.worker", "--agent"]


class LiveAgentRuntime:
    def __init__(self, agent_id: str, code_path: Path, version: int = 1,
                 name: str = "agent"):
        self.agent_id = agent_id
        self.name = name
        self.code_path = Path(code_path)
        self.version = version
        self.status = "starting"            # starting|running|draining|destroyed
        self.started_at = time.time()
        self.proc: subprocess.Popen | None = None
        self.fatal = ""
        self._lines: "queue.Queue[str]" = queue.Queue()
        self._reader: threading.Thread | None = None
        self._start()

    # ------------------------------------------------------------------ process
    def _start(self) -> None:
        cmd = [sys.executable, *WORKER, str(self.code_path)]
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                cwd=str(Path(__file__).resolve().parents[2]))
        except OSError as e:
            self.fatal, self.status = str(e), "destroyed"
            return
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        # readiness handshake: "ready" (or the fatal line) within 10s
        first = None
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                first = self._lines.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        ready = False
        if first is not None:
            try:
                ready = json.loads(first).get("op") == "ready"
            except ValueError:
                ready = False
        if not ready:
            err = {}
            if first is not None:
                try:
                    err = json.loads(first)
                except ValueError:
                    err = {}
            if not err.get("fatal") and self.proc.stderr:
                try:
                    err["fatal"] = self.proc.stderr.read()[:400]
                except OSError:
                    pass
            self.fatal = err.get("fatal",
                                  "agent died at start")[:400]
            self.status = "destroyed"
            return
        self.status = "running"

    def _pump(self) -> None:
        """Reader thread: select() is not portable over Windows pipes."""
        try:
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                self._lines.put(line)
        except (OSError, ValueError):
            pass

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # -------------------------------------------------------------------- calls
    def call(self, method: str, *args, timeout_s: float = 30.0):
        if not self.alive():
            raise RuntimeError(f"agent {self.name} v{self.version} is not alive"
                               + (f": {self.fatal}" if self.fatal else ""))
        rid = uuid.uuid4().hex[:8]
        msg = json.dumps({"id": rid, "op": "call", "method": method,
                          "args": list(args)})
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(msg + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout_s
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"agent call {method} timed out")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise RuntimeError("agent worker closed its output") from None
            try:
                resp = json.loads(line)
            except ValueError:
                continue                      # stray output is skipped
            if resp.get("id") == rid:
                if resp.get("ok"):
                    return resp.get("result")
                raise RuntimeError(f"agent error: {resp.get('error')}")

    def selftest(self) -> tuple[bool, str]:
        """Ask the agent to prove itself inside its own process."""
        if not self.alive():
            return False, self.fatal or "agent died at import"
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(json.dumps({"id": "st", "op": "selftest"}) + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                line = self._lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                return False, "no selftest answer"
            try:
                resp = json.loads(line)
            except ValueError:
                continue
            if resp.get("id") == "st":
                return bool(resp.get("ok")), str(resp.get("result") or
                                                 resp.get("error") or "")
        return False, "selftest timeout"

    def drain(self, grace_s: float = 5.0) -> None:
        self.status = "draining"
        if self.alive() and self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(json.dumps({"op": "drain"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            except OSError:
                pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.status = "destroyed"

    def destroy(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        if self.proc is not None and self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        self.status = "destroyed"

    def describe(self) -> dict:
        return {"agent": self.name, "id": self.agent_id,
                "version": self.version, "status": self.status,
                "alive": self.alive(), "code": str(self.code_path),
                "uptime_s": int(time.time() - self.started_at)}
