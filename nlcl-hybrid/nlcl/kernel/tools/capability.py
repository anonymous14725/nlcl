"""The Capability Table (Glass Box §7): who may use which tool.

Grants are (principal, capability) pairs with expiry and optional constraints,
mirroring the Rust design in the architecture.  Default grants follow §7.2;
elevation goes through ``request_grant`` (human-in-the-loop) and is recorded.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Grant:
    capability: str
    granted_by: str
    granted_at: float
    expires_at: float | None
    constraints: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.expires_at is None or time.time() < self.expires_at


@dataclass
class GrantRequest:
    request_id: str
    principal: str
    capability: str
    reason: str
    constraints: dict
    status: str = "pending"          # pending | approved | denied
    decided_by: str = ""


class CapabilityTable:
    """Deterministic, fail-closed capability checks."""

    def __init__(self):
        self._grants: dict[str, dict[str, Grant]] = {}

    # ------------------------------------------------------------------ grants
    def grant(self, principal: str, capability: str, granted_by: str = "system",
              ttl_seconds: float | None = None, constraints: dict | None = None):
        caps = self._grants.setdefault(principal, {})
        caps[capability] = Grant(capability, granted_by, time.time(),
                                 time.time() + ttl_seconds if ttl_seconds else None,
                                 constraints or {})

    def revoke(self, principal: str, capability: str) -> None:
        self._grants.get(principal, {}).pop(capability, None)

    def has(self, principal: str, capability: str) -> bool:
        g = self._grants.get(principal, {}).get(capability)
        return bool(g and g.valid)

    def constraints_of(self, principal: str, capability: str) -> dict:
        g = self._grants.get(principal, {}).get(capability)
        return dict(g.constraints) if g and g.valid else {}

    # ------------------------------------------------------------- vault gate
    def vault_checker(self):
        """3-arg adapter for the CodeVault: (author, capability, path) -> bool.

        The vault calls its checker as ``can(author, capability, rel_path)``;
        this adapter closes over the table so every wiring site passes the
        SAME fail-closed rules.  A grant may carry a ``prefix`` constraint
        (e.g. vault.write only under tools/) and it is enforced here.
        """
        def check(principal: str, capability: str, rel_path: str = "") -> bool:
            if not self.has(principal, capability):
                return False
            g = self._grants.get(principal, {}).get(capability)
            prefix = (g.constraints or {}).get("prefix") if g else None
            if g and g.valid and prefix and rel_path:
                return str(rel_path).replace("\\", "/").startswith(prefix)
            return True
        return check

    # ------------------------------------------------------- human in the loop
    def request_grant(self, principal: str, capability: str, reason: str,
                      constraints: dict | None = None) -> GrantRequest:
        """Surface a request to the human (workbench/REPL shows Approve/Deny)."""
        return GrantRequest(uuid.uuid4().hex[:12], principal, capability,
                            reason, constraints or {})

    def decide(self, req: GrantRequest, approved: bool, decided_by: str,
               ttl_seconds: float | None = None) -> Grant:
        if not approved:
            req.status, req.decided_by = "denied", decided_by
            raise PermissionError(
                f"grant denied: {req.principal} cannot get {req.capability}")
        req.status, req.decided_by = "approved", decided_by
        self.grant(req.principal, req.capability, decided_by, ttl_seconds,
                   req.constraints)
        return self._grants[req.principal][req.capability]

    # ------------------------------------------------------------ default table
    @classmethod
    def with_defaults(cls, username: str | None = None) -> "CapabilityTable":
        t = cls()
        t.grant("kernel", "fs.read"); t.grant("kernel", "fs.write")
        t.grant("kernel", "fs.list"); t.grant("kernel", "proc.spawn")
        t.grant("kernel", "proc.kill"); t.grant("kernel", "shell.exec")
        t.grant("kernel", "net.fetch"); t.grant("kernel", "web.search")
        t.grant("kernel", "llm.generate"); t.grant("kernel", "env.read")
        t.grant("kernel", "test.cargo"); t.grant("kernel", "test.python")
        t.grant("kernel", "build.cargo"); t.grant("kernel", "build.npm")
        t.grant("kernel", "git.write"); t.grant("kernel", "domain.run")
        t.grant("kernel", "undo")
        t.grant("evolution", "fs.read"); t.grant("evolution", "fs.write")
        t.grant("evolution", "proc.spawn"); t.grant("evolution", "shell.exec")
        t.grant("evolution", "test.cargo"); t.grant("evolution", "test.python")
        t.grant("evolution", "build.cargo"); t.grant("evolution", "build.npm")
        t.grant("evolution", "git.write"); t.grant("evolution", "domain.run")
        t.grant("evolution", "vault.write"); t.grant("evolution", "vault.create")
        # the ToolForge builds tools under tools/ only (LSME §5 scope)
        t.grant("forge", "vault.write", constraints={"prefix": "tools/"})
        t.grant("forge", "vault.create", constraints={"prefix": "tools/"})
        t.grant("debug", "fs.read"); t.grant("debug", "proc.spawn")
        t.grant("debug", "env.read")
        if username:
            t.grant(f"user:{username}", "fs.read")
            t.grant(f"user:{username}", "fs.list")
            t.grant(f"user:{username}", "fs.write")
            t.grant(f"user:{username}", "shell.exec")
            t.grant(f"user:{username}", "proc.spawn")
            t.grant(f"user:{username}", "proc.kill")
            t.grant(f"user:{username}", "net.fetch")
            t.grant(f"user:{username}", "web.search")
            t.grant(f"user:{username}", "test.cargo")
            t.grant(f"user:{username}", "test.python")
            t.grant(f"user:{username}", "build.cargo")
            t.grant(f"user:{username}", "build.npm")
            t.grant(f"user:{username}", "git.write")
            t.grant(f"user:{username}", "domain.run")
            t.grant(f"user:{username}", "env.read")
            t.grant(f"user:{username}", "undo")
        t.grant("user:admin", "fs.read"); t.grant("user:admin", "fs.list")
        t.grant("user:admin", "fs.write"); t.grant("user:admin", "shell.exec")
        t.grant("user:admin", "proc.spawn"); t.grant("user:admin", "proc.kill")
        t.grant("user:admin", "net.fetch"); t.grant("user:admin", "web.search")
        t.grant("user:admin", "test.cargo"); t.grant("user:admin", "test.python")
        t.grant("user:admin", "build.cargo"); t.grant("user:admin", "build.npm")
        t.grant("user:admin", "git.write"); t.grant("user:admin", "domain.run")
        t.grant("user:admin", "env.read"); t.grant("user:admin", "undo")
        t.grant("user:admin", "govern")
        return t
