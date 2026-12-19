"""Login sessions: tokens issued after a successful UserStore verify."""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass

from .accounts import User, UserStore

DEFAULT_TTL_SECONDS = 8 * 3600


@dataclass
class Session:
    token: str
    username: str
    role: str
    expires_at: float

    @property
    def valid(self) -> bool:
        return time.time() < self.expires_at

    def to_dict(self) -> dict:
        return {"username": self.username, "role": self.role,
                "expires_at": self.expires_at}


class SessionManager:
    """In-memory bearer tokens (one process = one node; restart = re-login)."""

    def __init__(self, ttl: float = DEFAULT_TTL_SECONDS):
        self.ttl = ttl
        self._sessions: dict[str, Session] = {}

    def login(self, store: UserStore, username: str, password: str) -> Session:
        user = store.verify(username, password)       # raises AccountError
        token = secrets.token_urlsafe(32)
        s = Session(token, user.username, user.role, time.time() + self.ttl)
        self._sessions[token] = s
        return s

    def lookup(self, token: str | None) -> Session | None:
        s = self._sessions.get(token or "")
        if s is None or not s.valid:
            self._sessions.pop(token or "", None)
            return None
        return s

    def logout(self, token: str) -> None:
        self._sessions.pop(token, None)

    def prune(self) -> None:
        for t in [t for t, s in self._sessions.items() if not s.valid]:
            del self._sessions[t]
