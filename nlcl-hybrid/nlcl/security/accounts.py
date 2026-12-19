"""User accounts: the OS-style login gate (Glass Box + LSME, install-time setup).

Passwords are never stored: PBKDF2-HMAC-SHA256 (150k iterations, 16-byte salt,
per-user) keeps only a verifier.  Verification is constant-time, failed
attempts lock the account for a cooldown (fail-closed against brute force),
and the store is written with owner-only permissions where the OS supports it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import uuid
from pathlib import Path

PBKDF2_ITERATIONS = 150_000
SALT_BYTES = 16
LOCKOUT_AFTER = 5
LOCKOUT_SECONDS = 60.0
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
MIN_PASSWORD_LEN = 8


class AccountError(Exception):
    """Raised for every account failure — the caller shows it verbatim."""


def _slow_hash(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                              bytes.fromhex(salt_hex), PBKDF2_ITERATIONS)
    return dk.hex()


def _restrict(path: Path) -> None:
    try:                                   # POSIX only; Windows inherits ACLs
        os.chmod(path, 0o600)
    except OSError:
        pass


class User:
    def __init__(self, username: str, salt_hex: str, verifier_hex: str,
                 role: str = "user", created_at: float | None = None,
                 failed_attempts: int = 0, locked_until: float = 0.0):
        self.username = username
        self.salt_hex = salt_hex
        self.verifier_hex = verifier_hex
        self.role = role
        self.created_at = created_at or time.time()
        self.failed_attempts = failed_attempts
        self.locked_until = locked_until

    def to_dict(self) -> dict:
        return {"username": self.username, "salt": self.salt_hex,
                "verifier": self.verifier_hex, "role": self.role,
                "created_at": self.created_at,
                "failed_attempts": self.failed_attempts,
                "locked_until": self.locked_until}

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class UserStore:
    """The user database of the node: <home>/users.json."""

    def __init__(self, home: Path | str):
        self.path = Path(home) / "users.json"
        self.users: dict[str, User] = {}
        self._load()

    # ------------------------------------------------------------- persistence
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for d in raw.get("users", []):
                u = User(d["username"], d["salt"], d["verifier"],
                         d.get("role", "user"), d.get("created_at"),
                         d.get("failed_attempts", 0), d.get("locked_until", 0.0))
                self.users[u.username] = u
        except (OSError, ValueError, KeyError):
            # a corrupt user store is an empty one: fail-closed means nobody
            # logs in until the admin reinstalls; the boot log says why.
            self.users = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"users": [u.to_dict() for u in self.users.values()], "version": 1},
            ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)
        _restrict(self.path)

    # ------------------------------------------------------------------ install
    @property
    def installed(self) -> bool:
        return len(self.users) > 0 and self.path.exists()

    def create_user(self, username: str, password: str, role: str = "user",
                    *, allow_weak: bool = False) -> User:
        username = (username or "").strip().lower()
        if not USERNAME_RE.match(username):
            raise AccountError(
                f"invalid username '{username}': 3-32 chars, start with a "
                "letter/digit, only [a-z0-9_.-]")
        if username in self.users:
            raise AccountError(f"user '{username}' already exists")
        if not allow_weak and len(password or "") < MIN_PASSWORD_LEN:
            raise AccountError(f"password too short: use at least {MIN_PASSWORD_LEN} characters")
        salt = uuid.uuid4().hex + uuid.uuid4().hex[:16]        # 16 bytes hex
        u = User(username, salt, _slow_hash(password, salt), role)
        self.users[username] = u
        self._save()
        return u

    # -------------------------------------------------------------------- login
    def verify(self, username: str, password: str) -> User:
        """Return the user on success; raise AccountError otherwise."""
        u = self.users.get((username or "").strip().lower())
        if u is None:
            # burn the same time so a missing user is indistinguishable
            _slow_hash(password or "", uuid.uuid4().hex + uuid.uuid4().hex[:16])
            raise AccountError("wrong username or password")
        now = time.time()
        if u.locked_until > now:
            raise AccountError(
                f"account locked, try again in {int(u.locked_until - now) + 1}s")
        good = hmac.compare_digest(_slow_hash(password or "", u.salt_hex),
                                   u.verifier_hex)
        if good:
            u.failed_attempts, u.locked_until = 0, 0.0
            self._save()
            return u
        u.failed_attempts += 1
        if u.failed_attempts >= LOCKOUT_AFTER:
            u.locked_until = now + LOCKOUT_SECONDS
            u.failed_attempts = 0
        self._save()
        if u.locked_until > now:
            raise AccountError(f"account locked for {int(LOCKOUT_SECONDS)}s "
                               "(too many failed attempts)")
        raise AccountError("wrong username or password")

    def change_password(self, username: str, old_password: str,
                        new_password: str) -> None:
        """Change a user's password after verifying the old one (the
        Workbench 'change my password' path; the OS shadow entry is synced
        by the caller when running as root)."""
        user = self.verify(username, old_password)      # raises AccountError
        salt = uuid.uuid4().hex + uuid.uuid4().hex[:16]
        user.salt_hex, user.verifier_hex = salt, _slow_hash(new_password, salt)
        self._save()

    def delete_user(self, username: str) -> None:
        if (username or "").strip().lower() not in self.users:
            raise AccountError(f"no user '{username}'")
        if len(self.users) == 1:
            raise AccountError("cannot delete the last user")
        del self.users[(username or "").strip().lower()]
        self._save()
