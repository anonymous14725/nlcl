"""The installer: first run of the "OS" asks who owns the machine.

``nlcl install`` walks the owner through creating the admin account
(username + password, hidden input, strength checked) that every later boot
requires at login — the same credentials gate the REPL and the workbench.
"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path

from ..security.accounts import (AccountError, MIN_PASSWORD_LEN,
                                 UserStore)


def _ask(prompt: str, hidden: bool = False) -> str:
    try:
        return getpass.getpass(prompt) if hidden else input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def _ask_username() -> str:
    while True:
        name = _ask("  username (3-32 latin chars/digits): ").strip().lower()
        if not name:
            print("  ! must not be empty")
            continue
        if name == "?":
            continue
        return name


def _ask_password() -> str:
    while True:
        pw = _ask("  password (at least {} chars, hidden input): ".format(
            MIN_PASSWORD_LEN), hidden=True)
        if len(pw) < MIN_PASSWORD_LEN:
            print(f"  ! the password must be at least {MIN_PASSWORD_LEN} characters")
            continue
        pw2 = _ask("  repeat the password: ", hidden=True)
        if pw != pw2:
            print("  ! the two passwords differ; try again")
            continue
        return pw


def install(home: Path | str, *, interactive: bool = True,
            username: str | None = None, password: str | None = None,
            node_name: str = "nlcl-node-1") -> UserStore:
    """Create the owner account (and the home layout). Idempotent per user."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    store = UserStore(home)
    if interactive and username is None:
        print("┌─────────────────────────────────────────────┐")
        print("│  NLCL AgentOS — install                     │")
        print("│  Name the machine's owner; every later      │")
        print("│  boot and the Workbench require this login. │")
        print("└─────────────────────────────────────────────┘")
    try:
        if username is None or (interactive and password is None):
            username = username or _ask_username()
            password = password or _ask_password()
        user = store.create_user(username, password, role="admin")
    except AccountError as e:
        print(f"  ✗ {e}")
        raise
    print(f"  ✓ admin account created: {user.username}")
    # home layout per LSME §5.1
    for d in ("evolved/parsers", "evolved/tools", "evolved/domains",
              "evolved/rules", "evolved/patches", "state", "audit",
              "logs", "workspace", "secrets"):
        (home / d).mkdir(parents=True, exist_ok=True)
    # the per-install root of trust: generated NOW, never committed,
    # owner-only (0o600) — the audit/quorum signing key
    from .secrets import ensure_audit_signing_key
    key = ensure_audit_signing_key(home)
    print(f"  ✓ this install's audit signing key generated "
          f"({key[:8]}… — it never leaves this machine)")
    print(f"  ✓ node home layout ready at {home}")
    print(f"  ✓ next: python -m nlcl boot   (login with this account)")
    return store


def ensure_installed(home: Path | str, *, stdin_is_tty: bool | None = None) -> UserStore | None:
    """First-boot path: if nobody owns the node yet, run the wizard."""
    home = Path(home)
    store = UserStore(home)
    if store.installed:
        return store
    tty = sys.stdin.isatty() if stdin_is_tty is None else stdin_is_tty
    if not tty:
        return None                       # non-interactive contexts never prompt
    print("no user registered yet — first-run install:")
    return install(home)
