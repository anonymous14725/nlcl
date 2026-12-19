"""Per-install secret material (the root of trust for audit + quorum).

THE RULE: signing keys are NEVER shipped with the repository.  A key in
`git` is a key the whole world owns — anyone could then forge audit
leaves and quorum votes with perfectly valid signatures.  (The v3.0
configs shipped the 32-byte demo key ``"42"*32``; that was the most
serious finding of the external security review, and this module is
the fix.)

On first boot/install, `ensure_audit_signing_key` generates a fresh
32-byte key with `secrets.token_bytes`, stores it under
``<home>/secrets/audit_signing_key.hex`` with owner-only permissions
(0o600 on POSIX, best-effort elsewhere) and returns its hex.  Later
runs read the same file: one install, one key, one audit identity.

`reject_weak_key` fails-closed on the known demo/weak values, so an
old config can never silently resurrect the shipped key.
"""
from __future__ import annotations

import os
import secrets as _secrets
from pathlib import Path

# the demo value shipped by the broken v3.0 configs — permanently banned
KNOWN_DEMO_KEY = ("42" * 32)
BANNED_KEYS = frozenset({KNOWN_DEMO_KEY, "00" * 32, "ff" * 32})


class WeakKeyError(ValueError):
    """A shipped/known-weak key was found where a per-install key is
    required — fail-closed."""


def reject_weak_key(key_hex: str, *, context: str = "signing key") -> None:
    """Fail-closed on banned keys (all-zeros, all-ones, the demo 42s)."""
    k = (key_hex or "").strip().lower()
    if k in BANNED_KEYS:
        raise WeakKeyError(
            f"{context} is a shipped/known-weak key — generate a real "
            f"per-install key (boot does this automatically; never commit "
            f"it). See nlcl/boot/secrets.py.")


def _secure_write(path: Path, data: str) -> None:
    """Atomic, owner-only write (0o600 on POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:                                       # pragma: no cover
        pass              # Windows: ACLs instead; the parent dir is user-only
    os.replace(tmp, path)


def ensure_audit_signing_key(home: Path | str) -> str:
    """Return the hex of this install's audit/quorum signing key,
    creating it on first use.  Never committed, never in a TOML."""
    key_file = Path(home) / "secrets" / "audit_signing_key.hex"
    if key_file.exists():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            reject_weak_key(key, context=str(key_file))
            return key
    key = _secrets.token_bytes(32).hex()
    _secure_write(key_file, key + "\n")
    return key


def resolve_signing_key(configured_hex: str, home: Path | str) -> str:
    """The key a boot must use, fail-closed.

    * configured_hex empty/absent  -> per-install key file (the norm).
    * configured_hex set           -> must NOT be a shipped/weak key;
      the operator pinned a key on purpose (e.g. a provisioned HSM
      export), so honour it — after the weak-key check.
    """
    configured = (configured_hex or "").strip()
    if not configured:
        return ensure_audit_signing_key(home)
    reject_weak_key(configured, context="config audit_signing_key_hex")
    return configured
