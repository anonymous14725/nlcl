"""Pure-Python fallback plane for the compiled ``nlcl_rust`` extension.

Same class names and method signatures as the PyO3 bindings. Used only when
the extension is not built (or NLCL_NO_RUST=1): the hot path then runs in
Python. Cryptography is REAL Ed25519 — via PyNaCl when installed, else via
the self-tested pure-Python implementation (RFC 8032 vector checked at
import, fail-closed); hashes are blake2b (std library) — digests differ
from the Rust core's blake3 but are consistent within this backend.
"""
from __future__ import annotations

import hashlib


try:
    import nacl.signing as _nacl_signing
    _HAS_NACL = True
except ImportError:                                    # pragma: no cover
    _HAS_NACL = False


def blake3_like(data: bytes) -> bytes:
    """32-byte hash for this backend (blake2b-256; see the module docstring)."""
    return hashlib.blake2b(data, digest_size=32).digest()


if _HAS_NACL:
    def seed_key(seed_hex: str):
        """Ed25519 signing key from 32-byte hex (PyNaCl path)."""
        return _nacl_signing.SigningKey(bytes.fromhex(seed_hex.strip()))
else:
    from .ed25519 import _PySigningKey                # noqa: F401

    def seed_key(seed_hex: str):
        """Ed25519 signing key from 32-byte hex (pure-Python path)."""
        return _PySigningKey(bytes.fromhex(seed_hex.strip()))


def verify_ed25519(vk_hex: str, msg: bytes, sig: bytes) -> bool:
    if _HAS_NACL:
        try:
            import nacl.signing
            vk = nacl.signing.VerifyKey(bytes.fromhex(vk_hex))
            vk.verify(msg, sig)
            return True
        except Exception:                               # noqa: BLE001
            return False
    from .ed25519 import verify as _verify
    try:
        return _verify(bytes.fromhex(vk_hex), msg, sig)
    except (ValueError, TypeError):
        return False


# ------------------------------------------------------------------ import surface
from .message_bus import PyMessageBus, PyBusSubscription  # noqa: F401,E402
from .state_store import PyStateStore, PyStream, PySnapshotManager  # noqa: F401,E402
from .audit_chain import PyAuditChain  # noqa: F401,E402
from .gate_service import GateServiceG1G4, GateServiceLG1LG4  # noqa: F401,E402
from .quorum import PyQuorum, keypair_hex, verify_vote  # noqa: F401,E402
from .scheduler import PySagaScheduler, PyRaserRuntime  # noqa: F401,E402
from .registry import PyServiceRegistry  # noqa: F401,E402
from .tensor_buffer import PyTensorBuffer, PyBufferTransition  # noqa: F401,E402
from .determinism import DeterminismSentinelPy  # noqa: F401,E402
from .debug_bus import PyDebugBus, PyDebugSubscription  # noqa: F401,E402

__all__ = [
    "PyMessageBus", "PyBusSubscription", "PyStateStore", "PyStream",
    "PySnapshotManager", "PyAuditChain", "GateServiceG1G4", "GateServiceLG1LG4",
    "PyQuorum", "keypair_hex", "verify_vote", "PySagaScheduler", "PyRaserRuntime",
    "PyServiceRegistry", "PyTensorBuffer", "PyBufferTransition",
    "DeterminismSentinelPy", "PyDebugBus", "PyDebugSubscription",
    "blake3_like", "verify_ed25519",
]
