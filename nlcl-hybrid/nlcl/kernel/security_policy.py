"""Security policy (Python side; Ed25519 lives in the Rust core / PyNaCl fallback)."""
from __future__ import annotations

import hashlib


class SecurityPolicy:
    """Admission-token checks and digest policy for agent code.

    The crypto invariants (signing, verification) are owned by the Rust core;
    this is the policy layer: which digests may run, tenant isolation rules,
    and audit-token binding.
    """

    def __init__(self, allowed_digests: set[str] | None = None):
        self.allowed = set(allowed_digests or [])

    @staticmethod
    def digest(code: str) -> str:
        return hashlib.sha256(code.encode("utf-8")).hexdigest()

    def admit(self, code_digest: str) -> bool:
        return code_digest in self.allowed

    def bind_token(self, code_digest: str, tenant: str) -> str:
        return hashlib.sha256((code_digest + tenant).encode()).hexdigest()[:32]

    def check_token(self, code_digest: str, tenant: str, token: str) -> bool:
        return self.bind_token(code_digest, tenant) == token
