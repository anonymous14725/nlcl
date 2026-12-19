"""The Tool record and its signed manifest (Glass Box §4).

A tool is a versioned, capability-gated capability with a declared sandbox
policy and declared side effects.  A tool with undeclared side effects is
refused at registration.  Manifests are JSON (dependency-free) and signed:
Ed25519 via PyNaCl when the key is 32 bytes, HMAC-SHA256 otherwise.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PURE = "Pure"
FS = "Filesystem"
NET = "Network"
PROC = "Process"


def sign_manifest(manifest: dict, key_hex: str) -> str:
    """Deterministic signature over the canonical manifest body."""
    body = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    key = bytes.fromhex(key_hex) if key_hex else b""
    if len(key) == 32:
        try:
            from nacl.signing import SigningKey
            return "ed25519:" + SigningKey(key).sign(body).hex()
        except Exception:                                     # noqa: BLE001
            pass
    mac = hmac.new(key or b"nlcl-default", body, hashlib.sha256).hexdigest()
    return "hmac-sha256:" + mac


def verify_manifest(manifest: dict, signature: str, key_hex: str) -> bool:
    if not signature or ":" not in signature:
        return False
    return hmac.compare_digest(signature, sign_manifest(manifest, key_hex))


@dataclass
class Tool:
    name: str                          # "cargo.build"
    version: str = "1.0.0"
    description: str = ""
    capability: str = ""                # required capability id
    side_effects: list[str] = field(default_factory=lambda: [PURE])
    sandbox: dict = field(default_factory=dict)  # {level, timeout_s, memory_mb, network, writable}
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)
    implemented_by: str = "builtin"    # builtin | command | http
    handler: object = None             # builtin python callable (not serialized)
    available: object = None           # fn(env:dict) -> bool, env-aware registration
    tool_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    signature: str = ""

    # ------------------------------------------------------------------ manifest
    def manifest(self) -> dict:
        return {"tool": self.name, "version": self.version,
                "description": self.description, "capability": self.capability,
                "side_effects": self.side_effects, "sandbox": self.sandbox,
                "input_schema": self.input_schema, "output_schema": self.output_schema,
                "implemented_by": self.implemented_by}

    def sign(self, key_hex: str) -> None:
        self.signature = sign_manifest(self.manifest(), key_hex)

    @classmethod
    def from_manifest(cls, m: dict, handler=None, available=None) -> "Tool":
        return cls(name=m["tool"], version=m.get("version", "1.0.0"),
                  description=m.get("description", ""),
                  capability=m.get("capability", ""),
                  side_effects=m.get("side_effects", [PURE]),
                  sandbox=m.get("sandbox", {}),
                  input_schema=m.get("input_schema", {}),
                  output_schema=m.get("output_schema", {}),
                  implemented_by=m.get("implemented_by", "builtin"),
                  handler=handler, available=available)

    def load_manifest_file(path: Path) -> dict:
        return json.loads(Path(path).read_text(encoding="utf-8"))
