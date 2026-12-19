"""Shared models (dataclass schemas; pydantic-free so the package has no hard dep)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class SafeModeReason(str, Enum):
    AUDIT_CHAIN_INVALID = "audit_chain_invalid"
    HEALTH_PROBE_FAILED = "health_probe_failed"
    BAD_CONFIG = "bad_config"
    STATE_RECOVERY_FAILED = "state_recovery_failed"
    AUTH_REQUIRED = "auth_required"


@dataclass
class BootConfig:
    node_id: str = "nlcl-node-1"
    audit_chain_path: str = ".nlcl/audit.jsonl"
    # EMPTY means per-install: boot generates/loads <home>/secrets/
    # audit_signing_key.hex (see nlcl.boot.secrets).  A shipped key is a
    # hard boot failure (WeakKeyError -> BAD_CONFIG).
    audit_signing_key_hex: str = ""
    governance_peers: list[str] = field(default_factory=lambda: ["nlcl-node-2", "nlcl-node-3"])
    quorum_threshold: int = 2
    corpus_path: str | None = None
    state_dir: str = ".nlcl/state"
    home: str = ".nlcl"
    profile: str = "mid"
    tier: str = "mid"
    llm_backend: str | None = None
    auto_distill: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_toml(path: Path) -> "BootConfig":
        import tomllib
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        raw = dict(raw.get("nlcl", raw))
        known = {f for f in BootConfig.__dataclass_fields__}
        return BootConfig(**{k: v for k, v in raw.items() if k in known})


@dataclass
class DebugCase:
    case_id: str
    event: dict
    debuggers: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    routing: str = "evolution"   # evolution | governance | human

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "event": self.event, "routing": self.routing,
                "debuggers": self.debuggers, "errors": self.errors}


@dataclass
class Candidate:
    candidate_id: str
    goal_id: str
    kind: str                      # "lexicon_rule" | "distillation" | "domain_word" | ...
    payload: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    risk_class: str = "C"
    digest: str = ""

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "goal_id": self.goal_id,
                "kind": self.kind, "payload": self.payload,
                "evidence": self.evidence, "risk_class": self.risk_class,
                "digest": self.digest}


@dataclass
class AdmissionDecision:
    passed: bool
    token: str = ""
    gate_verdicts: list[dict] = field(default_factory=list)
    diagnosis: str = ""
    risk_class: str = "C"
    human_approval_required: bool = False
