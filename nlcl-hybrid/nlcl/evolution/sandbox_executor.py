"""Sandbox executor: candidates run read-only on a clone; evidence is recorded."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field


@dataclass
class SandboxResult:
    candidate_id: str
    ran: bool
    evidence: dict = field(default_factory=dict)
    stdout: list[str] = field(default_factory=list)


class SandboxExecutor:
    """Runs a candidate against a CLONE of the live state (never the live one)."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def run(self, candidate: dict) -> SandboxResult:
        from ..language_path.applier import Interpreter
        st = copy.deepcopy(self.pipeline.state)
        interp = Interpreter(st, self.pipeline.modules)
        ops = candidate.get("evidence", {}).get("ops", [])
        try:
            res = interp.apply_all(list(ops))
            return SandboxResult(candidate.get("candidate_id", "?"), True,
                                 {"changed": res.changed, "messages": res.messages[:5],
                                  "entities": len(st.entities)},
                                 [f"  {m}" for m in res.messages[:5]])
        except Exception as e:                              # noqa: BLE001
            return SandboxResult(candidate.get("candidate_id", "?"), False,
                                 {"error": str(e)[:200]}, [])
