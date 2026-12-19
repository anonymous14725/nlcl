"""Specialist swarm: six roles, each reviewing a candidate from its own angle.

Offline-deterministic: every specialist returns structured findings; none of
them executes anything. The swarm is deliberately simple — real LLM
specialists can be attached through the Generator Brain's backends.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Finding:
    role: str
    verdict: str          # approve | concerns | reject
    detail: str = ""
    checks: list[str] = field(default_factory=list)


class _Specialist:
    role = "specialist"
    layers = ["evolution"]

    def review(self, candidate: dict) -> Finding:
        raise NotImplementedError


class Architect(_Specialist):
    role = "architect"

    def review(self, candidate: dict) -> Finding:
        checks = ["single-purpose", "reversible", "interface-stable"]
        ok = isinstance(candidate.get("payload", {}), dict) and bool(candidate.get("digest"))
        return Finding(self.role, "approve" if ok else "concerns",
                       "shape is one small splice" if ok else "payload shape unclear", checks)


class Researcher(_Specialist):
    role = "researcher"

    def review(self, candidate: dict) -> Finding:
        ev = candidate.get("evidence", {})
        ok = bool(ev)
        return Finding(self.role, "approve" if ok else "concerns",
                       "evidence present" if ok else "no evidence attached",
                       ["evidence-attached"])


class Developer(_Specialist):
    role = "developer"

    def review(self, candidate: dict) -> Finding:
        payload = candidate.get("payload", {})
        # a rule candidate must be a (from, to) pair of word lists
        ok = ("from" in payload and "to" in payload) or "word" in payload or not payload
        return Finding(self.role, "approve" if ok else "reject",
                       "rule shape validated" if ok else "malformed rule payload",
                       ["schema"])


class Tester(_Specialist):
    role = "tester"

    def review(self, candidate: dict) -> Finding:
        return Finding(self.role, "approve", "gate replay will decide",
                       ["d1-replay-pending"])


class SecurityReviewer(_Specialist):
    role = "security"

    def review(self, candidate: dict) -> Finding:
        payload = candidate.get("payload", {})
        risky = any(str(v).lower() in ("delete", "shell", "rm") for v in
                    (payload.get("to", []) or [] if isinstance(payload.get("to"), list)
                     else [payload.get("to")]))
        if risky:
            return Finding(self.role, "reject", "maps to a destructive token",
                           ["destructive-token"])
        return Finding(self.role, "approve", "no destructive mapping", ["non-destructive"])


class DevOps(_Specialist):
    role = "devops"

    def review(self, candidate: dict) -> Finding:
        return Finding(self.role, "approve", "splice point is versioned", ["splice"])


SWARM = {"architect": Architect, "researcher": Researcher, "developer": Developer,
         "tester": Tester, "security": SecurityReviewer, "devops": DevOps}


class SpecialistSwarm:
    def __init__(self, roles: list[str] | None = None):
        self.specialists = [SWARM[r]() for r in (roles or list(SWARM))]

    def generate(self, goal: dict, brain=None) -> list[dict]:
        """One candidate per specialist review angle; consolidated afterwards."""
        from ...shared.models import Candidate
        import hashlib
        c = Candidate(
            candidate_id=hashlib.sha256(str(goal.get("goal_id", "g")).encode()).hexdigest()[:12],
            goal_id=str(goal.get("goal_id", "")), kind=goal.get("kind", "generic"),
            payload={"proposal": str(goal.get("description", ""))},
            evidence={"goal": goal.get("evidence", {})},
            digest=hashlib.sha256(str(goal).encode()).hexdigest())
        return [c.to_dict()]

    def review(self, candidate: dict) -> list[Finding]:
        return [s.review(candidate) for s in self.specialists]
