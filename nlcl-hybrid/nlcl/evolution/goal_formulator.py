"""Goal formulator: which weakness should the system evolve against?"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Goal:
    goal_id: str
    kind: str                       # "silent_error" | "coverage_gap" | "failure_ledger"
    description: str
    evidence: dict = field(default_factory=dict)
    risk_class: str = "C"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"goal_id": self.goal_id, "kind": self.kind,
                "description": self.description, "evidence": self.evidence,
                "risk_class": self.risk_class}


class GoalFormulator:
    """Reads the benchmark + failure ledger and formulates ONE concrete goal."""

    def __init__(self, pipeline=None, ledger=None, benchmark=None):
        self.pipeline = pipeline
        self.ledger = ledger
        self.benchmark = benchmark
        self.goals: list[Goal] = []
        self._last_report = None

    def identify_weakness(self) -> Goal | None:
        if self.benchmark is not None:
            rep = self.benchmark.run(self.pipeline) if self.pipeline else None
            self._last_report = rep
            if rep is not None and rep.silent > 0:
                worst = [c for c in rep.cases if c.verdict == "silent"]
                g = Goal(str(uuid.uuid4())[:8], "silent_error",
                         f"{len(worst)} silent-error case(s) in the held-out probe",
                         {"cases": [{"s": c.sentence, "family": c.family} for c in worst[:5]]})
                self.goals.append(g)
                return g
        if self.ledger is not None:
            guards = self.ledger.guards()
            if guards:
                g = Goal(str(uuid.uuid4())[:8], "failure_ledger",
                         f"{len(guards)} recorded failure(s) to replay as guards",
                         {"guards": guards[:5]})
                self.goals.append(g)
                return g
        return None

    def last_report(self):
        return self._last_report
