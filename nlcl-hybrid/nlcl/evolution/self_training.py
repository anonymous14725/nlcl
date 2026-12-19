"""Self-training: replay the failure ledger as must-not-execute guards.

`nlcl train` (or `:train`) reads failures.jsonl and re-runs every recorded
refusal: the system must STILL refuse it after any evolution. A recorded
failure that now executes silently is a regression and blocks the change.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainReport:
    guards_total: int = 0
    still_refused: int = 0
    regressions: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.regressions


class SelfTrainer:
    def __init__(self, pipeline, ledger):
        self.pipeline = pipeline
        self.ledger = ledger

    def train(self) -> TrainReport:
        rep = TrainReport()
        for g in self.ledger.guards():
            rep.guards_total += 1
            try:
                lines = self.pipeline.process(g["text"])
            except Exception as e:                          # noqa: BLE001
                rep.regressions.append({"text": g["text"], "error": str(e)[:120]})
                continue
            if any(str(ln).startswith("?") for ln in lines):
                rep.still_refused += 1
            else:
                rep.regressions.append({"text": g["text"], "lines": [str(l)[:80] for l in lines[:2]]})
        return rep
