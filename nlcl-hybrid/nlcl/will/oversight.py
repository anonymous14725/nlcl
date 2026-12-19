"""Automated Oversight — Countermeasure 4 (Appendix A.5).

The Glass Box upgraded from a viewer to a CONTROL-LOOP INPUT: the system
detects its own mistakes, diagnoses them, and corrects them without a
human.  The five components of A.5.4:

  SuccessCriteriaRegistry — the task's success criteria are SIGNED when
      the task starts; the agent cannot modify them (signature check
      on every read);
  TrajectoryRecorder — every step: input, action, output, state
      transition; the trajectory is what the loop replays;
  GroundTruthProvider — independent truth sources (simulation, device,
      audit replay); rectification requires their AGREEMENT;
  Teacher — analyses the first diverging step and produces a root-cause
      hypothesis ("step N failed because X");
  Rectifier — rolls back to before the diverging step, applies the
      correction, re-executes, re-verifies.  Bounded to 3 iterations;
      a task that cannot be corrected is QUARANTINED with a repair goal.

The demo scenario (used by tests and the REPL): a driver reads a sensor
whose response time exceeds the driver's initial timeout — the loop
sees the first diverging step, the teacher blames the timeout, the
correction raises it, the re-run converges.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

MAX_RECTIFY_ITERATIONS = 3          # A.5.6: rectification is bounded


def _sign(seed: bytes, payload: bytes) -> str:
    """Keyed BLAKE2b MAC (stdlib cryptography; the Rust core uses
    Ed25519 — see kernel/_rust).  Sufficient and honest for the loop."""
    return hashlib.blake2b(payload, key=seed, digest_size=32).hexdigest()


@dataclass
class Step:
    index: int
    name: str
    input: dict = field(default_factory=dict)
    action: str = ""
    output: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"index": self.index, "name": self.name, "input": self.input,
                "action": self.action, "output": self.output}


@dataclass
class OversightReport:
    oversight_id: str
    task_id: str
    success_criteria: list[str]
    outcome_match: bool = False
    diverging_step: int | None = None
    root_cause: str = ""
    correction: str = ""
    iterations: int = 0
    quarantined: bool = False
    final_outcome_match: bool = False

    def to_dict(self) -> dict:
        return {
            "oversight_id": self.oversight_id,
            "task_id": self.task_id,
            "success_criteria": self.success_criteria,
            "outcome_match": self.outcome_match,
            "diverging_step": self.diverging_step,
            "root_cause": self.root_cause,
            "correction": self.correction,
            "rectification": {
                "iterations": self.iterations,
                "re_executed": self.iterations > 0,
                "final_outcome_match": self.final_outcome_match,
            },
            "quarantined": self.quarantined,
        }

    def lines(self) -> list[str]:
        out = [f"oversight {self.oversight_id[:8]}: criteria="
               f"{self.success_criteria}",
               f"  outcome_match={self.outcome_match} "
               f"diverging_step={self.diverging_step}"]
        if self.root_cause:
            out.append(f"  root cause: {self.root_cause}")
        if self.correction:
            out.append(f"  correction: {self.correction} "
                       f"(iterations={self.iterations})")
        out.append(f"  final: {'OK' if self.final_outcome_match else 'QUARANTINED'}")
        return out


class SuccessCriteriaRegistry:
    """Criteria are signed at task start; every read verifies the
    signature — a modified criterion fails the verification (A.5.6)."""

    def __init__(self, seed: bytes = b"nlcl-oversight-seed"):
        self.seed = seed
        self._tasks: dict[str, dict] = {}

    def register(self, task_id: str, criteria: list[str]) -> dict:
        body = json.dumps(criteria, sort_keys=True).encode()
        rec = {"task_id": task_id, "criteria": criteria,
               "signature": _sign(self.seed, body)}
        self._tasks[task_id] = rec
        return rec

    def is_registered(self, task_id: str) -> bool:
        return task_id in self._tasks

    def verify(self, task_id: str) -> tuple[list[str], bool]:
        """Returns the SIGNED criteria and whether they are still intact."""
        rec = self._tasks.get(task_id)
        if rec is None:
            return [], False
        body = json.dumps(rec["criteria"], sort_keys=True).encode()
        ok = _sign(self.seed, body) == rec["signature"]
        return list(rec["criteria"]), ok


class TrajectoryRecorder:
    """Records every step of the agent's execution (A.5.4)."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.steps: list[Step] = []

    def record(self, name: str, input: dict, action: str, output: dict) -> Step:
        s = Step(len(self.steps), name, input, action, output)
        self.steps.append(s)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
        return s

    def up_to(self, index: int) -> list[Step]:
        """The trajectory BEFORE step `index` — the rollback point."""
        return self.steps[:index]

    def replace_from(self, index: int, steps: list[Step]) -> None:
        self.steps = self.steps[:index] + steps


class GroundTruthProvider:
    """Independent truth sources; rectification requires agreement
    across at least two of them (A.5.8)."""

    def __init__(self, providers: dict[str, object]):
        self.providers = providers      # name -> callable(step) -> bool

    def step_ok(self, step: Step) -> tuple[bool, bool]:
        """Returns (verdict, providers_agree)."""
        votes = {}
        for name, fn in self.providers.items():
            votes[name] = bool(fn(step))
        distinct = set(votes.values())
        agree = len(distinct) == 1 and len(votes) >= 2
        return all(votes.values()), agree


class Teacher:
    """Root-cause hypothesis for the first diverging step (A.5.4).

    The rule-based analyst is the offline default; `llm` can be wired to
    the trillion-parameter brain when a divergence resists the rules.
    """

    RULES = [
        (lambda io: "timeout" in json.dumps(io).lower(),
         "the step's timeout was too short for this device"),
        (lambda io: "checksum" in json.dumps(io).lower(),
         "the framing checksum did not match the device's expectation"),
        (lambda io: "locked" in json.dumps(io).lower(),
         "the device was still locked — the challenge-response was skipped"),
        (lambda io: "nan" in json.dumps(io).lower(),
         "the computation diverged — an unstable step size"),
    ]

    def diagnose(self, step: Step) -> tuple[str, str]:
        """Returns (root_cause, correction)."""
        io = {"input": step.input, "output": step.output}
        for matches, cause in self.RULES:
            if matches(io):
                return cause, self._correction_for(cause)
        return ("the step produced an unexpected output shape",
                "regenerate the step with stricter validation")

    @staticmethod
    def _correction_for(cause: str) -> str:
        if "timeout" in cause:
            return "increase timeout from 100ms to 500ms"
        if "checksum" in cause:
            return "recompute the checksum after the payload is finalised"
        if "locked" in cause:
            return "run the challenge-response handshake before reading"
        if "diverged" in cause:
            return "shrink the integrator step size"
        return "tighten the step's validation and retry"


class Rectifier:
    """Rollback -> correct -> re-execute -> re-verify, bounded (A.5.4)."""

    def __init__(self, executor, criteria_registry, ground_truth, teacher):
        """`executor(step, correction) -> Step` re-runs one step with the
        correction applied."""
        self.executor = executor
        self.registry = criteria_registry
        self.truth = ground_truth
        self.teacher = teacher

    def rectify(self, task_id: str, trajectory: TrajectoryRecorder,
                diverging: int, report: OversightReport) -> bool:
        """Returns True when the re-executed trajectory finally matches."""
        step = trajectory.steps[diverging]
        for attempt in range(1, MAX_RECTIFY_ITERATIONS + 1):
            report.iterations = attempt
            root, correction = self.teacher.diagnose(step)
            report.root_cause, report.correction = root, correction
            new_step = self.executor(step, correction)
            trajectory.replace_from(diverging, [new_step])
            ok, agree = self.truth.step_ok(new_step)
            if ok and agree:
                report.final_outcome_match = True
                return True
            step = new_step
        report.quarantined = True
        return False


class OversightLoop:
    """A.5.3's four steps: verify outcome, align trajectory, diagnose,
    rectify (bounded)."""

    def __init__(self, registry=None, ground_truth=None, teacher=None,
                 rectifier_executor=None):
        self.registry = registry or SuccessCriteriaRegistry()
        self.teacher = teacher or Teacher()
        self.ground_truth = ground_truth
        self.executor = rectifier_executor or (lambda step, corr: step)

    def run(self, task_id: str, criteria: list[str],
            trajectory: TrajectoryRecorder,
            ground_truth: GroundTruthProvider | None = None) -> OversightReport:
        truth = ground_truth or self.ground_truth
        rep = OversightReport(oversight_id=str(uuid.uuid4()), task_id=task_id,
                              success_criteria=criteria)
        # criteria are signed at task start (A.5.4); a later claim that
        # does not match the signed record is tampering -> quarantine
        if self.registry.is_registered(task_id):
            stored, intact = self.registry.verify(task_id)
            if not intact or list(stored) != list(criteria):
                rep.quarantined = True
                rep.root_cause = ("criteria tampering detected: the claim "
                                  "does not match the signed record")
                return rep
        else:
            self.registry.register(task_id, criteria)
        # STEP 2 — step-level trajectory alignment: find the first diverging
        for step in trajectory.steps:
            ok, agree = truth.step_ok(step)
            if not ok:
                rep.diverging_step = step.index
                break
        if rep.diverging_step is None:
            rep.outcome_match = rep.final_outcome_match = True
            return rep
        # STEPS 3+4 — diagnose and rectify (bounded)
        r = Rectifier(self.executor, self.registry, truth, self.teacher)
        r.rectify(task_id, trajectory, rep.diverging_step, rep)
        return rep
