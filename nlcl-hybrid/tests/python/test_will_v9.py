"""Acceptance tests — Countermeasure 4: Automated Oversight (A.5.7) and
the autonomous pip manager (Layer 6)."""
import pytest

from nlcl.will import (OversightLoop, SuccessCriteriaRegistry,
                       TrajectoryRecorder, GroundTruthProvider, Teacher,
                       PipManager)
from nlcl.will.oversight import Step, MAX_RECTIFY_ITERATIONS


def _timeout_trajectory():
    """The A.5.3 scenario: a driver whose timeout is too short."""
    traj = TrajectoryRecorder()
    traj.record("capture", {}, "capture", {"ok": True})
    traj.record("handshake", {}, "unlock", {"ok": True})
    traj.record("read", {"timeout_ms": 100}, "read_sample",
               {"ok": False, "error": "timeout", "raw": "00 00 00 00"})
    traj.record("parse", {}, "parse", {"ok": True})
    return traj


def _truth():
    return GroundTruthProvider({
        "simulation": lambda s: s.output.get("ok", False),
        "device": lambda s: s.output.get("ok", False)})


def _fixing_executor(step, correction):
    return Step(step.index, step.name, {"timeout_ms": 500}, step.action,
                {"ok": True, "raw": "T=21.53"})


def _broken_executor(step, correction):
    return Step(step.index, step.name, step.input, step.action,
                {"ok": False, "error": "timeout"})


def test_outcome_verification():
    """A.5.7: a fully aligned trajectory matches without rectification."""
    traj = TrajectoryRecorder()
    traj.record("a", {}, "x", {"ok": True})
    rep = OversightLoop().run("t-ok", ["c"], traj, _truth())
    assert rep.outcome_match and rep.final_outcome_match
    assert rep.diverging_step is None and rep.iterations == 0


def test_step_alignment():
    """A.5.7: the loop identifies the FIRST diverging step (index 2, not 3)."""
    loop = OversightLoop(rectifier_executor=_fixing_executor)
    rep = loop.run("t-align", ["criteria"], _timeout_trajectory(), _truth())
    assert rep.diverging_step == 2


def test_root_cause_diagnosis():
    """A.5.7: the teacher's hypothesis matches the known root cause."""
    teacher = Teacher()
    step = Step(2, "read", {"timeout_ms": 100}, "read_sample",
                {"ok": False, "error": "timeout"})
    cause, correction = teacher.diagnose(step)
    assert "timeout" in cause
    assert "500" in correction


def test_rectification():
    """A.5.7: re-execution with the correction succeeds; the trajectory's
    diverging step is replaced by the fixed one."""
    traj = _timeout_trajectory()
    loop = OversightLoop(rectifier_executor=_fixing_executor)
    rep = loop.run("t-rect", ["criteria"], traj, _truth())
    assert rep.final_outcome_match and rep.iterations == 1
    assert traj.steps[2].output["ok"] is True
    assert traj.steps[2].input["timeout_ms"] == 500


def test_bounded_iterations():
    """A.5.7: a task that cannot be corrected is quarantined after
    exactly MAX_RECTIFY_ITERATIONS (3) — no infinite loop."""
    traj = _timeout_trajectory()
    loop = OversightLoop(rectifier_executor=_broken_executor)
    rep = loop.run("t-quar", ["criteria"], traj, _truth())
    assert rep.quarantined and not rep.final_outcome_match
    assert rep.iterations == MAX_RECTIFY_ITERATIONS == 3


def test_criteria_tampering_detected():
    """A.5.6: signed criteria cannot be modified by the agent — a claim
    that differs from the signed record is refused."""
    reg = SuccessCriteriaRegistry()
    loop = OversightLoop(rectifier_executor=_fixing_executor,
                         registry=reg)
    traj = _timeout_trajectory()
    rep = loop.run("t-tamper", ["original criteria"], traj, _truth())
    assert rep.quarantined is False or rep.final_outcome_match
    # now the agent claims different criteria for the SAME task
    rep2 = loop.run("t-tamper", ["hacked criteria"], traj, _truth())
    assert rep2.quarantined and "tampering" in rep2.root_cause


def test_multi_provider_disagreement():
    """A.5.8: when ground-truth providers disagree, rectification is
    refused (agreement is required)."""
    truth = GroundTruthProvider({
        "sim": lambda s: True,          # optimistic simulator
        "device": lambda s: False,      # the hardware disagrees
    })
    traj = _timeout_trajectory()
    loop = OversightLoop(rectifier_executor=_fixing_executor)
    rep = loop.run("t-disagree", ["criteria"], traj, truth)
    assert rep.final_outcome_match is False
    assert rep.quarantined is True


# ---------------------------------------------------------------- pip ---
def test_pip_resolves_live_module(tmp_path):
    pm = PipManager(tmp_path)
    rep = pm.install("numpy")
    assert rep.status == "resolved"          # already importable: no pip run


def test_pip_sandbox_admit_and_memory(tmp_path):
    """A fake runner 'installs' a module into the sandbox; the manager
    verifies the import FROM the sandbox, admits it, and remembers."""
    from pathlib import Path

    def fake_runner(argv):
        target = Path(argv[argv.index("--target") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "fuzzmod.py").write_text("VALUE = 42\n")
        return 0, "ok"

    pm = PipManager(tmp_path, runner=fake_runner)
    rep = pm.install("fuzzmod")
    assert rep.status == "admitted"
    import fuzzmod
    assert fuzzmod.VALUE == 42
    assert pm.resolve("fuzzmod") == "fuzzmod"      # remembered


def test_pip_rollback_on_bad_package(tmp_path):
    """A package that 'installs' but does not import is rolled back
    (sandbox deleted) and NOT remembered."""
    def fake_runner(argv):
        target = Path(argv[argv.index("--target") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "not_the_module.py").write_text("x = 1\n")
        return 0, "ok"

    from pathlib import Path
    pm = PipManager(tmp_path, runner=fake_runner)
    rep = pm.install("ghostmod")
    assert rep.status == "rolled-back"
    assert "verify failed" in rep.notes[0]
    assert pm.resolve("ghostmod") == "ghostmod"    # alias fallback, not memory


def test_pip_offline_failure_is_recorded(tmp_path):
    pm = PipManager(tmp_path, runner=lambda argv: (1, "no network"))
    rep = pm.install("nonexistent_pkg_zz")
    assert rep.status == "rolled-back"
    assert any("offline" in n or "non-zero" in n for n in rep.notes)
