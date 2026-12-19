"""Reproduce the user's Windows bug faithfully: a fresh virtualenv with
NO pytest must still pass the unit.tests gate (built-in runner), the agent
must promote, and dislike must roll back.

Run from the repo root:

    python -m venv /tmp/nbvenv
    PYTHONPATH=$PWD /tmp/nbvenv/bin/python scripts/verify_no_pytest_venv.py

Exit code 0 = the Windows 2.2 failure is fixed.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    # 0. prove this interpreter really has no pytest (same probe form the
    # gate uses: python -m pytest, i.e. runpy's message, not a traceback)
    probe = subprocess.run(
        [sys.executable, "-m", "pytest", "--version"],
        capture_output=True, text=True)
    if probe.returncode == 0:
        print("SKIP: this interpreter HAS pytest — not the bug scenario")
        return 0
    err = (probe.stderr or "") + (probe.stdout or "")
    assert "No module named pytest" in err.replace("'", ""), err
    print("venv probe: no pytest — reproducing the Windows 2.2 bug scenario")

    from nlcl.governance import GovernanceService
    from nlcl.kernel._rust import backend
    from nlcl.language_path.core.ir import SystemState
    from nlcl.live.agent import BlueprintAgent
    from nlcl.live.environment import LiveEnvironment
    from nlcl.live.forge import ToolForge

    tmp = Path(tempfile.mkdtemp(prefix="nlcl-nbvenv-"))
    env = LiveEnvironment(tmp / "home", SystemState("venv-test"),
                          capability_checker=lambda *a: True,
                          monitoring_window_s=0.3, watch=False)
    forge = ToolForge.from_environment(env, governance=GovernanceService())
    agent = BlueprintAgent(forge, state=env.state, live=env,
                           home=tmp / "home")

    # 1. the agent works alone: goal -> blueprint -> 8 gates -> canary
    rep = agent.run()
    for ln in rep.lines:
        print(ln)
    unit = [g for s in rep.steps if s["action"] == "forge"
            for g in s["gates"] if g.startswith("unit.tests")]
    ok_gate = rep.state == "awaiting_approval" and unit \
        and unit[0].startswith("unit.tests: PASS") \
        and "built-in runner" in unit[0]
    print()
    print("OUTCOME:", rep.state)
    print("UNIT GATE:", unit[0] if unit else "missing")
    if not ok_gate:
        print("FAIL: the pytest-less venv still breaks the gate")
        env.shutdown()
        return 1

    # 2. dislike really rolls the work back
    out = agent.approve("dislike", "venv check")
    print("DISLIKE ->", out["state"], "rolled back:", out["rolled_back"])
    if out["state"] != "disliked_rolled_back" or not out["rolled_back"]:
        env.shutdown()
        return 1

    # 3. the memory survives a restart in the same home
    reborn = BlueprintAgent(forge, state=env.state, live=env,
                            home=tmp / "home")
    print("MEMORY:", reborn.ledger.summary())
    assert reborn.ledger.summary(), "the dislike must be remembered"
    env.shutdown()
    print()
    print(f"PASS: backend={backend()}, the Windows 2.2 bug is fixed — "
          "the agent promotes and rolls back without pytest anywhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
