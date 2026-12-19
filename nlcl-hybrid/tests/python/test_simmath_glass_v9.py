"""Tests — Layer 5 (simulation & math), Layer 7 (glass box), the v9
facade, and the standalone AgenticOS entry points."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nlcl.simmath import (PhysicsBridge, SymbolicEngine, sympy_available,
                          pybullet_available, encode_trajectory,
                          encode_expression)
from nlcl.glassbox import GlassBox, CommandLog, NeuralTrace


# ------------------------------------------------------------------ L5 ---
def test_thermal_couple_converges_to_sensor():
    bridge = PhysicsBridge()
    long_run = bridge.simulate_sensor_effect([25.0] * 8,
                                            steps_per_reading=4000)
    assert long_run.final_state["temperature"] == pytest.approx(25.0, abs=0.1)
    assert long_run.final_state["final_tracking_error"] < 0.1


def test_vibration_is_damped_and_finite():
    bridge = PhysicsBridge(dt=0.01)
    res = bridge.simulate_vibration(freq_hz=50.0, amplitude=0.01,
                                    damping=0.4, steps=400)
    peak = res.final_state["peak_amplitude"]
    assert 0 < peak <= 0.01                      # decays, never explodes
    assert math.isfinite(res.final_state["position"])


def test_symbolic_builtin_polynomials():
    e = SymbolicEngine("builtin")
    res = e.run("(x + 1) * (x - 2)")
    assert res.simplified == "1*x**2 - 1*x - 2"
    assert e.run("(x+2)**2").simplified == "1*x**2 + 4*x + 4"
    assert e.run("sqrt(2)*sin(pi/4)").value == pytest.approx(1.0)


def test_symbolic_builtin_matches_python_eval():
    e = SymbolicEngine("builtin")
    for x in (-2.0, 0.0, 1.5, 3.7):
        got = e.run("2*(x+3)*(x-1)", at=x).value
        assert got == pytest.approx(2 * (x + 3) * (x - 1))


def test_symbolic_builtin_rejects_garbage():
    e = SymbolicEngine("builtin")
    for expr in ("(x+1", "x $ 2", "foo(x)"):
        with pytest.raises(ValueError):
            e.run(expr)


def test_symbolic_sympy_parity():
    """When sympy is installed both backends agree on (x+1)*(x-2) —
    evaluated at a point, so term order cannot mask a difference (the
    old body threw the sympy comparison away behind `if False`)."""
    if not sympy_available():
        pytest.skip("sympy not installed")
    x = 2.718
    sym = SymbolicEngine("sympy").run("(x + 1) * (x - 2)", at=x).value
    builtin = SymbolicEngine("builtin").run("(x + 1) * (x - 2)", at=x).value
    expected = (x + 1) * (x - 2)
    assert sym == pytest.approx(expected)
    assert builtin == pytest.approx(expected)


def test_tensor_encoding_shapes():
    t = encode_trajectory([[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]])
    assert t.shape == (1, 3, 4, 3)
    assert np.isfinite(t).all()
    e = SymbolicEngine("builtin").run("x**2 + 2*x + 1")
    et = encode_expression(e)
    assert et.shape == (1, 1, 8, 3)


# ------------------------------------------------------------------ L7 ---
def test_command_log_chain_and_merkle(tmp_path):
    log = CommandLog(tmp_path / "cmd.jsonl")
    log.append("capture usb traffic", "agent")
    log.append("scaffold driver", "agent")
    log.append("pip install pyusb", "pip-manager")
    assert log.verify() is True
    root = log.merkle_root()
    # tampering with the middle entry breaks the chain
    log.leaves[1]["command"] = "rm -rf / (evil)"
    assert log.verify() is False
    # the merkle root is over the ORIGINAL hashes -> still deterministic
    assert isinstance(root, str) and len(root) == 32   # 16 bytes hex


def test_command_log_persistence(tmp_path):
    p = tmp_path / "cmd.jsonl"
    CommandLog(p).append("one", "agent")
    CommandLog(p).append("two", "agent")
    reloaded = CommandLog(p)
    assert [l["command"] for l in reloaded.leaves] == ["one", "two"]
    assert reloaded.verify() is True


def test_neural_trace_and_snapshot_isolation(tmp_path):
    gb = GlassBox(tmp_path)
    gb.tensors.attach("broken", lambda: 1 / 0)     # a failing provider
    gb.tensors.attach("fine", lambda: {"ok": True})
    snap = gb.tensors.snapshot()
    assert "error" in snap["broken"]               # fails soft, not hard
    assert snap["fine"] == {"ok": True}
    gb.neural.record("decision", {"a": 0.9, "b": -0.2})
    lines = gb.neural.render()
    assert "decision" in lines[1] and "a" in lines[2]


# ---------------------------------------------------------------- facade --
def test_v9_facade_all_layers(tmp_path):
    from nlcl.v9 import build_v9
    v = build_v9(tmp_path)
    rep = v.brain(tokens=60)
    # prediction-quality hit rate on a 60-token cold start (the predictor
    # is still warming up; residency stays near 1 either way)
    assert rep.latency_metrics["prefetch_hit_rate"] >= 0.30
    assert rep.latency_metrics["resident_rate"] >= 0.9
    cards = v.device()
    assert all(c.verdict == "admitted" for c in cards)
    trep = v.tensor()
    assert trep.coordination["final_conflicts"] == 0
    thermal, vib, res = v.sim()
    assert thermal.final_state["temperature"] > 20.0
    pip_rep, ov = v.will()
    assert pip_rep.status in ("resolved", "admitted")
    assert ov.final_outcome_match is True
    k, mc = v.kernel()
    try:
        assert k.card()["state"] == "running"
        assert mc["ok"] is True
    finally:
        k.shutdown()
    snap = v.glass.snapshot()
    assert "tensor_state" in snap and "command_log" in snap
    assert snap["command_log"]["verified"] is True
    assert len(snap["command_log"]["tail"]) >= 1


# ------------------------------------------------------------ entry points
def test_agenticos_launcher_help():
    """The standalone launcher (no `python -m nlcl`) resolves the package
    and dispatches the CLI."""
    repo = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, str(repo / "agenticos.py"), "--help"],
                       capture_output=True, text=True, timeout=120,
                       env={"PATH": "/usr/bin:/bin", "NLCL_NO_RUST": "1",
                            "HOME": "/tmp"})
    assert r.returncode == 0
    assert "AgenticOS" in r.stdout


def test_pyproject_console_scripts():
    """`pip install .` installs the AgenticOS program."""
    repo = Path(__file__).resolve().parents[2]
    data = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.scripts]" in data
    assert 'AgenticOS = "nlcl.__main__:main"' in data
    assert 'agenticos = "nlcl.__main__:main"' in data


def test_rust_launcher_crate_exists():
    """The native launcher crate ships with the workspace."""
    repo = Path(__file__).resolve().parents[2]
    assert (repo / "crates" / "agenticos" / "src" / "main.rs").is_file()
    assert (repo / "crates" / "agenticos" / "Cargo.toml").is_file()
    ws = (repo / "Cargo.toml").read_text(encoding="utf-8")
    assert '"crates/agenticos"' in ws
    # the launcher is std-only: no [dependencies] entries
    crate = (repo / "crates" / "agenticos" / "Cargo.toml").read_text()
    dep_line = [l for l in crate.splitlines() if l.startswith("[dependencies]")]
    assert dep_line and dep_line[-1].strip() == "[dependencies]"
    # the windows .bat and unix sh shippers exist
    assert (repo / "AgenticOS.bat").is_file()
    assert (repo / "agenticos").is_file()


def test_kernel_version_and_layer_exports():
    import nlcl
    assert nlcl.__version__ == "3.1.0"
    import nlcl.brain, nlcl.device, nlcl.tensor_mind      # noqa: E401,F401
    import nlcl.simmath, nlcl.will, nlcl.glassbox         # noqa: E401,F401
    import nlcl.v9                                          # noqa: E401,F401
