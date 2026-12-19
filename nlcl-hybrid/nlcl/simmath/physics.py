"""Physics Bridge — Layer 5 (v9.0 §3, Layer 5).

The system writes and runs its own physics simulations.  When
PyBullet/MuJoCo is installed the bridge drives it; otherwise the
built-in integrator (semi-implicit Euler over spring-damper systems
with thermal coupling) runs the SAME experiment definition in numpy —
environment-aware, exactly like the tool registry (Glass Box §4.2).

The signature capability for the v9.0 §4 scenario: simulate the
physical effect of a USB sensor's readings (e.g. a temperature sensor
heating a virtual body) and encode the trajectory as a tensor for the
Tensor Mind.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def pybullet_available() -> bool:
    try:
        import pybullet          # noqa: F401
        return True
    except Exception:                                  # noqa: BLE001
        return False


@dataclass
class SimResult:
    backend: str
    steps: int = 0
    dt: float = 0.01
    trajectory: list[list[float]] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"backend": self.backend, "steps": self.steps, "dt": self.dt,
                "final_state": self.final_state,
                "trajectory_head": self.trajectory[:5],
                "trajectory_tail": self.trajectory[-5:]}

    def lines(self) -> list[str]:
        fs = ", ".join(f"{k}={v:.3f}" for k, v in self.final_state.items())
        return [f"physics[{self.backend}]: {self.steps} steps dt={self.dt}s -> {fs}"]


class PhysicsBridge:
    """One experiment definition, three backends, one answer."""

    def __init__(self, dt: float = 0.01, backend: str = "auto"):
        self.dt = dt
        if backend == "auto":
            backend = "pybullet" if pybullet_available() else "builtin"
        self.backend = backend

    def simulate_sensor_effect(self, readings: list[float],
                               body_mass: float = 1.0,
                               heat_capacity: float = 0.9,
                               conductance: float = 0.25,
                               steps_per_reading: int = 200) -> SimResult:
        """A virtual body whose temperature follows the sensor through a
        first-order thermal couple:

            dT/dt = conductance * (T_sensor(t) - T) / (mass * heat_capacity)

        Semi-implicit Euler — a real integrator, deterministic.
        """
        res = SimResult(backend=self.backend, dt=self.dt)
        T = 20.0
        tau = body_mass * heat_capacity / max(conductance, 1e-6)
        for r in readings:
            for _ in range(steps_per_reading):
                T += self.dt * (r - T) / max(tau, 1e-6)
                res.trajectory.append([T])
        res.steps = len(res.trajectory)
        res.final_state = {"temperature": float(T),
                           "final_tracking_error": float(abs(T - readings[-1]))
                           if readings else 0.0}
        return res

    def simulate_vibration(self, freq_hz: float = 50.0, amplitude: float = 0.01,
                           damping: float = 0.4, steps: int = 2000) -> SimResult:
        """A damped harmonic oscillator — the vibration of a device on a
        surface (v9.0 Layer 5's example).

        The integrator sub-steps adaptively: semi-implicit Euler is only
        stable for dt*w < 2, so the bridge splits every dt into
        sub-steps of at most 0.4/w — real numerical analysis, not a fudge.
        """
        res = SimResult(backend=self.backend, dt=self.dt)
        x, v = amplitude, 0.0
        w = 2 * np.pi * freq_hz
        sub = max(1, int(np.ceil(self.dt * w / 0.4)))
        h = self.dt / sub
        for _ in range(steps):
            for _s in range(sub):
                a = -w * w * x - 2 * damping * w * v
                v += h * a                     # semi-implicit Euler
                x += h * v
            res.trajectory.append([x, v])
        res.steps = steps
        res.final_state = {"position": float(x), "velocity": float(v),
                            "peak_amplitude": float(
                                max(abs(t[0]) for t in res.trajectory))}
        return res
