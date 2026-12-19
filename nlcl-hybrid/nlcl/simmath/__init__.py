"""Layer 5 — The Simulation & Math Engine (v9.0 §3, Layer 5).

Physical and symbolic understanding, written and executed by the system
itself:
  PhysicsBridge   — PyBullet/MuJoCo when installed, otherwise the real
                    built-in integrator (thermal couple, damped oscillator)
  SymbolicEngine  — SymPy when installed, otherwise a real shunting-yard
                    parser + polynomial expander
  encode_trajectory / encode_expression — results become tensors for the
                    Tensor Mind (Layer 4)
"""
from __future__ import annotations

from .physics import PhysicsBridge, SimResult, pybullet_available
from .symbolic import SymbolicEngine, SymbolicResult, sympy_available
from .tensor_encode import encode_trajectory, encode_expression

__all__ = [
    "PhysicsBridge", "SimResult", "pybullet_available",
    "SymbolicEngine", "SymbolicResult", "sympy_available",
    "encode_trajectory", "encode_expression",
]
