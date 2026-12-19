"""Layer 6 — The Autonomous Will (v9.0 §3, Layer 6; Appendix A.5).

Self-management and evolution: the system resolves and installs its own
dependencies (sandboxed, memory-augmented), and it corrects its own
mistakes through the Automated Oversight loop before a human ever
looks.

  PipManager      — MEMRES-style resolver: resolve -> plan -> sandbox
                    install -> verify -> admit/rollback; never touches
                    the live environment directly
  OversightLoop   — Countermeasure 4: signed success criteria,
                    trajectory recording, multi-provider ground truth,
                    a teacher, and a bounded rectifier that ends in
                    quarantine rather than an infinite loop
"""
from __future__ import annotations

from .pip_manager import PipManager, PipPlan, PipReport
from .oversight import (OversightLoop, SuccessCriteriaRegistry,
                        TrajectoryRecorder, GroundTruthProvider, Teacher,
                        Rectifier, OversightReport, Step,
                        MAX_RECTIFY_ITERATIONS)

__all__ = [
    "PipManager", "PipPlan", "PipReport",
    "OversightLoop", "SuccessCriteriaRegistry", "TrajectoryRecorder",
    "GroundTruthProvider", "Teacher", "Rectifier", "OversightReport",
    "Step", "MAX_RECTIFY_ITERATIONS",
]
