"""Layer 4 — The Tensor Mind (v9.0 §3, Layer 4; Appendix A.4).

Planning and multi-agent coordination in tensor space:
  FourTensorPlanner    — 4-tensor attention over the plan window
  TensorCoord          — CP-decomposed joint plans, conflict-free
                         refinement, bounded strategic waiting
  CoordinationPlanner  — Countermeasure 3: complexity-aware hierarchical
                         decomposition (measure -> decide -> decompose ->
                         refine -> merge)
  AgentFactory         — task-specific swarm with shared tensor state
"""
from __future__ import annotations

from .four_tensor import FourTensorPlanner, Plan
from .tensor_coord import (TensorCoord, CoordReport, cp_als,
                           count_conflicts)
from .hierarchical import (CoordinationPlanner, HierarchicalReport,
                           estimate_complexity, randomized_rank,
                           cluster_agents, THRESHOLD_LOW, THRESHOLD_HIGH)
from .agent_factory import AgentFactory, Agent, FactoryReport

__all__ = [
    "FourTensorPlanner", "Plan",
    "TensorCoord", "CoordReport", "cp_als", "count_conflicts",
    "CoordinationPlanner", "HierarchicalReport", "estimate_complexity",
    "randomized_rank", "cluster_agents",
    "THRESHOLD_LOW", "THRESHOLD_HIGH",
    "AgentFactory", "Agent", "FactoryReport",
]
