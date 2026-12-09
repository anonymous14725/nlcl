"""Section 6 — the invariance benchmark suite.

  invariance.py   InvRes (baseline vs gated) + gate failure rate + gate
                  precision/recall against dry-run ground truth  (6.1)
  discovery.py    coverage, compactness, robustness; WL + SCC baselines (6.2)
  task.py         TaskAcc of operator prediction; Level-3 drift experiment (6.3)
  composite.py    composite score + epsilon sweep  (6.4)
"""
from .corpus_adapter import build_context_cases, fit_models, probes_from_cases
from .invariance import invariance_benchmark
from .discovery import discovery_benchmark
from .task import task_benchmark
from .composite import composite_score, epsilon_sweep

__all__ = ["build_context_cases", "fit_models", "probes_from_cases",
           "invariance_benchmark", "discovery_benchmark", "task_benchmark",
           "composite_score", "epsilon_sweep"]
