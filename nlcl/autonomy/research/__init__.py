"""nlcl.autonomy.research — the Fully Autonomous Research Loop (ARL, v3.1).

A 4-ring nested loop that sits between the Token Tensor Model and the Level-1
gate, and turns every unknown word into a governed learning event:

    Ring 1  planner      autonomous planning & metacognition: hypotheses,
                         source routing from meta_memory, query expansion
    Ring 2  retriever    adaptive multi-source retrieval: an L1-L4 tier
                         matrix with autonomous failover and DEEP FETCH
    Ring 3  distiller    evidence distillation: E1-E4 grading and
                         vector-based conflict resolution against the
                         domain centroids of the live module registry
    Ring 4  reflexive    the reflexive feedback loop: diagnoses gate
                         failures, self-heals (new hypothesis / parse-level
                         downgrade) and retries, or aborts and negative-logs

Everything the rings bring home is committed ONLY through the NLCL
invariance gates (G1 anchor replay, G2 model integrity, G3 locked rules,
G4 utility) tested on a SHADOW STACK — a snapshot of the live rule state
that is merged into the live session atomically on success and restored
on any failure.  `python -m nlcl` boots this loop with the three-level
gate; there is no separate plugin to install or enable.
"""
from .metacognition import MetacognitiveMemory
from .models import (E1, E2, E3, E4, Diagnosis, Evidence, GateReport,
                     Hypothesis, Outcome, RETRY, DOWNGRADE, ABORT)
from .orchestrator import AutonomousResearchLoop, ResearchLog, ShadowStack
from .planner import Planner, infer_bucket
from .reflexive_loop import diagnose_failure
from .retriever import AdaptiveRetriever, SOURCE_TIERS
from .distiller import Distiller

__version__ = "3.1"

__all__ = [
    "MetacognitiveMemory", "Planner", "AdaptiveRetriever", "Distiller",
    "AutonomousResearchLoop", "ResearchLog", "ShadowStack",
    "diagnose_failure", "infer_bucket",
    "Hypothesis", "Evidence", "GateReport", "Diagnosis", "Outcome",
    "E1", "E2", "E3", "E4", "RETRY", "DOWNGRADE", "ABORT",
    "SOURCE_TIERS", "__version__",
]
