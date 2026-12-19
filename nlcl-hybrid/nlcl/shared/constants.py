"""Shared constants of the hybrid AgentOS."""
from __future__ import annotations

VERSION = "1.0.0"
ARCHITECTURE = "NLCL v6.0 + UDA (hybrid Python + Rust)"

LAYERS = ("kernel", "language", "evolution", "governance")

# gate names as recorded in audit leaves
GATES = ("G1", "G2", "G3", "G4", "LG1", "LG2", "LG3", "LG4")

RISK_CLASSES = ("A", "B", "C")

# five-seed determinism pinning (PYTHONHASHSEED 0..4)
DETERMINISM_SEEDS = (0, 1, 2, 3, 4)

PROFILES = ("low", "mid", "high", "max")
