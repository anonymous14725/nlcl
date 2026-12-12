"""Data structures of the Parallel Tensor-Buffer Architecture (v4.0).

Plain dataclasses like the rest of the autonomy layer: the module must boot
inside `python -m nlcl` with the core stack only (numpy/scipy).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------- TBSM (2.1)
@dataclass
class Buffer:
    """One overlapping token window encoded as a rank-3 tensor.

    B in R^{D_s x D_m x E}:
        axis 0 (D_s)  syntactic channel — NLCL ATOMIC grammar token one-hots
        axis 1 (D_m)  semantic channel — content-word / OOV one-hots
        axis 2 (E)    entity channel — slots for the entities the window
                      touches (filled by the caller when known)
    """
    index: int                       # position in the trajectory
    tokens: list[str]                # the raw window (len <= window size)
    tensor: np.ndarray | None = None  # (D_s, D_m, E)
    anomalous: bool = False          # this window carries an off-pattern token
    oov: list[str] = field(default_factory=list)   # unknown words inside
    energy: float = 0.0              # Frobenius norm after the transition


@dataclass
class BufferTrajectory:
    """The full buffer-to-buffer trajectory of one sentence (the TBSM run)."""
    sentence: str
    buffers: list[Buffer] = field(default_factory=list)
    transition_energy: list[float] = field(default_factory=list)  # ||B_t - B_{t-1}||_F
    residual: float = float("nan")   # Frobenius norm outside invariant subspace S
    anomaly_buffers: list[int] = field(default_factory=list)  # indexes of off-pattern buffers
    oov_words: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.buffers)


# ------------------------------------------------------------- PRO (2.2/5.1)
@dataclass
class BranchTrace:
    """One parallel thinking branch (one POS hypothesis trajectory)."""
    hypothesis: str                 # noun | verb | adjective
    queries: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    grade: str = ""                 # E1..E4 of the branch's evidence
    confidence: float = 0.0
    gloss: str = ""
    proposal = None                 # GrowthProposal of this branch (or None)
    selected: bool = False           # survived pruning and won
    pruned_because: str = ""
    seconds: float = 0.0            # branch wall time


@dataclass
class ThinkingReport:
    """What the PRO concluded for one word on one thinking pass."""
    word: str
    sentence: str = ""
    branches: list[BranchTrace] = field(default_factory=list)
    selected: str = ""              # winning hypothesis
    parallel_speedup: float = 0.0    # sequential time / parallel wall time
    committed: bool = False
    lines: list[str] = field(default_factory=list)   # printable narrative
    grew: bool = False
    words: list[str] = field(default_factory=list)
    rewritten: str | None = None     # sentence with grown verb words replaced


# ------------------------------------------------------------- DSE (3.4)
@dataclass
class DomainBlueprint:
    """The synthesized skeleton of a brand-new domain module."""
    name: str                                    # e.g. "robotics"
    title: str = ""
    source_urls: list[str] = field(default_factory=list)
    kinds: dict[str, dict] = field(default_factory=dict)      # kind -> default props
    props: list[str] = field(default_factory=list)            # observed property names
    verbs: list[str] = field(default_factory=list)            # method-ish words -> CREATE/SET/MOVE
    keywords: list[str] = field(default_factory=list)
    ast_stats: dict = field(default_factory=dict)             # classes/methods parsed
    status: str = "pending_shadow_test"                       # pending | registered | refused


@dataclass
class SynthResult:
    """Outcome of one domain synthesis run (Ring 4 of v4.0)."""
    blueprint: DomainBlueprint | None = None
    registered: bool = False
    gate_note: str = ""
    lines: list[str] = field(default_factory=list)


# --------------------------------------------------- v4.1 data pipeline (R-D)
@dataclass
class SyntheticPair:
    """One quality-screened synthetic training pair.

    The SENTENCE is composed by a transform of a train-split sentence; the
    TARGET is never invented — it is measured by dry-running the sentence
    through the interpreter on the origin context state, exactly the way the
    locked corpus's own pairs are measured.
    """
    sentence: str
    y: np.ndarray                     # the measured target profile
    transform: str                    # rename | value | paraphrase | prop | graft
    origin: str                        # the train sentence it derives from
    case: str                         # the context case it was measured on


@dataclass
class PipelineReport:
    """Outcome of one DataPipeline run (the v4.1 data pipeline)."""
    candidates: int = 0               # transform products attempted
    kept: int = 0                     # pairs that passed every quality gate
    dropped_invalid: int = 0          # did not parse to state-changing ops
    dropped_empty: int = 0            # parsed, but produced a zero target
    dropped_duplicate: int = 0        # token signature already in train/synth
    dropped_cap: int = 0              # over the per-template diversity cap
    transforms: dict = field(default_factory=dict)   # transform -> kept count
    pairs: list[SyntheticPair] = field(default_factory=list)
    recipe: str = ""                    # the val-selected composition recipe
    recipe_table: list = field(default_factory=list)  # (recipe, n, val cosine)
    baseline: dict = field(default_factory=dict)      # control: no synth, same protocol
    augmented: dict = field(default_factory=dict)    # train-fit + synthetic
    boot: dict = field(default_factory=dict)          # the live boot model (info)
    lines: list[str] = field(default_factory=list)   # printable narrative

    @property
    def delta_cosine(self) -> float:
        b, a = self.baseline.get("test_cosine"), self.augmented.get("test_cosine")
        return round(float(a) - float(b), 4) if b is not None and a is not None \
            else float("nan")

    @property
    def delta_mse(self) -> float:
        b, a = self.baseline.get("test_mse"), self.augmented.get("test_mse")
        return round(float(a) - float(b), 6) if b is not None and a is not None \
            else float("nan")
