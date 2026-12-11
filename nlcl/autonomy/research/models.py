"""Data structures of the Autonomous Research Loop (ARL, v3.1).

Plain dataclasses, no third-party validation dependency: the loop must run
inside `python -m nlcl` with the core stack only (numpy/scipy).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ------------------------------------------------------------------ grades
# E1 direct:     explicit definition from an authoritative L1 lexicon
# E2 strong:     corroborated by two independent L2 sources
# E3 weak:       single-source L3/L4 evidence
# E4 unresolved: conflicting sources or no usable evidence
E1, E2, E3, E4 = "E1", "E2", "E3", "E4"

# reflexive actions (Ring 4)
RETRY = "RETRY"            # new hypothesis, same word, next attempt
DOWNGRADE = "DOWNGRADE"    # parse-level growth only (models untouched)
ABORT = "ABORT"            # stop; negative-log the word


# ----------------------------------------------------------------- ring 1
@dataclass
class Hypothesis:
    """Ring 1 output: one autonomous guess about what the word is."""
    pos: str                        # noun | verb | adjective
    score: float = 1.0              # morphology + context + memory prior
    reason: str = ""                # human-readable provenance of the score
    queries: list[str] = field(default_factory=list)    # expanded web queries
    source_order: list[str] = field(default_factory=list)  # metacog routing
    budget: int = 5                 # max API calls this hypothesis may spend

    def __post_init__(self):
        if not self.queries:
            self.queries = [self.pos]

    @property
    def key(self) -> str:
        return f"{self.pos}_hypothesis"


# ----------------------------------------------------------------- ring 2
@dataclass
class Evidence:
    """One source answer, deep-fetched where the tier demands it."""
    source: str                     # dictionaryapi | wiktionary | wikipedia | ...
    tier: str                       # L1 | L2 | L3 | L4 | cache | offline
    word: str
    url: str = ""                   # deep-fetch provenance ('' = API answer)
    meanings: list[dict] = field(default_factory=list)   # {pos, defs, syns}
    deep_fetched: bool = False      # True: full page fetched, not a snippet
    failed: bool = False            # asked, timeout/garbage (for reliability)

    @property
    def answered(self) -> bool:
        return bool(self.meanings) and not self.failed

    def urls(self) -> list[str]:
        return [self.url] if self.url else []


# ----------------------------------------------------- rings 3-4 results
@dataclass
class Outcome:
    """What rings 1-3 concluded for one word on one attempt."""
    word: str
    hypothesis: Hypothesis | None = None
    evidence: list[Evidence] = field(default_factory=list)
    grade: str = E4                  # E1..E4
    confidence: float = 0.0         # 0..1, derived from grade + corroboration
    gloss: str = ""                  # the distilled definition actually used
    sources: list[str] = field(default_factory=list)   # answering source names
    source_urls: list[str] = field(default_factory=list)
    prop = None                     # the resulting GrowthProposal (or None)
    why_not: str = ""               # reason no proposal could be built


@dataclass
class GateReport:
    """The verdict of the shadow-stack gate test (G1-G4) for one batch."""
    success: bool = False
    g1_anchor_replay: bool | None = None
    g2_model_integrity: bool | None = None
    g3_locked_rules: bool = True
    g4_utility: bool | None = None
    failed_gate: str = ""           # "G1" | "G2" | "G3" | "G4" | ""
    note: str = ""
    d_cos: float | None = None
    anchor_ok: bool | None = None
    sandbox_blocked: bool = False   # gates passed but commit was blocked
    refit_committed: bool = False   # models were rebuilt (vs parse-level)
    rewritten: str | None = None

    @property
    def gates(self) -> dict:
        return {"G1_anchor_replay": self.g1_anchor_replay,
                "G2_model_integrity": self.g2_model_integrity,
                "G3_locked_rules": self.g3_locked_rules,
                "G4_utility": self.g4_utility}


@dataclass
class Diagnosis:
    """Ring 4 output: what to do about a gate failure."""
    action: str                     # RETRY | DOWNGRADE | ABORT
    reason: str                     # human-readable diagnosis
    failed_gate: str = ""
    retry_words: list[str] = field(default_factory=list)
    demote_pos: str = ""             # hypothesis to demote before the retry
