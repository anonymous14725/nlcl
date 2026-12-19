"""Risk classifier (policy): A/B/C risk classes decide the admission path.

  A — destructive/irreversible or locked-rule-touching candidates
      (quorum + human approval required)
  B — vocabulary/behavior changes with replayable evidence (quorum + gates)
  C — additive, reversible, read-verified changes (gates only)
"""
from __future__ import annotations

DESTRUCTIVE_TOKENS = {"delete", "unset", "shell", "rm"}
LOCKED_FAMILIES = {"_parse_core", "g1", "lg3"}


class RiskClassifier:
    def classify(self, candidate: dict) -> str:
        payload = (candidate or {}).get("payload", {}) or {}
        kind = str((candidate or {}).get("kind", ""))
        to = payload.get("to") if isinstance(payload, dict) else None
        if isinstance(to, list) and any(str(t).lower() in DESTRUCTIVE_TOKENS for t in to):
            return "A"
        if any(str(k).lower() in LOCKED_FAMILIES for k in payload.keys()) if isinstance(payload, dict) else False:
            return "A"
        if kind in ("lexicon_rule", "domain_word", "distillation"):
            return "C"
        if kind in ("silent_error", "gate_tuning"):
            return "B"
        return "B"

    def path_for(self, risk: str) -> str:
        return {
            "A": "quorum + human approval",
            "B": "quorum + G1–G4/LG1–LG4 gates",
            "C": "G1–G4/LG1–LG4 gates",
        }[risk]
