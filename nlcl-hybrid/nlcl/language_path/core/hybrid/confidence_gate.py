"""The Confidence Gate (v5.3): which sentences go to the LLM?

The rule path is always tried first.  It is fast, deterministic and auditable,
so a clean, confident rule parse is NEVER re-asked of an LLM.  A sentence is
routed to the LLM intent translator only on *doubt*:

  * the rule core produced no operations at all;
  * the v5.1 finalize layer refused parts of the reading (errors);
  * the parse flagged unknown words;
  * the calibrated weight of the best interpretation is below the tier
    threshold (low / mid / high / max hardware tiers tolerate different
    amounts of doubt before paying for an LLM round trip).

The gate is conservative: when in doubt, route to the LLM.  It never routes a
sentence the rule engine already parsed cleanly and confidently.

The decision is a pure function of (parse result, weight, tier, mode) — the
same inputs always give the same route, on every node, under every hash seed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# tier -> minimum rule-path confidence; below it the sentence is doubtful
# enough to pay for an LLM round trip (matches the v5.3 architecture table:
# low hardware tolerates less doubt offline, so it asks the LLM *more*).
THRESHOLDS = {"low": 0.90, "mid": 0.85, "high": 0.80, "max": 0.75}
RULE_CONFIDENT = "RULE_CONFIDENT"
LLM_REQUIRED = "LLM_REQUIRED"


def tier() -> str:
    """The active hardware tier (NLCL_PROFILE, default 'mid')."""
    return os.environ.get("NLCL_PROFILE", "mid").lower() or "mid"


@dataclass
class RoutingDecision:
    route: str                      # RULE_CONFIDENT | LLM_REQUIRED
    reason: str = ""
    doubt_signals: list[str] = field(default_factory=list)
    threshold: float = 1.0
    weight: float = 1.0


def doubt_signals(pr) -> list[str]:
    """Every reason the rule core is unsure about this sentence."""
    sig: list[str] = []
    if pr is None:
        return ["no_parse"]
    if not getattr(pr, "ops", None):
        sig.append("no_operations")
    if getattr(pr, "errors", None):
        sig.append("refused_reading")
    if getattr(pr, "unknown", None):
        sig.append("unknown_words")
    if getattr(pr, "confident", True) is False:
        sig.append("not_confident")
    return sig


def decide(pr, weight: float, execute_at: float, hardware_tier: str | None = None,
           mode: str = "hybrid") -> RoutingDecision:
    """Route this sentence.  Pure and deterministic.

    ``mode`` 'rules' pins every sentence to the rule core (the user disabled
    the LLM); 'llm' routes everything (the user wants the LLM to be the front
    end — the gates still apply); 'hybrid' is the confidence gate itself.
    """
    t = (hardware_tier or tier())
    th = THRESHOLDS.get(t, THRESHOLDS["mid"])
    sig = doubt_signals(pr)
    if mode == "rules":
        return RoutingDecision(RULE_CONFIDENT, "llm disabled (:llm off)", sig, th, weight)
    if mode == "llm":
        return RoutingDecision(LLM_REQUIRED, "mode 'llm': every sentence is translated", sig, th, weight)
    if sig:
        return RoutingDecision(LLM_REQUIRED, "rule-core doubt: " + ", ".join(sig), sig, th, weight)
    w = float(weight if weight is not None else 0.0)
    if w < th:
        return RoutingDecision(LLM_REQUIRED, f"rule weight {w:.2f} below the {t}-tier threshold {th:.2f}",
                               sig, th, w)
    return RoutingDecision(RULE_CONFIDENT, f"clean rule parse at weight {w:.2f} (>= {th:.2f})", sig, th, w)
