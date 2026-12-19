"""Cost-benefit analyzer: evolution changes must pay their way."""
from __future__ import annotations


class CostBenefitAnalyzer:
    def __init__(self, cost_per_llm_call: float = 0.002):
        self.cost_per_call = cost_per_llm_call

    def analyze(self, utility_delta: float, llm_calls: int = 0,
               risk: str = "C") -> dict:
        cost = llm_calls * self.cost_per_call
        benefit = utility_delta
        ratio = (benefit / cost) if cost > 0 else float("inf") if benefit > 0 else 0.0
        worth = benefit > 0 and ratio >= 1.0
        return {"benefit": benefit, "cost": cost, "ratio": ratio,
                "worth_it": worth, "risk": risk}

    def utility_delta(self, before: float, after: float) -> float:
        return after - before
