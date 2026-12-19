"""Evolution debug plane: module / rule / integration debuggers (specialised)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvolutionDiagnosis:
    component: str
    root_cause: str
    repair_goal: str


class ModuleDebugger:
    layers = ["evolution"]
    components = ["generator_brain", "prompt_registry", "skill_bank"]

    def diagnose(self, event: dict) -> dict:
        return {"component": "module", "finding":
                f"{event.get('component', 'evolution')} failed: check backend chain and prompt registry"}


class RuleDebugger:
    layers = ["language"]
    components = ["rule_engine", "semantic_gate"]

    def diagnose(self, event: dict) -> dict:
        return {"component": "rule", "finding":
                "a rule produced a silent error; replay the failure ledger as guards"}


class IntegrationDebugger:
    layers = ["kernel", "governance"]
    components = ["lifecycle_manager", "gate_service"]

    def diagnose(self, event: dict) -> dict:
        return {"component": "integration", "finding":
                f"cross-plane call failed in {event.get('layer', '?')} layer; check signed boundaries"}
