"""Task-Specific Agent Factory — Layer 4 (v9.0 §3, Layer 4).

Spawns agents per task domain: a USB capture agent, a driver-synthesis
agent, a verification agent — or a power-analysis swarm — each with its
own 4-tensor planner, sharing the global tensor state.  The factory
builds the interaction graph from shared resources and hands the joint
plan to the CoordinationPlanner (hierarchical when complexity is high).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

from .four_tensor import FourTensorPlanner, Plan
from .hierarchical import CoordinationPlanner, HierarchicalReport


@dataclass
class Agent:
    agent_id: str
    name: str
    capabilities: list[str]
    resources: list[str]                 # resources it may touch
    plan: Plan | None = None
    soft_plan: np.ndarray | None = None  # (S, K) slice of the joint tensor

    def to_dict(self) -> dict:
        return {"agent_id": self.agent_id, "name": self.name,
                "capabilities": self.capabilities,
                "resources": self.resources,
                "plan": self.plan.to_dict() if self.plan else None}


@dataclass
class FactoryReport:
    task: str
    agents: list[dict] = field(default_factory=list)
    coordination: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"agent factory: task '{self.task}'"]
        for a in self.agents:
            out.append(f"  {a['name']:<18} caps={','.join(a['capabilities'])} "
                       f"resources={','.join(a['resources'])}")
        c = self.coordination
        out.append(f"  strategy={c.get('strategy')} CC={c.get('coordination_complexity')} "
                   f"final_conflicts={c.get('final_conflicts')}")
        out.append("  joint steps: " + " -> ".join(self.steps))
        return out


# task domain recipes: (name, capabilities, resources) per template agent
_RECIPES = {
    "usb": [
        ("USB Capture Agent", ["capture", "diff", "infer"], ["usb-bus", "trace-file"]),
        ("Driver Synthesis Agent", ["scaffold", "codegen"], ["protocol-report", "drivers-dir"]),
        ("Verification Agent", ["hil", "replay"], ["usb-bus", "hil-harness"]),
        ("Pip Manager Agent", ["resolve", "install"], ["pip-sandbox", "site-dir"]),
        ("Simulation Agent", ["physics"], ["sim-env"]),
    ],
    "power": [
        ("Power Profiling Agent", ["measure"], ["usb-bus", "power-meter"]),
        ("Schedule Agent", ["schedule"], ["sim-env"]),
        ("Report Agent", ["report"], ["trace-file"]),
    ],
    "math": [
        ("Symbolic Agent", ["sympy"], ["symbol-store"]),
        ("Numeric Agent", ["numeric"], ["float-store", "symbol-store"]),
        ("LaTeX Agent", ["render"], ["latex-store"]),
    ],
}


class AgentFactory:
    """Dynamically creates the agent swarm a task needs."""

    def __init__(self, seed: int = 5):
        self.planner = FourTensorPlanner(seed=seed)
        self.coord = CoordinationPlanner()

    def spawn(self, task: str, domain: str = "usb",
              steps: list[str] | None = None) -> FactoryReport:
        domain = domain if domain in _RECIPES else "usb"
        steps = steps or [
            "capture traffic from the device",
            "diff the marked actions",
            "infer the message templates",
            "scaffold the driver",
            "install dependencies",
            "replay and validate",
            "simulate the physical effect",
        ]
        recipes = _RECIPES[domain]
        agents = [Agent(agent_id=uuid.uuid4().hex[:8], name=n,
                        capabilities=caps, resources=res)
                  for n, caps, res in recipes]
        # every agent plans the shared step window with 4-tensor attention
        for a in agents:
            a.plan = self.planner.plan(task, steps, agents=[x.name for x in agents])
        # joint plan tensor: agents x steps x resources (soft claims)
        resource_index = sorted({r for a in agents for r in a.resources})
        K = max(len(resource_index), 2)
        joint = np.zeros((len(agents), len(steps), K))
        for i, a in enumerate(agents):
            for s in range(len(steps)):
                claim = np.zeros(K)
                for r in a.resources:
                    claim[resource_index.index(r)] = 1.0
                # slight per-step variation keeps the tensor informative
                claim *= 0.6 + 0.4 * np.cos(s + i)
                claim += 0.05 * np.sin(i + s) ** 2
                joint[i, s] = np.clip(claim, 0.01, None)
                joint[i, s] /= joint[i, s].sum()
        # interaction graph: shared resources create edges
        inter = np.zeros((len(agents), len(agents)))
        for i, ai in enumerate(agents):
            for j, aj in enumerate(agents):
                if i != j and set(ai.resources) & set(aj.resources):
                    inter[i, j] = 1.0
        soft, hrep = self.coord.plan(joint, inter,
                                     resource_index + [f"step-{k}" for k in range(K - len(resource_index))])
        for i, a in enumerate(agents):
            a.soft_plan = soft[i]
        return FactoryReport(
            task=task,
            agents=[a.to_dict() for a in agents],
            coordination=hrep.to_dict(),
            steps=steps,
        )
