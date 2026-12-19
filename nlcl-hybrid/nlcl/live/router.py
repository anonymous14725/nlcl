"""The Canary Router (LSME §8): deterministic traffic split between versions."""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class RouteConfig:
    versions: dict[int, float] = field(default_factory=dict)
    primary_version: int = 1

    def sanity(self) -> None:
        total = sum(self.versions.values()) or 1.0
        self.versions = {v: w / total for v, w in self.versions.items()}


class CanaryRouter:
    def __init__(self, seed: int | None = None):
        self.routes: dict[str, RouteConfig] = {}
        self._rng = random.Random(seed)

    def register(self, agent_name: str, version: int, weight: float = 1.0):
        self.routes[agent_name] = RouteConfig({version: weight}, version)

    def set_canary(self, agent_name: str, from_version: int, to_version: int,
                   canary_weight: float = 0.05):
        cfg = self.routes.setdefault(agent_name, RouteConfig())
        cfg.versions = {from_version: 1.0 - canary_weight,
                        to_version: canary_weight}
        cfg.primary_version = from_version
        cfg.sanity()

    def promote(self, agent_name: str, version: int):
        cfg = self.routes.setdefault(agent_name, RouteConfig())
        cfg.versions = {version: 1.0}
        cfg.primary_version = version

    def rollback(self, agent_name: str, to_version: int):
        self.promote(agent_name, to_version)

    def route(self, agent_name: str) -> int:
        """Choose a version by weight; never returns a version with no weight."""
        cfg = self.routes.get(agent_name)
        if not cfg or not cfg.versions:
            return 1
        r = self._rng.random()
        cum = 0.0
        for version, weight in sorted(cfg.versions.items()):
            cum += weight
            if r <= cum:
                return version
        return cfg.primary_version

    def snapshot(self) -> dict:
        return {name: {"versions": dict(c.versions),
                       "primary": c.primary_version}
                for name, c in self.routes.items()}
