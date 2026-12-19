"""Config manager: layered configuration with change tracking."""
from __future__ import annotations

import copy
from pathlib import Path


class ConfigManager:
    def __init__(self, base: dict | None = None):
        self.base = copy.deepcopy(base or {})
        self.overrides: dict = {}
        self.changes: list[tuple[str, object, object]] = []

    def get(self, dotted: str, default=None):
        node: object = self._merged()
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def set(self, dotted: str, value) -> None:
        old = self.get(dotted)
        node = self.overrides
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
        self.changes.append((dotted, old, value))

    def _merged(self) -> dict:
        out = copy.deepcopy(self.base)
        _deep_merge(out, self.overrides)
        return out

    def reload(self, path: Path) -> None:
        import tomllib
        self.base = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        self.overrides = {}
        self.changes.clear()


def _deep_merge(base: dict, over: dict) -> None:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
