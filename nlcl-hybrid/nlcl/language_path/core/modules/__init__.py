"""Domain module registry (auto-discovers nlcl/modules/*.py exposing MODULE)."""
from __future__ import annotations

import importlib
import pkgutil
import sys

from .base import BuildContext, Channel, DomainModule, RunResult

_REGISTRY: dict[str, DomainModule] = {}


def load_modules() -> dict[str, DomainModule]:
    if _REGISTRY:
        return _REGISTRY
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_") or info.name == "base":
            continue
        try:
            mod = importlib.import_module(f"{__name__}.{info.name}")
        except Exception as e:  # a broken plugin must not kill the runtime
            print(f"[nlcl] warning: module {info.name} failed to load: {e}", file=sys.stderr)
            continue
        m = getattr(mod, "MODULE", None)
        if isinstance(m, DomainModule):
            _REGISTRY[m.name] = m
    try:                                    # v5.1: vocabulary refreshed from the web (gated)
        from .. import domains as _domains
        _domains.apply_extra_kinds(_REGISTRY)
    except Exception as _e:
        if __debug__ and __import__('os').environ.get('NLCL_VERBOSE_MODULES'):
            print(f"[nlcl] warning: extra kinds not loaded: {_e}", file=sys.stderr)
    try:                                    # user modules that PASSED their gate (see nlcl/usermod.py)
        from .. import usermod
        usermod.load_enabled()
    except Exception:                      # a broken user module must never break NLCL
        pass
    try:                                    # what the autopilot learned (and switched off) in its last committed cycle
        from .. import autopilot
        autopilot.activate_from_disk()
    except Exception:                      # not vendored in the hybrid language path
        pass
    return _REGISTRY


def get(name: str | None) -> DomainModule | None:
    if not name:
        return None
    reg = load_modules()
    n = name.lower()
    if n in reg:
        return reg[n]
    for m in reg.values():
        if n in m.aliases:
            return m
    return None


__all__ = ["BuildContext", "Channel", "DomainModule", "RunResult", "load_modules", "get"]
