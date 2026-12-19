"""Tier mapping: the hardware profile chooses the runtime tier.

The profile (low/mid/high/max) caps how aggressive the autonomous planes are;
boot uses this so a laptop behaves like a laptop and a workstation like one,
per the v6.0 hardware profile system.  An explicit config tier always wins.
"""
from __future__ import annotations

from .probe import HardwareProfile

# (tier, min cores, min ram_mb) — the highest satisfied threshold wins
_THRESHOLDS = [("low", 1, 0), ("mid", 4, 3900),
               ("high", 8, 7900), ("max", 16, 15900)]


def tier_for(profile: HardwareProfile) -> str:
    """Deterministic tier from real hardware: the highest threshold satisfied."""
    chosen = "low"
    for tier, cores, ram in _THRESHOLDS:
        if profile.cpu_cores >= cores and profile.ram_total_mb >= ram:
            chosen = tier
    return chosen


def summary(profile: HardwareProfile, chosen: str) -> str:
    return (f"hardware tier: {chosen} "
            f"(cores={profile.cpu_cores}, ram={profile.ram_total_mb}MB)")
