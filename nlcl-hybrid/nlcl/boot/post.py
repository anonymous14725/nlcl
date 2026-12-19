"""The boot-time POST: power-on self-test that reads the real hardware.

Printed BIOS-style at every ``nlcl boot``: the node shows the machine it
understands (CPU, RAM, disks, NICs, OS, toolchains), picks the hardware tier
from it, and hands the environment to the tool registry so only runnable
tools register.  Fail-soft by design: a missing probe never blocks boot.
"""
from __future__ import annotations

from ..hardware import HardwareProfile, probe_hardware, tier_for


def run_post(profile: HardwareProfile | None = None, *, verbose: bool = True):
    """Returns (profile, chosen_tier, lines)."""
    p = profile or probe_hardware()
    tier = tier_for(p)
    lines = ["POST — power-on self-test:"]
    lines += [f"  {ln}" for ln in p.post_lines()]
    lines.append(f"  decision    : tier '{tier}' selected from real hardware")
    if verbose:
        for ln in lines:
            print(ln)
    return p, tier, lines
