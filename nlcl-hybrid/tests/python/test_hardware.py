"""test_hardware — the node reads its real machine (POST basis)."""
from __future__ import annotations

from nlcl.hardware import HardwareProfile, probe_hardware, tier_for


def test_probe_reads_real_machine():
    hw = probe_hardware()
    assert isinstance(hw, HardwareProfile)
    assert hw.cpu_cores >= 1
    assert hw.python_version
    assert hw.os_name
    assert hw.ram_total_mb >= 0
    assert isinstance(hw.disks, list) and hw.disks
    assert isinstance(hw.toolchains, dict)
    assert hw.toolchains["python"] is True      # we are running on it


def test_post_lines_render():
    hw = probe_hardware()
    lines = hw.post_lines()
    assert any("cpu" in ln for ln in lines)
    assert any("memory" in ln for ln in lines)
    assert any("os" in ln for ln in lines)


def test_tier_mapping_is_threshold_based():
    hw = probe_hardware()
    tier = tier_for(hw)
    assert tier in ("low", "mid", "high", "max")
    small = HardwareProfile(cpu_cores=1, ram_total_mb=512)
    strong = HardwareProfile(cpu_cores=16, ram_total_mb=65536)
    assert tier_for(small) == "low"
    assert tier_for(strong) == "max"
    mid = HardwareProfile(cpu_cores=4, ram_total_mb=8192)
    assert tier_for(mid) == "mid"
    edge = HardwareProfile(cpu_cores=4, ram_total_mb=4000)
    assert tier_for(edge) == "mid"
    high = HardwareProfile(cpu_cores=8, ram_total_mb=8000)
    assert tier_for(high) == "high"
