"""The hardware profiler & adaptive self-tuning (v4.0) — `hardware.py`.

The user's requirement: the system must detect WHICH machine it is running
on (below / on / above the recommended spec) and re-tune itself, so the same
autonomous stack runs well on a weak laptop AND on a GPU workstation —
no config files, no user decisions.

    detect_hardware()      reads the machine: CPU cores (os.cpu_count +
                           /proc/cpuinfo when present), RAM (/proc/meminfo
                           or sysconf or psutil when present), GPU
                           (torch.cuda / nvidia-smi / rocm-smi when present),
                           all read-only and safe — every probe optional and
                           every failure just means "unknown"
    HardwareProfile       the detected device + the computed capability tier
                           (low | mid | high | max) + the derived TUNING
    profile_tuning()      the derived numbers: parallel research workers,
                           deep-fetch pages, token-tensor rank, refit epochs,
                           buffer window size, TBSM entity slots, network
                           wall budget — everything the v4.0 engine scales
                           with the machine's capability

Overrides (deterministic, testable):
    NLCL_PROFILE=low|mid|high|max       force a tier, skip detection
    NLCL_WORKERS=<n>                    force the research worker count

The tuning is APPLIED at boot (AutonomyGate.attach) to the live ARL:
retriever worker pool, wall budget, deep-fetch pages, planner budget and the
token-tensor refit epochs/rank — and to the v4.0 TBSM/PRO knobs.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field

TIERS = ("low", "mid", "high", "max")

# capability thresholds (the v4.0 blueprint's hardware table, condensed):
#   low  : <= 4 cores  or <= 8 GB RAM          (minimum spec)
#   mid  : <= 8 cores  and <= 16 GB            (between min and recommended)
#   high : 8+ cores and 16+ GB                 (recommended)
#   max  : that AND a usable GPU               (recommended+)
_CORES_LOW, _CORES_HIGH = 4, 8
_RAM_LOW, _RAM_HIGH = 8.0, 16.0


# ---------------------------------------------------------------- probes
def _cpu_cores() -> int:
    n = os.cpu_count() or 1
    try:
        text = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
        n = max(n, len(re.findall(r"^processor", text, re.M)))
    except Exception:
        pass
    return max(1, n)


def _ram_gb() -> float:
    try:
        for ln in open("/proc/meminfo", encoding="utf-8", errors="replace"):
            if ln.startswith("MemTotal"):
                return round(int(ln.split()[1]) / (1024 * 1024), 1)   # kB -> GB
    except Exception:
        pass
    try:
        import resource                                        # BSD/macOS fallback
        lim = resource.getrlimit(resource.RLIMIT_AS)[0]
        if 0 < lim < resource.RLIM_INFINITY:
            return round(lim / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        import psutil                                           # optional
        return round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def _gpu_info() -> tuple[str | None, int]:
    """(gpu name, VRAM GB) when a usable GPU is present, else (None, 0)."""
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            name = torch.cuda.get_device_name(0) if n else None
            vram = 0
            if n:
                free, total = torch.cuda.mem_get_info()
                vram = round(total / (1024 ** 3), 1)
            return (name, vram) if name else (None, 0)
    except Exception:
        pass
    try:                                                        # nvidia-smi probe
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=4)
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().split(",")]
            name = parts[0] if parts else None
            vram = 0.0
            if len(parts) > 1:
                m = re.search(r"([\d.]+)\s*(MiB|GiB|MB|GB)", parts[1])
                if m:
                    vram = float(m.group(1)) / (1024.0 if "MiB" in m.group(2) or "MB" in m.group(2) else 1.0)
            return (name, round(vram, 1)) if name else (None, 0.0)
    except Exception:
        pass
    try:                                                        # AMD ROCm probe
        p = subprocess.run(["rocm-smi", "--showproductname", "--csv"],
                           capture_output=True, text=True, timeout=4)
        if p.returncode == 0 and "AMD" in p.stdout:
            return ("AMD GPU (ROCm)", 0.0)
    except Exception:
        pass
    return None, 0.0


# ---------------------------------------------------------------- profile
@dataclass
class HardwareProfile:
    """The detected machine and the tuning derived from its capability."""
    tier: str = "mid"                     # low | mid | high | max
    forced: bool = False                   # NLCL_PROFILE pinned
    cpu_cores: int = 1
    ram_gb: float = 0.0
    gpu_name: str | None = None
    gpu_vram_gb: float = 0.0
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ tuning
    @property
    def tuning(self) -> dict:
        """Every knob v4.0 scales with the machine (see profile_tuning)."""
        return profile_tuning(self.tier, cpu_cores=self.cpu_cores,
                              gpu_vram=self.gpu_vram_gb)

    # ------------------------------------------------------------ report
    def status_lines(self) -> list[str]:
        rel = {"low": "below the minimum spec — the stack throttles itself",
               "mid": "between minimum and recommended",
               "high": "at/above the recommended spec",
               "max": "recommended spec + a usable GPU"}.get(self.tier, "")
        out = [f"   device: {self.cpu_cores} CPU core(s), "
               f"{self.ram_gb or '?'} GB RAM"
               + (f", GPU {self.gpu_name}"
                  + (f" ({self.gpu_vram_gb} GB VRAM)" if self.gpu_vram_gb else "")
                  if self.gpu_name else ", no GPU")]
        out.append(f"   capability: {self.tier.upper()} — {rel}")
        t = self.tuning
        out.append(f"   self-tuning: research workers={t['max_workers']}, "
                    f"deep-fetch pages={t['deep_fetch_pages']}, "
                    f"token rank={t['token_rank']}, refit epochs={t['refit_epochs']}, "
                    f"buffer window={t['buffer_window']}, "
                    f"data-pipe candidates={t['datapipe_candidates']}")
        out.append(f"   budget: {t['wall_budget']:.0f}s research wall, "
                    f"max hypotheses/word={t['max_hypotheses']}, "
                    f"refit {'ON' if t['refit'] else 'parse-level only'}")
        for n in self.notes:
            out.append(f"   note: {n}")
        return out


def tier_for(cpu_cores: int, ram_gb: float, gpu_name: str | None,
             gpu_vram: float) -> str:
    """The capability tier of a machine (the blueprint's table, condensed)."""
    if cpu_cores > _CORES_HIGH and ram_gb >= _RAM_HIGH and gpu_name:
        return "max"
    if cpu_cores >= _CORES_HIGH and ram_gb >= _RAM_HIGH:
        return "high"
    if cpu_cores >= _CORES_LOW and ram_gb >= _RAM_LOW:
        return "mid"
    return "low"


def profile_tuning(tier: str, cpu_cores: int = 0,
                   gpu_vram: float = 0.0) -> dict:
    """The derived knobs for a tier (deterministic; used by tests)."""
    tiers = {
        "low": dict(max_workers=2, deep_fetch_pages=1, token_rank=4,
                    refit_epochs=25, buffer_window=3, entity_slots=2,
                    wall_budget=6.0, max_hypotheses=2, refit=False,
                    parallel_branches=False,
                    datapipe_candidates=60, cv_folds=3, cv_seeds=2),
        "mid": dict(max_workers=4, deep_fetch_pages=2, token_rank=8,
                    refit_epochs=60, buffer_window=4, entity_slots=4,
                    wall_budget=12.0, max_hypotheses=3, refit=True,
                    parallel_branches=True,
                    datapipe_candidates=160, cv_folds=5, cv_seeds=3),
        "high": dict(max_workers=8, deep_fetch_pages=3, token_rank=12,
                     refit_epochs=80, buffer_window=4, entity_slots=4,
                     wall_budget=20.0, max_hypotheses=3, refit=True,
                     parallel_branches=True,
                     datapipe_candidates=320, cv_folds=5, cv_seeds=3),
        "max": dict(max_workers=12, deep_fetch_pages=4, token_rank=16,
                    refit_epochs=100, buffer_window=5, entity_slots=6,
                    wall_budget=30.0, max_hypotheses=3, refit=True,
                    parallel_branches=True,
                    datapipe_candidates=480, cv_folds=5, cv_seeds=3),
    }
    out = dict(tiers[tier if tier in tiers else "mid"])
    # within a tier, more cores can still lift the worker pool (bounded)
    if cpu_cores:
        out["max_workers"] = max(out["max_workers"], min(cpu_cores, 16) // 2 + 1)
        out["max_workers"] = min(out["max_workers"], 16)
    if gpu_vram >= 8.0 and tier in ("high", "max"):
        out["deep_fetch_pages"] = min(out["deep_fetch_pages"] + 1, 6)
    return out


def detect_hardware(forced: str | None = None) -> HardwareProfile:
    """Detect the machine and derive the tier + tuning (the user's idea).

    NLCL_PROFILE=low|mid|high|max forces the tier; NLCL_WORKERS=n forces the
    research worker pool; both are read here so the rest of the stack only
    ever asks the returned profile.
    """
    pin = (forced or os.environ.get("NLCL_PROFILE") or "").strip().lower()
    cores, ram = _cpu_cores(), _ram_gb()
    gpu, vram = _gpu_info()
    if pin in TIERS:
        prof = HardwareProfile(tier=pin, forced=True, cpu_cores=cores,
                               ram_gb=ram, gpu_name=gpu, gpu_vram_gb=vram)
        prof.notes.append(f"profile pinned to '{pin}' via "
                          + ("flag" if forced else "NLCL_PROFILE")
                          + " — detection numbers below are informational")
    else:
        prof = HardwareProfile(tier=tier_for(cores, ram, gpu, vram),
                               cpu_cores=cores, ram_gb=ram,
                               gpu_name=gpu, gpu_vram_gb=vram)
        if ram == 0.0:
            prof.notes.append("RAM could not be probed — tier decided by CPU/GPU")
        if gpu and vram and vram < 8.0:
            prof.notes.append("GPU present but below 8 GB VRAM — treated as "
                              "acceleration, not the 'max' tier")
    # worker-pool pin wins over everything (explicit user intent)
    w = os.environ.get("NLCL_WORKERS", "").strip()
    if w.isdigit() and int(w) > 0:
        prof.notes.append(f"worker pool pinned to {w} via NLCL_WORKERS")
    return prof


def apply_profile(profile: HardwareProfile, retriever_mod=None) -> dict:
    """Apply a profile's tuning to the LIVE research stack.

    Patches the ARL retriever module constants (worker pool, wall budget,
    deep-fetch pages) and returns the tuning dict the caller (AutonomyGate)
    uses for the token refit and the v4.0 engine knobs.
    """
    t = dict(profile.tuning)
    if str(os.environ.get("NLCL_WORKERS", "")).strip().isdigit():
        t["max_workers"] = int(os.environ["NLCL_WORKERS"])
    if retriever_mod is not None:
        retriever_mod._MAX_WORKERS = max(1, t["max_workers"])
        retriever_mod._WALL_BUDGET = float(t["wall_budget"])
        retriever_mod._DEEP_FETCH_PAGES = max(1, t["deep_fetch_pages"])
    return t
