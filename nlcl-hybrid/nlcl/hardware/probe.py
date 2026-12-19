"""Hardware probe: the node understands the machine it lives on.

The registry is environment-aware (Glass Box §4.2): at boot we probe the real
machine — CPU, memory, storage, network, OS, and the toolchain binaries that
exist — and register only the tools that can actually run.  Everything is
read-only, cross-platform (Linux /proc, Windows registry-free commands, macOS
sysctl), and fails soft: a probe that errors is reported, never crashes boot.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _first_int(text: str, pattern: str) -> int:
    import re
    m = re.search(pattern, text)
    return int(m.group(1)) if m else 0


@dataclass
class HardwareProfile:
    os_name: str = ""
    os_release: str = ""
    arch: str = ""
    kernel: str = ""
    hostname: str = ""
    python_version: str = ""
    cpu_model: str = "unknown"
    cpu_cores: int = 0
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    disks: list[dict] = field(default_factory=list)
    net_interfaces: list[str] = field(default_factory=list)
    has_docker: bool = False
    has_container_runtime: str = ""
    toolchains: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    # ----------------------------------------------------------------- summary
    def post_lines(self) -> list[str]:
        ram = f"{self.ram_total_mb} MB" if self.ram_total_mb else "unknown"
        disks = ", ".join(f"{d['mount']}:{d['total_gb']:.0f}GB"
                          for d in self.disks[:4]) or "none"
        tools = ", ".join(k for k, v in self.toolchains.items() if v) or "none"
        return [
            f"cpu        : {self.cpu_model} ({self.cpu_cores} cores)",
            f"memory     : {ram} total, {self.ram_available_mb} MB available",
            f"storage    : {disks}",
            f"network    : {', '.join(self.net_interfaces) or 'none detected'}",
            f"os         : {self.os_name} {self.os_release} ({self.arch}) kernel {self.kernel}",
            f"host       : {self.hostname}",
            f"python     : {self.python_version}",
            f"toolchains : {tools}",
            f"containers : {self.has_container_runtime or 'none detected'}",
        ]

    def to_dict(self) -> dict:
        return {"cpu_model": self.cpu_model, "cpu_cores": self.cpu_cores,
                "ram_total_mb": self.ram_total_mb, "ram_available_mb": self.ram_available_mb,
                "os_name": self.os_name, "os_release": self.os_release,
                "arch": self.arch, "kernel": self.kernel, "hostname": self.hostname,
                "python_version": self.python_version,
                "disks": self.disks, "net_interfaces": self.net_interfaces,
                "has_docker": self.has_docker,
                "container_runtime": self.has_container_runtime,
                "toolchains": self.toolchains}


def _cpu(p: HardwareProfile) -> None:
    try:
        p.cpu_cores = os.cpu_count() or 1
    except Exception:                                          # noqa: BLE001
        p.cpu_cores = 1
    if sys.platform == "linux":
        info = _read("/proc/cpuinfo")
        for line in info.splitlines():
            if line.startswith("model name"):
                p.cpu_model = line.split(":", 1)[1].strip()
                break
        if not p.cpu_model:
            p.cpu_model = platform.processor() or f"{p.cpu_cores}-core CPU"
    elif sys.platform == "win32":
        p.cpu_model = platform.processor() or "Windows CPU"
    else:
        p.cpu_model = platform.processor() or f"{p.cpu_cores}-core CPU"


def _memory(p: HardwareProfile) -> None:
    if sys.platform == "linux":
        mi = _read("/proc/meminfo")
        p.ram_total_mb = _first_int(mi, r"MemTotal:\s+(\d+) kB") // 1024
        p.ram_available_mb = _first_int(mi, r"MemAvailable:\s+(\d+) kB") // 1024
    elif sys.platform == "win32":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize, "
                    "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"])
        if out:
            parts = out.split()
            if len(parts) >= 2:
                p.ram_total_mb = int(parts[0]) // 1024
                p.ram_available_mb = int(parts[1]) // 1024
    else:
        out = _run(["sysctl", "-n", "hw.memsize"])
        if out.strip().isdigit():
            p.ram_total_mb = int(out.strip()) // (1024 * 1024)
    if p.ram_total_mb and not p.ram_available_mb:
        p.ram_available_mb = p.ram_total_mb // 2            # honest fallback


def _disks(p: HardwareProfile) -> None:
    import shutil as _sh
    candidates = [Path.home()]
    if sys.platform == "win32":
        for letter in "CDEFGH":
            d = Path(f"{letter}:\\")
            if d.exists():
                candidates.append(d)
    else:
        candidates += [Path("/"), Path("/tmp"), Path.home() / ".nlcl"]
    seen = set()
    for c in candidates:
        try:
            key = str(c.resolve())
            if key in seen:
                continue
            seen.add(key)
            t, used, free = _sh.disk_usage(c)
            p.disks.append({"mount": key, "total_gb": t / 1024**3,
                            "free_gb": free / 1024**3})
        except (OSError, RuntimeError):
            continue
    p.disks.sort(key=lambda d: -d["total_gb"])
    p.disks = p.disks[:6]


def _net(p: HardwareProfile) -> None:
    p.hostname = socket.gethostname()
    if sys.platform == "linux":
        if Path("/sys/class/net").is_dir():
            p.net_interfaces = sorted(x.name for x in
                                      Path("/sys/class/net").iterdir()
                                      if not x.name.startswith("lo"))
    if not p.net_interfaces:
        # hostname -I style fallback is unreliable; enumerate via socket
        try:
            infos = socket.getaddrinfo(socket.gethostname(), None)
            p.net_interfaces = sorted({i[4][0] for i in infos
                                       if i[0] == socket.AF_INET}) or ["default"]
        except OSError:
            p.net_interfaces = ["default"]


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


TOOLCHAIN_BINARIES = {
    "cargo": "cargo", "rustc": "rustc", "node": "node", "git": "git",
    "docker": "docker", "podman": "podman", "make": "make",
    "python": "python", "pip": "pip", "pytest": "pytest",
}


def _toolchains(p: HardwareProfile) -> None:
    for key, binary in TOOLCHAIN_BINARIES.items():
        if key == "python":
            p.toolchains[key] = True
            continue
        p.toolchains[key] = shutil.which(binary) is not None
    for runtime in ("docker", "podman"):
        if p.toolchains.get(runtime):
            p.has_docker = True
            p.has_container_runtime = runtime
            break


def probe_hardware() -> HardwareProfile:
    """Read the real machine; never raises."""
    p = HardwareProfile()
    try:
        p.os_name = platform.system() or "unknown"
        p.os_release = platform.release() or ""
        p.arch = platform.machine() or ""
        p.kernel = platform.version()[:48] if platform.version() else ""
        p.python_version = platform.python_version()
        _cpu(p)
        _memory(p)
        _disks(p)
        _net(p)
        _toolchains(p)
        p.raw = p.to_dict()
    except Exception as e:                                    # noqa: BLE001
        p.raw = {"probe_error": str(e)[:200]}
    return p
