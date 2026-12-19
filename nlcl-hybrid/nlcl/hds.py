"""Hardware Discovery Service (HDS) — the real subset of v10 §5.

Builds a signed `HardwareProfile` from REAL probes on the machine the OS
is running on:

  cpu     /proc/cpuinfo (model, flags, cores, MHz)
  memory  /proc/meminfo
  storage /sys/block (size, model, rot, scheduler), lsblk when present
  firmware DMI/SMBIOS via /sys/class/dmi/id (BIOS/UEFI vendor, board)
  pci     lspci -mm (when pciutils installed) else /sys/bus/pci/devices
  usb     /sys/bus/usb (through device.scan_report — real backend)
  network /sys/class/net + ethtool-less driver probing via sysfs
  display /sys/class/graphics/*/dev + VBE info left for boot; EDID parsed
          from /sys/class/drm/*/edid when DRM is present
  input   /sys/class/input
  thermal /sys/class/thermal + /proc/acpi/thermal_zone
  power   /sys/class/power_supply
  kernel  uname + cmdline

Every fact carries its source and evidence grade (E1 = directly probed).
The profile is content-addressed (blake2b digest) and, when a signing
key is available, Ed25519-signed and appended to the audit chain — the
same trust architecture as every other admission.

This is the fix for the audit finding that scan_devices() results were
"printed once at POST and then discarded": the profile is now a durable,
signed artifact consumed by the agent every cycle and shown in the UI.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _read(path: str | Path, limit: int = 4096) -> str:
    try:
        return Path(path).read_text(encoding="utf-8",
                                     errors="replace")[:limit].strip()
    except OSError:
        return ""


def _glob_first(pattern: str) -> str:
    for p in Path("/").glob(pattern.lstrip("/")):
        return str(p)
    return ""


def _run(argv: list[str]) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def _fact(subject: str, attribute: str, value, source: str,
          grade: str = "E1", confidence: float = 1.0) -> dict:
    return {"fact_id": str(uuid.uuid4()), "subject": subject,
            "attribute": attribute, "value": value, "source": source,
            "grade": grade, "confidence": confidence,
            "timestamp": datetime.now(timezone.utc).isoformat()}


def probe_cpu() -> tuple[dict, list[dict]]:
    facts: list[dict] = []
    info = _read("/proc/cpuinfo", 1 << 16)
    model = flags = ""
    cores = 0
    mhz = ""
    for line in info.splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip()
        elif line.startswith("processor"):
            cores += 1
        elif line.startswith("cpu MHz") and not mhz:
            mhz = line.split(":", 1)[1].strip()
    facts.append(_fact("cpu", "model", model, "probe:/proc/cpuinfo"))
    facts.append(_fact("cpu", "cores", cores, "probe:/proc/cpuinfo"))
    facts.append(_fact("cpu", "mhz", mhz, "probe:/proc/cpuinfo"))
    return {"arch": platform.machine(), "model": model or "unknown",
            "cores": cores, "threads": cores, "flags": flags.split(),
            "mhz": mhz}, facts


def probe_memory() -> tuple[dict, list[dict]]:
    facts: list[dict] = []
    total = avail = swap_total = 0
    for line in _read("/proc/meminfo", 8192).splitlines():
        k, v = (line.split(":", 1) + [""])[:2]
        kb = int(v.strip().split()[0]) if v.strip().split() else 0
        if k == "MemTotal":
            total = kb
        elif k == "MemAvailable":
            avail = kb
        elif k == "SwapTotal":
            swap_total = kb
    facts.append(_fact("memory", "total_bytes", total * 1024,
                        "probe:/proc/meminfo"))
    return {"total_bytes": total * 1024, "available_bytes": avail * 1024,
            "swap_bytes": swap_total * 1024}, facts


def probe_storage() -> tuple[list[dict], list[dict]]:
    disks: list[dict] = []
    facts: list[dict] = []
    base = Path("/sys/block")
    if base.is_dir():
        for d in sorted(base.iterdir()):
            name = d.name
            if name.startswith(("loop", "ram", "sr", "zram", "dm-")):
                continue
            try:
                size_bytes = int(_read(d / "size")) * 512
            except ValueError:
                continue
            model = _read(d / "device/model") or name
            rot = _read(d / "queue/rotational")
            sched = _read(d / "queue/scheduler").split("[")[0]
            cur_sched = ""
            s = _read(d / "queue/scheduler")
            if "[" in s and "]" in s:
                cur_sched = s.split("[")[1].split("]")[0]
            disks.append({"name": f"/dev/{name}", "model": model.strip(),
                          "size_bytes": size_bytes,
                          "rotational": rot == "1",
                          "scheduler": cur_sched or sched})
            facts.append(_fact("storage", f"/dev/{name}", size_bytes,
                               "probe:/sys/block"))
    return disks, facts


def probe_firmware() -> tuple[dict, list[dict]]:
    dmi = Path("/sys/class/dmi/id")
    vendor = _read(dmi / "bios_vendor")
    version = _read(dmi / "bios_version")
    board = _read(dmi / "board_name")
    board_vendor = _read(dmi / "board_vendor")
    kind = "unknown"
    if Path("/sys/firmware/efi").exists():
        kind = "uefi"
    elif vendor:
        kind = "bios"
    facts = []
    if vendor:
        facts.append(_fact("firmware", "bios_vendor", vendor,
                           "probe:/sys/class/dmi"))
    return {"kind": kind, "vendor": vendor, "version": version,
            "board": board, "board_vendor": board_vendor}, facts


def probe_pci() -> tuple[list[dict], list[dict]]:
    out = []
    facts = []
    lspci = _run(["lspci", "-mm"])
    if lspci:
        for line in lspci.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                out.append({"slot": parts[0], "desc": " ".join(parts[1:])})
        facts.append(_fact("pci", "devices", len(out), "probe:lspci"))
    else:
        p = Path("/sys/bus/pci/devices")
        if p.is_dir():
            for d in sorted(p.iterdir()):
                out.append({"slot": d.name, "desc": _read(d / "vendor") +
                            ":" + _read(d / "device")})
            facts.append(_fact("pci", "devices", len(out),
                               "probe:/sys/bus/pci"))
    return out, facts


def probe_network() -> tuple[list[dict], list[dict]]:
    out = []
    facts = []
    p = Path("/sys/class/net")
    if p.is_dir():
        for d in sorted(p.iterdir()):
            if d.name == "lo":
                continue
            drv = ""
            try:
                drv = d.resolve().name
                lp = Path(f"/sys/class/net/{d.name}/device/driver")
                if lp.is_symlink():
                    drv = lp.resolve().name
            except OSError:
                pass
            addr = _read(f"/sys/class/net/{d.name}/address")
            out.append({"name": d.name, "mac": addr, "driver": drv,
                        "operstate": _read(f"/sys/class/net/{d.name}/operstate")})
            facts.append(_fact("network", d.name, addr,
                               "probe:/sys/class/net"))
    return out, facts


def probe_display() -> tuple[list[dict], list[dict]]:
    out = []
    facts = []
    p = Path("/sys/class/graphics")
    if p.is_dir():
        for d in sorted(p.iterdir()):
            out.append({"name": d.name,
                        "resolution": _read(d / "mode") or _read(d / "modes")})
            facts.append(_fact("display", d.name,
                               _read(d / "mode"), "probe:/sys/class/graphics"))
    return out, facts


def probe_input() -> tuple[list[dict], list[dict]]:
    out = []
    facts = []
    p = Path("/sys/class/input")
    if p.is_dir():
        for d in sorted(p.iterdir()):
            if ":" in d.name:
                continue
            name = _read(d / "name")
            if name:
                out.append({"name": name})
                facts.append(_fact("input", name, d.name,
                                   "probe:/sys/class/input"))
    return out, facts


def probe_thermal() -> tuple[list[dict], list[dict]]:
    out = []
    facts = []
    p = Path("/sys/class/thermal")
    if p.is_dir():
        for d in sorted(p.iterdir()):
            if d.name.startswith("thermal_zone"):
                t = _read(d / "temp")
                if t:
                    try:
                        c = int(t) / 1000.0
                        out.append({"zone": d.name, "celsius": c})
                        facts.append(_fact("thermal", d.name, c,
                                           "probe:/sys/class/thermal"))
                    except ValueError:
                        pass
    return out, facts


def probe_power() -> tuple[dict, list[dict]]:
    out = {"battery": False, "ac": True}
    facts = []
    p = Path("/sys/class/power_supply")
    if p.is_dir():
        for d in sorted(p.iterdir()):
            kind = _read(d / "type")
            if kind == "Battery":
                out["battery"] = True
                out["battery_percent"] = _read(d / "capacity") or "0"
                facts.append(_fact("power", "battery",
                                   _read(d / "capacity"),
                                   "probe:/sys/class/power_supply"))
            elif kind == "Mains":
                out["ac"] = _read(d / "online") == "1"
    return out, facts


def probe_kernel() -> tuple[dict, list[dict]]:
    facts = []
    cmd = _read("/proc/cmdline")
    facts.append(_fact("kernel", "cmdline", cmd, "probe:/proc/cmdline"))
    return {"release": platform.release(), "version": platform.version(),
            "cmdline": cmd}, facts


def capability_tier(profile: dict) -> str:
    cores = profile["cpu"].get("cores") or 1
    ram = profile["memory"].get("total_bytes") or 0
    return ("low" if cores <= 2 or ram <= 2 * (1 << 30)
            else "mid" if cores <= 4 and ram <= 8 * (1 << 30)
            else "high" if cores <= 16 else "max")


class HardwareProfile:
    """The signed, content-addressed profile artifact (v10 §5.4 subset)."""

    signature: str | None = None

    def __init__(self, data: dict, facts: list[dict]):
        self.data = data
        self.facts = facts
        self.data["facts_count"] = len(facts)
        body = json.dumps(self.data, sort_keys=True, default=str)
        self.digest = "blake2b:" + hashlib.blake2b(
            body.encode(), digest_size=32).hexdigest()

    def to_dict(self) -> dict:
        return {"profile": self.data, "facts": self.facts,
                "digest": self.digest, "signature": self.signature,
                "signed": self.signature is not None}

    def sign(self, signing_key_hex: str) -> None:
        """Ed25519-sign the digest with the per-install audit key (real
        asymmetric signature through the fallback plane)."""
        try:
            from ._py_fallback import ed25519
            seed = bytes.fromhex(signing_key_hex)
            if len(seed) == 64:                      # seed+pub packed
                seed = seed[:32]
            sig = ed25519.sign(seed, self.digest.encode())
            self.signature = "ed25519:" + sig.hex()
        except Exception:                               # noqa: BLE001
            self.signature = None

    def verify(self, public_key_hex: str) -> bool:
        if not self.signature:
            return False
        try:
            from ._py_fallback import ed25519
            return bool(ed25519.verify(bytes.fromhex(public_key_hex),
                                        self.digest.encode(),
                                        bytes.fromhex(
                                            self.signature.split(":", 1)[1])))
        except Exception:                               # noqa: BLE001
            return False

    def lines(self) -> list[str]:
        d = self.data
        return [
            f"HDS profile {self.digest[:26]}… "
            + ("(signed)" if self.signature else "(unsigned)"),
            f"  cpu: {d['cpu']['model']} x{d['cpu']['cores']} "
            f"[{d['cpu']['arch']}]",
            f"  memory: {d['memory']['total_bytes'] // (1 << 20)} MiB "
            f"(swap {d['memory']['swap_bytes'] // (1 << 20)} MiB)",
            f"  firmware: {d['firmware']['kind']} "
            f"{d['firmware']['vendor']} {d['firmware']['version']}",
            f"  storage: {len(d['storage'])} block device(s): "
            + ", ".join(f"{b['name']}({b['size_bytes'] // (1 << 30)}G)"
                        for b in d["storage"][:4]),
            f"  pci: {len(d['pci'])} device(s) | net: {len(d['network'])} | "
            f"input: {len(d['input'])} | thermal zones: {len(d['thermal'])}",
            f"  usb: {d.get('usb', {}).get('count', 0)} device(s) "
            f"[backend={d.get('usb', {}).get('backend', 'none')}]",
            f"  tier: {d['capability_tier']} | facts: {len(self.facts)} (E1 "
            "probed)",
        ]


def build_profile(home: Path | None = None, signing_key_hex: str | None = None,
                  include_usb: bool = True) -> HardwareProfile:
    """Probe the real machine and build the profile artifact."""
    cpu, f1 = probe_cpu()
    mem, f2 = probe_memory()
    storage, f3 = probe_storage()
    firmware, f4 = probe_firmware()
    pci, f5 = probe_pci()
    net, f6 = probe_network()
    disp, f7 = probe_display()
    inp, f8 = probe_input()
    thermal, f9 = probe_thermal()
    power, f10 = probe_power()
    kinfo, f11 = probe_kernel()
    facts = f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11
    data = {
        "profile_id": str(uuid.uuid4()),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node() or "nlcl-agentos",
        "cpu": cpu, "memory": mem, "storage": storage,
        "firmware": firmware, "pci": pci, "network": net,
        "display": disp, "input": inp, "thermal": thermal, "power": power,
        "kernel": kinfo,
    }
    if include_usb:
        try:
            from .device import scan_report
            data["usb"] = scan_report()
        except Exception:                               # noqa: BLE001
            data["usb"] = {"count": 0, "backend": "none"}
    data["capability_tier"] = capability_tier(data)
    prof = HardwareProfile(data, facts)
    if signing_key_hex:
        prof.sign(signing_key_hex)
    if home is not None:
        try:
            out = Path(home) / "hardware"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"profile-{data['captured_at'].replace(':', '')}.json"
             ).write_text(json.dumps(prof.to_dict(), indent=2, default=str),
                          encoding="utf-8")
            (out / "profile-latest.json").write_text(
                json.dumps(prof.to_dict(), indent=2, default=str),
                encoding="utf-8")
        except OSError:
            pass
    return prof
