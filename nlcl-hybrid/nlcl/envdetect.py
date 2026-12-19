"""ENVDETECT (v12) — the OS reads WHERE it lives before it acts.

The user requirement: "it must check all its install environments —
VMware, VirtualBox, any other system — extract their information, and
based on that information start installing on any system autonomously."

detect() reads the REAL hardware inventory:
  * DMI            /sys/class/dmi/id/{sys_vendor,product_name,bios_vendor}
  * hypervisor     the cpu flags (hypervisor bit) + DMI signatures:
                   VMware Inc. -> vmware, innotek/Oracle -> virtualbox,
                   QEMU/Bochs -> qemu, Microsoft + Virtual Machine ->
                   hyper-v, Apple -> apple-vm; otherwise bare metal
  * boot mode      /sys/firmware/efi present -> uefi, else bios
  * CPU            model name + core count from /proc/cpuinfo
  * RAM            MemTotal / MemAvailable from /proc/meminfo
  * disks          /sys/block with sizes + models (the settle plane
                   consumes exactly this list)
  * GPU            the expected DRM module per platform (vmwgfx for
                   VMware, vboxvideo for VirtualBox, bochs/virtio-gpu for
                   QEMU) and whether the framebuffer exists
  * network        /sys/class/net interfaces

The card feeds the settle decision graph, the desktop banner, the
Workbench Monitor and `nlcl env`.  It is read live on every call — a
hotplugged disk changes the card without a reboot.
"""
from __future__ import annotations

import time
from pathlib import Path


def _read(p: str, limit: int = 128) -> str:
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace")[:limit].strip()
    except OSError:
        return ""


_DMI = {
    "vmware": ("VMware",),
    "virtualbox": ("innotek", "Oracle Corporation", "VirtualBox"),
    "qemu": ("QEMU", "Bochs"),
    "hyper-v": ("Microsoft Corporation",),
    "apple-vm": ("Apple Inc.",),
}


def _platform(dmi: dict) -> tuple[str, str]:
    """(platform, evidence) from DMI signatures; honest fallback."""
    vendor = (dmi.get("sys_vendor") or "").lower()
    product = (dmi.get("product_name") or "").lower()
    for plat, sigs in _DMI.items():
        for s in sigs:
            if s.lower() in vendor or s.lower() in product:
                if plat == "hyper-v" and "virtual machine" not in product:
                    continue        # Microsoft also ships real firmware
                return plat, f"DMI: {dmi.get('sys_vendor')} / {product}"
    flags = _read("/proc/cpuinfo", 8192)
    if " hypervisor" in flags:
        return "unknown-vm", "cpu flag 'hypervisor' set but DMI unknown"
    return "bare-metal", "no hypervisor signatures in DMI or cpuinfo"


def _disks() -> list[dict]:
    out = []
    base = Path("/sys/block")
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        name = d.name
        if name.startswith(("loop", "ram", "dm-", "zram", "sr")):
            if not name.startswith("sr"):
                continue
        try:
            size = int(_read(str(d / "size"), 32) or "0") * 512
        except ValueError:
            size = 0
        model = _read(str(d / "device" / "model"), 48) or \
            _read(str(d / "device" / "vendor"), 48)
        removable = _read(str(d / "removable"), 4) == "1"
        ro = _read(str(d / "ro"), 4) == "1"
        out.append({"block": name, "size_bytes": size,
                    "size_gib": round(size / (1 << 30), 2),
                    "model": model, "removable": removable,
                    "read_only": ro})
    return out


def _expected_gpu(platform: str) -> str:
    return {"vmware": "vmwgfx", "virtualbox": "vboxvideo",
            "qemu": "bochs / virtio-gpu", "hyper-v": "hyperv-drm",
            "apple-vm": "virtio-gpu"}.get(platform, "native DRM")


def _net() -> list[str]:
    try:
        return sorted(d.name for d in Path("/sys/class/net").iterdir())
    except OSError:
        return []


def detect() -> dict:
    """The live environment card (all values read fresh from sysfs)."""
    dmi = {
        "sys_vendor": _read("/sys/class/dmi/id/sys_vendor"),
        "product_name": _read("/sys/class/dmi/id/product_name"),
        "board_name": _read("/sys/class/dmi/id/board_name"),
        "bios_vendor": _read("/sys/class/dmi/id/bios_vendor"),
        "bios_version": _read("/sys/class/dmi/id/bios_version"),
    }
    platform, evidence = _platform(dmi)
    cpuinfo = _read("/proc/cpuinfo", 16384)
    model = ""
    cores = 0
    for ln in cpuinfo.splitlines():
        if ln.startswith("model name") and not model:
            model = ln.split(":", 1)[1].strip()
        if ln.startswith("processor"):
            cores += 1
    total_kb = 0
    avail_kb = 0
    for ln in _read("/proc/meminfo", 8192).splitlines():
        if ln.startswith("MemTotal"):
            total_kb = int(ln.split()[1])
        elif ln.startswith("MemAvailable"):
            avail_kb = int(ln.split()[1])
    fb = Path("/dev/fb0").exists()
    card = {
        "platform": platform,
        "platform_evidence": evidence,
        "hypervisor": platform != "bare-metal",
        "boot_mode": "uefi" if Path("/sys/firmware/efi").exists() else "bios",
        "dmi": dmi,
        "cpu": {"model": model, "cores": cores},
        "ram": {"total_gib": round(total_kb / (1 << 20), 2),
                "available_gib": round(avail_kb / (1 << 20), 2)},
        "gpu": {"framebuffer": fb,
                "expected_module": _expected_gpu(platform)},
        "disks": _disks(),
        "net": _net(),
        "detected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return card


def lines(card: dict | None = None) -> list[str]:
    """The `nlcl env` console rendering."""
    c = card or detect()
    d = c.get("dmi") or {}
    out = [
        f"platform    {c['platform']} ({c['boot_mode']} boot)",
        f"evidence     {c['platform_evidence']}",
        f"dmi          {d.get('sys_vendor', '?')} / {d.get('product_name', '?')}",
        f"cpu          {c['cpu']['model']} x{c['cpu']['cores']}",
        f"ram          {c['ram']['total_gib']} GiB "
        f"({c['ram']['available_gib']} GiB available)",
        f"gpu          framebuffer={'yes' if c['gpu']['framebuffer'] else 'no'}"
        f"  expected={c['gpu']['expected_module']}",
        "disks:"]
    for dk in c["disks"]:
        out.append(f"  {dk['block']:6} {dk['size_gib']:>8} GiB  "
                   f"{dk['model'][:32]:32} "
                   f"{'removable' if dk['removable'] else 'fixed'}")
    out.append(f"net          {', '.join(c['net']) or 'none'}")
    return out
