"""Layer 3 — The Device Body (v9.0 §3, Layer 3; Appendix A.3).

Autonomous USB discovery, analysis and synthesis: the usb-rea MCP
toolset (capture / mark / diff / infer / scaffold / replay), the
four-stage driver-synthesis pipeline with Stage-2 binary escalation,
the State-as-a-File cross-layer protocol, and the Hardware-in-the-Loop
harness that admits or quarantines every generated driver.

Everything runs offline against the MockUsbSensor (a device with a real
plaintext framing protocol and a real HMAC-SHA256 challenge-response)
and against real libusb hardware when pyusb + a backend are installed —
the pipeline code is identical for both.
"""
from __future__ import annotations

from .usb_rea import (CaptureSession, DiffReport, MessageTemplate,
                      ProtocolReport, UsbDescriptor, UsbPacket,
                      capture_start, capture_stop, diff_actions, infer,
                      mark_action, replay_packet, scaffold_driver)
from .binary_analysis import (BinaryAnalysisReport, analyze_binary,
                              ghidra_available, locate_vendor_binary, redact)
from .driver_synthesis import DriverSynthesisPipeline, SynthesisCard
from .hil import HILHarness, HILResult, MockUsbSensor
from .state_file import StateFile
from .hotplug import DeviceWatcher, DeviceEvent, scan_snapshot
from .pyusb_backend import SysfsBackend, PyUsbBackend, best_backend, \
    backend_report
from .ldc import LearnedDriverController, SafetyEnvelope


def scan_devices() -> list[UsbDescriptor]:
    """Enumerate REAL USB devices on this machine (audit fix: the old code
    silently returned [] when pyusb was missing — mass-storage flash drives
    in VirtualBox/VMware guests were invisible).

    Order of backends (honest, non-silent):
      1. sysfs /sys/bus/usb — always present on Linux, needs no privilege:
         every attached device (including flash drives) is discovered;
      2. pyusb/libusb — optional, adds endpoint-level I/O.

    Failures are STRUCTURED, never swallowed: each probe records its
    outcome, and the result is logged through nlcl.logs so "the OS saw
    nothing because it never looked" can never happen again.
    """
    from ..logs import get_logger
    log = get_logger("device")
    out: list[UsbDescriptor] = []
    notes: list[str] = []
    backend = best_backend()
    if backend is not None:
        try:
            out = backend.list_devices()
            notes.append(f"backend={backend.name} devices={len(out)}")
        except Exception as e:                          # noqa: BLE001
            notes.append(f"backend={backend.name} error={e}")
            out = []
    else:
        notes.append("no backend available (sysfs absent, pyusb absent)")
    log.info("scan_devices", {"devices": len(out), "notes": notes},
             where="events")
    return out


def scan_report() -> dict:
    """The structured version used by boot, agentd and the workbench."""
    backend = backend_report()
    devices = scan_devices()
    return {"backend": backend.get("backend", "none"),
            "backend_capabilities": backend.get("capabilities", []),
            "pyusb": backend.get("pyusb_available", False),
            "devices": [{"vid": d.vid, "pid": d.pid, "serial": d.serial,
                         "manufacturer": d.manufacturer, "product": d.product,
                         "interfaces": [dict(i) for i in
                                        (d.interfaces or [])]}
                        for d in devices],
            "count": len(devices)}


__all__ = [
    "CaptureSession", "DiffReport", "MessageTemplate", "ProtocolReport",
    "UsbDescriptor", "UsbPacket",
    "capture_start", "capture_stop", "diff_actions", "infer",
    "mark_action", "replay_packet", "scaffold_driver",
    "BinaryAnalysisReport", "analyze_binary", "ghidra_available",
    "locate_vendor_binary", "redact",
    "DriverSynthesisPipeline", "SynthesisCard",
    "HILHarness", "HILResult", "MockUsbSensor",
    "StateFile", "scan_devices", "scan_report",
    "DeviceWatcher", "DeviceEvent", "scan_snapshot",
    "SysfsBackend", "PyUsbBackend", "best_backend", "backend_report",
    "LearnedDriverController", "SafetyEnvelope",
]
