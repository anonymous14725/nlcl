"""PyUsbBackend — the backend the v9 docstring promised but the code never
shipped (audit: "class PyUsbBackend is not even defined").

Three real backends, tried in order, honestly reported:

  1. SysfsBackend  — /sys/bus/usb descriptors (Linux, always available,
                     zero privileges).  Read-only discovery + device
                     metadata + hotplug-grade enumeration.  This is the
                     default inside the NLCL OS.
  2. PyUsbBackend  — libusb via the `usb` package when pyusb AND a libusb
                     backend are installed.  Descriptor-level discovery
                     plus endpoint I/O (control/bulk/interrupt) with the
                     same write/read surface as MockUsbSensor, so the
                     driver-synthesis pipeline runs against REAL hardware.
  3. MockUsbSensor — the offline test device (unchanged role).

Backends report `capabilities` so callers never guess: the HIL harness
only claims "hardware-in-the-loop" when a real backend is attached.
"""
from __future__ import annotations

from pathlib import Path

from .usb_rea import UsbDescriptor
from .hotplug import scan_snapshot


class SysfsBackend:
    """Real USB discovery from /sys/bus/usb (the always-there backend)."""

    name = "sysfs"
    capabilities = ("enumerate", "metadata", "hotplug")
    requires = "linux sysfs"

    def list_devices(self) -> list[UsbDescriptor]:
        out: list[UsbDescriptor] = []
        for addr, d in scan_snapshot().items():
            try:
                out.append(UsbDescriptor(
                    vid=d["vid"], pid=d["pid"], serial=d.get("serial", ""),
                    manufacturer=d.get("manufacturer", "") or "unknown",
                    product=d.get("product", "") or addr,
                    interfaces=[{"n": 0, "class": d.get("devclass", "unknown"),
                                 "proto": d.get("driver", "")}]))
            except Exception:                           # noqa: BLE001
                continue
        return out

    def describe(self) -> dict:
        return {"backend": self.name, "capabilities": list(self.capabilities),
                "devices": len(self.list_devices())}


class PyUsbBackend:
    """libusb-backed I/O (pyusb when present) — REAL control/bulk traffic."""

    name = "pyusb"
    capabilities = ("enumerate", "metadata", "open", "control", "bulk", "interrupt")
    requires = "pyusb + libusb"

    def __init__(self):
        import usb.core                     # hard requirement: fail loudly
        import usb.util
        self.usb = usb.core
        self.util = usb.util
        self._ctx_devices = None

    @classmethod
    def available(cls) -> bool:
        try:
            import usb.core                 # noqa: F401
            import usb.util                 # noqa: F401
            # a backend must actually initialise, not just import
            backend = cls._find_backend()
            return backend is not None
        except Exception:                               # noqa: BLE001
            return False

    @staticmethod
    def _find_backend():
        try:
            import usb.backend.libusb1 as libusb1
            return libusb1.get_backend()
        except Exception:                               # noqa: BLE001
            return None

    # ------------------------------------------------------------ discovery
    def list_devices(self) -> list[UsbDescriptor]:
        found = []
        for d in self.usb.find(find_all=True):
            found.append(self._descriptor_of(d))
        return found

    def _descriptor_of(self, dev) -> UsbDescriptor:
        def s(x):
            try:
                return str(x) if x else ""
            except Exception:                           # noqa: BLE001
                return ""
        ifaces = []
        try:
            for cfg in dev:
                for i in cfg:
                    ifaces.append({"n": i.bInterfaceNumber,
                                   "class": f"0x{i.bInterfaceClass:02x}",
                                   "proto": str(i.bInterfaceProtocol)})
        except Exception:                               # noqa: BLE001
            ifaces = [{"n": 0, "class": "unknown", "proto": ""}]
        return UsbDescriptor(vid=f"0x{dev.idVendor:04x}",
                             pid=f"0x{dev.idProduct:04x}",
                             serial=s(dev.serial_number),
                             manufacturer=s(dev.manufacturer) or "libusb device",
                             product=s(dev.product) or "unnamed",
                             interfaces=ifaces)

    # ------------------------------------------------------------------- io
    def open(self, vid: str, pid: str):
        dev = self.usb.find(idVendor=int(vid, 16), idProduct=int(pid, 16))
        if dev is None:
            raise IOError(f"no usb device {vid}:{pid}")
        try:
            dev.set_configuration()
        except self.usb.USBError:
            pass                    # already configured
        return dev

    def write(self, dev, endpoint: int, data: bytes, timeout: int = 1000):
        return dev.write(endpoint, data, timeout)

    def read(self, dev, endpoint: int, size: int, timeout: int = 1000):
        return bytes(dev.read(endpoint, size, timeout))


def best_backend():
    """Choose the strongest REAL backend available, honestly reporting."""
    if PyUsbBackend.available():
        try:
            return PyUsbBackend()
        except Exception:                               # noqa: BLE001
            pass
    if Path("/sys/bus/usb/devices").is_dir():
        return SysfsBackend()
    return None


def backend_report() -> dict:
    b = best_backend()
    if b is None:
        return {"backend": "none",
                "note": "no sysfs and no pyusb — device synthesis only "
                        "runs on its offline MockUsbSensor test devices"}
    rep = b.describe()
    rep["pyusb_available"] = PyUsbBackend.available()
    return rep
