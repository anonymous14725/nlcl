"""usb-rea MCP — Layer 3, the Device Body (v9.0 §3; the `usb-rea` toolset).

The Model-Context-Protocol toolset for USB reverse engineering:
  capture_start / capture_stop — record USB traffic (usbmon on Linux,
      USBPcap on Windows; the recorded trace is a list of UsbPackets)
  mark_action  — label actions taken in a vendor app so traffic can be
      correlated with behaviour
  diff_actions — diff packets between actions to find which bytes change
  infer        — message templates + an evidence-backed protocol report
  scaffold_driver — generate a PyUSB/libusb driver + replay tests
  replay_packet   — send a packet to the device (behind a confirmation
      gate: this is the one operation that touches hardware, v9.0 §3)

Everything works against a `UsbBackend` abstraction.  Two backends ship:
  PyUsbBackend   — a real device via pyusb/libusb, when installed
  (mock backends — the HIL harness in hil.py — drive the whole pipeline
   offline, so capture/diff/infer/scaffold/replay are testable anywhere)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class UsbPacket:
    endpoint: int
    direction: str                 # "OUT" (host->device) | "IN" (device->host)
    data: bytes
    ts: float
    marker: str | None = None      # which marked action it belongs to

    def hex(self) -> str:
        return self.data.hex()


@dataclass
class UsbDescriptor:
    vid: str
    pid: str
    serial: str = "SN-000000"
    manufacturer: str = "unknown"
    product: str = "unknown"
    interfaces: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        ifs = "; ".join(f"if{it['n']}: {it['class']}/{it['proto']}"
                        for it in self.interfaces) or "no interfaces"
        return (f"{self.manufacturer} {self.product} "
                f"[{self.vid}:{self.pid}] serial={self.serial} ({ifs})")


class CaptureSession:
    """Records a labelled USB trace (`capture_start` .. `capture_stop`)."""

    def __init__(self, backend):
        self.backend = backend
        self.packets: list[UsbPacket] = []
        self.started_at: float | None = None
        self.stopped_at: float | None = None
        self._current: str | None = None

    def start(self) -> None:
        self.started_at = time.time()

    def mark_action(self, label: str) -> None:
        """`mark_action`: everything the app does until the next mark is
        grouped under this label."""
        self._current = label

    def record(self, endpoint: int, direction: str, data: bytes) -> UsbPacket:
        p = UsbPacket(endpoint, direction, bytes(data), time.time(),
                      marker=self._current)
        self.packets.append(p)
        return p

    def stop(self) -> list[UsbPacket]:
        self.stopped_at = time.time()
        return self.packets


class DiffReport:
    """`diff_actions`: per-byte variability between labelled actions."""

    def __init__(self, groups: dict[str, list[UsbPacket]]):
        self.groups = groups
        self.changing: dict[str, list[int]] = {}
        self.stable: dict[str, list[int]] = {}

    def compute(self) -> "DiffReport":
        for label, pkts in self.groups.items():
            if not pkts:
                continue
            n = min(len(p.data) for p in pkts)
            changing, stable = [], []
            for i in range(n):
                vals = {p.data[i] for p in pkts}
                (changing if len(vals) > 1 else stable).append(i)
            self.changing[label] = changing
            self.stable[label] = stable
        return self

    def high_entropy(self, threshold: float = 0.85) -> bool:
        """Does the payload look opaque (encrypted) rather than structured?
        Plaintext protocols have stable headers/framing; encrypted ones
        change almost every byte between two identical actions."""
        for label, pkts in self.groups.items():
            if len(pkts) < 2:
                continue
            n = min(len(p.data) for p in pkts)
            if n == 0:
                continue
            changed = len(self.changing.get(label, []))
            if changed / n >= threshold:
                return True
        return False

    def to_dict(self) -> dict:
        return {"changing": {k: v for k, v in self.changing.items()},
                "stable": {k: v for k, v in self.stable.items()},
                "encrypted_likely": self.high_entropy()}


@dataclass
class MessageTemplate:
    action: str
    endpoint: int
    direction: str
    length: int
    template: list[int | None]       # None = variable byte slot
    checksum_positions: list[int] = field(default_factory=list)

    def describe(self) -> str:
        t = "".join(f"{b:02x}" if b is not None else "XX"
                    for b in self.template)
        return f"{self.action} {self.direction} ep{self.endpoint} [{t}]"

    def to_dict(self) -> dict:
        return {"action": self.action, "endpoint": self.endpoint,
                "direction": self.direction, "length": self.length,
                "template": list(self.template),
                "checksum_positions": self.checksum_positions}


@dataclass
class ProtocolReport:
    """`infer` output: the evidence-backed protocol report (v9.0 §3)."""
    device: str
    templates: list[MessageTemplate] = field(default_factory=list)
    plaintext: bool = True
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"device": self.device, "plaintext": self.plaintext,
                "templates": [t.to_dict() for t in self.templates],
                "evidence": self.evidence}

    def lines(self) -> list[str]:
        out = [f"protocol report for {self.device}: "
               f"{'plaintext' if self.plaintext else 'ENCRYPTED/OPAQUE'}"]
        for t in self.templates:
            out.append("  " + t.describe())
        return out


def capture_start(backend) -> CaptureSession:
    sess = CaptureSession(backend)
    sess.start()
    return sess


def capture_stop(session: CaptureSession) -> list[UsbPacket]:
    return session.stop()


def mark_action(session: CaptureSession, label: str) -> None:
    session.mark_action(label)


def diff_actions(packets: list[UsbPacket]) -> DiffReport:
    groups: dict[str, list[UsbPacket]] = {}
    for p in packets:
        if p.marker is None:
            continue
        groups.setdefault(p.marker, []).append(p)
    return DiffReport(groups).compute()


def _checksum_positions(pkts: list[UsbPacket]) -> list[int]:
    """Positions whose byte equals the sum of the others, mod 256, in
    every packet — the classic linear checksum layout."""
    n = min(len(p.data) for p in pkts)
    hits = []
    for i in range(n):
        ok = all(
            p.data[i] == (sum(p.data[:i]) + sum(p.data[i + 1:])) % 256
            for p in pkts)
        if ok:
            hits.append(i)
    return hits


def infer(packets: list[UsbPacket], device: str = "unknown") -> ProtocolReport:
    """Turn a labelled trace into message templates.

    An action usually has a request (OUT) and a reply (IN); each gets its
    own template, the reply suffixed `:reply` — exactly the two sides a
    generated driver must speak.
    """
    groups: dict[tuple[str, str], list[UsbPacket]] = {}
    order: list[tuple[str, str]] = []
    for p in packets:
        if p.marker is None:
            continue
        key = (p.marker, p.direction)
        if key not in groups:
            order.append(key)
        groups.setdefault(key, []).append(p)
    report = ProtocolReport(device=device)
    # per-marker variability for the plaintext/entropy verdict
    per_marker: dict[str, list[UsbPacket]] = {}
    for (m, _d), pkts in groups.items():
        per_marker.setdefault(m, []).extend(pkts)
    entropy = DiffReport(per_marker).compute()
    for (label, direction) in order:
        pkts = groups[(label, direction)]
        n = min(len(p.data) for p in pkts)
        template: list[int | None] = []
        for i in range(n):
            vals = {p.data[i] for p in pkts}
            template.append(None if len(vals) > 1 else pkts[0].data[i])
        name = label if direction == "OUT" else f"{label}:reply"
        report.templates.append(MessageTemplate(
            action=name, endpoint=pkts[0].endpoint, direction=direction,
            length=n, template=template,
            checksum_positions=_checksum_positions(pkts) if len(pkts) >= 2 else []))
    report.plaintext = not entropy.high_entropy()
    report.evidence = {
        "packets": len(packets),
        "actions": sorted({m for (m, _d) in groups}),
        "per_action_changing": {k: len(v) for k, v in entropy.changing.items()},
    }
    return report


def scaffold_driver(report: ProtocolReport, device_sn: str = "",
                    crypto: dict | None = None) -> str:
    """Generate a runnable PyUSB-style driver from the protocol report.

    When the report is plaintext, the driver speaks the inferred framing
    directly.  When Stage 2 (binary analysis) identified the crypto, the
    generated driver implements that challenge-response in open() first.
    The driver is plain Python that talks over a `backend` object with
    write/read — identical code path for real libusb devices and the
    HIL mock."""
    crypto = crypto or {}
    tmpl_lines = "\n".join(
        f"        {t.action!r}: {t.to_dict()}," for t in report.templates
    ) or "        # no templates inferred"
    open_block = "        pass"
    if crypto:
        kind = crypto.get("crypto", "none")
        kdf = crypto.get("key_derivation", "unknown")
        salt = crypto.get("salt", "")
        open_block = f'''        # challenge-response identified by binary analysis ({kind});
        # key derivation: {kdf}
        import os as _os
        challenge = _os.urandom(self.CHALLENGE_LEN)
        key = self._derive_key()
        response = hmac.new(key, challenge, hashlib.sha256).digest()[:self.CHALLENGE_LEN]
        self.backend.write(0, challenge + response)
        status = self.backend.read(0, 4)'''
    crypto_methods = ""
    if crypto:
        salt_literal = crypto.get("salt", "")
        crypto_methods = f'''
    def _derive_key(self) -> bytes:
        # key derivation per the decompiled vendor logic — logic only,
        # the raw key material never appears in the audit record (A.3.6)
        return hashlib.sha256((self.serial + "{salt_literal}").encode()).digest()

    def _challenge_response(self, challenge: bytes) -> bytes:
        return hmac.new(self._derive_key(), challenge,
                        hashlib.sha256).digest()[:self.CHALLENGE_LEN]
'''
    src = f'''"""Generated PyUSB-style driver — by nlcl usb-rea scaffold_driver.

Device: {report.device}
Protocol: {'plaintext' if report.plaintext else 'encrypted (challenge-response)'}
"""
from __future__ import annotations

import hashlib
import hmac


class Driver:
    VID = "{report.device.split(':')[0] if ':' in report.device else '0x0000'}"
    CHALLENGE_LEN = 32

    TEMPLATES = {{
{tmpl_lines}
    }}

    def __init__(self, backend, serial: str = "{device_sn}"):
        self.backend = backend
        self.serial = serial
{crypto_methods}
    def open(self) -> None:
{open_block}

    def transfer(self, action: str, payload: bytes = b"") -> bytes:
        tmpl = self.TEMPLATES.get(action)
        if tmpl is None:
            raise KeyError(f"unknown action {{action}}")
        var = [i for i, b in enumerate(tmpl["template"]) if b is None]
        pkt = bytearray(0 if b is None else b for b in tmpl["template"])
        for pos, val in zip(var, payload[: len(var)]):
            pkt[pos] = val
        if tmpl["checksum_positions"]:
            for cp in tmpl["checksum_positions"]:
                pkt[cp] = sum(pkt[: cp] + pkt[cp + 1:]) % 256
        if tmpl["direction"] == "OUT":
            self.backend.write(tmpl["endpoint"], bytes(pkt))
            reply = self.TEMPLATES.get(action + ":reply")
            if reply is not None:
                return self.backend.read(reply["endpoint"], reply["length"])
            return b""
        return self.backend.read(tmpl["endpoint"], tmpl["length"])

    def read_sample(self) -> bytes:
        """The device's advertised sample action, framed per the template."""
        for action in self.TEMPLATES:
            if "read" in action and not action.endswith(":reply"):
                return self.transfer(action)
        raise RuntimeError("no read action in protocol report")
'''
    return src


def replay_packet(backend, packet: UsbPacket,
                  confirmed: bool = False) -> bytes | None:
    """Send one packet to the device.  This is the operation that touches
    hardware, so it goes through the REAL Safety Kernel gate (v9.0 §3):
    capability `usb`, risk class B, and the kernel refuses unless
    `confirmed` is part of the signed request — a caller declaring
    `confirmed=True` by itself is not enough when the kernel is down
    (fail-closed, A.6.6)."""
    from ..governance import enforcement
    enforcement.gate().require(
        principal="agent", action=f"replay packet ep{packet.endpoint}",
        capability="usb", risk_class="B",
        resource={"confirmed": bool(confirmed),
                  "bytes": len(packet.data)})
    backend.write(packet.endpoint, packet.data)
    if packet.direction == "IN":
        return backend.read(packet.endpoint, len(packet.data))
    return None
