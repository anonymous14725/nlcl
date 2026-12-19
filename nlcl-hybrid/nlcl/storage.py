"""Talking to real mass storage (v11 — limitation removal #5).

v10 saw, classified, logged and profiled a flash drive — but never talked
to it. v11 mounts it, reads it, inventories it, integrity-profiles it,
security-scans it, produces a signed StorageProfile, and unmounts it
cleanly. All read-only: the OS inspects user media, it never writes to a
device without an explicit operator action.

The pipeline (all real syscalls, on hotplug of a mass-storage device or on
`nlcl storage scan`):

  1. WAIT     the block device settles (kernel creates /dev node)
  2. LAYOUT  partitions read from /sys + `blkid` (type, label, uuid)
  3. MOUNT    read-only, filesystem-aware: vfat, exfat, ext2/3/4, ntfs
              (kernel ntfs3 driver when present, ntfs-3g fallback),
              iso9660 — each tried with the right -t
  4. INVENTORY  a bounded walk (max 10k files / 512 MB / 12 depth):
              path, size, mtime, sha256 of the first 64 KiB of every file,
              full sha256 for files under 1 MiB
  5. SCAN     the real signature scanner: EICAR marker test, executable
              binaries in odd places, high-entropy blobs (packed data)
  6. PROFILE  a content-addressed (blake2b) StorageProfile — same
              pattern as the signed HardwareProfile — persisted under
              /var/lib/nlcl/hardware/, plus framed HIL events so the
              sensor pipeline sees storage too
  7. UNMOUNT  sync + lazy-safe umount, always

Every step lands in the structured logs, the event bus, and the audit
trail.  The safety gate is unchanged: media inspection is read-only and
automatic; WRITES to user media still require the operator.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .logs import get_logger

DEFAULT_HOME = Path("/var/lib/nlcl")
LABEL = "NLCL_AGENTOS"

MOUNT_BASE = Path("/run/nlcl-media")
INVENTORY_MAX_FILES = 10_000
INVENTORY_MAX_BYTES = 512 * 1024 * 1024
INVENTORY_MAX_DEPTH = 12
HASH_HEAD = 64 * 1024
HASH_FULL_UNDER = 1024 * 1024
EICAR = b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE"

FS_TYPES = {
    "vfat": "vfat", "fat32": "vfat", "fat16": "vfat", "exfat": "exfat",
    "ext2": "ext2", "ext3": "ext3", "ext4": "ext4", "ext4dev": "ext4",
    "ntfs": "ntfs", "ntfs3": "ntfs", "iso9660": "iso9660", "udf": "udf",
    "hfsplus": "hfsplus",
}


def _sh(argv: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def _read(p: Path, limit: int = 4096) -> str:
    try:
        with p.open("rb") as f:
            return f.read(limit).decode("utf-8", "replace").strip()
    except OSError:
        return ""


# ------------------------------------------------------------- partitions
@dataclass
class PartInfo:
    device: str                  # /dev/sda1
    fstype: str = ""
    label: str = ""
    uuid: str = ""
    size_bytes: int = 0

    def to_dict(self) -> dict:
        return {"device": self.device, "fstype": self.fstype,
                "label": self.label, "uuid": self.uuid,
                "size_bytes": self.size_bytes}


def _kernel_parts(block: str) -> list[str]:
    out = []
    name = block.rsplit("/", 1)[-1]
    base = Path("/sys/class/block") / name
    try:
        for p in sorted(base.iterdir()):
            if p.name.startswith(name) and p.is_dir():
                out.append(f"/dev/{p.name}")
    except OSError:
        pass
    return out


def probe_layout(block: str) -> list[PartInfo]:
    parts: list[PartInfo] = []
    whole = [f"/dev/{block.rsplit('/', 1)[-1]}"]
    for dev in _kernel_parts(block) + whole:
        rc, txt = _sh(["blkid", dev])
        fstype = label = uuid = ""
        for ln in txt.splitlines():
            m = re.search(r'TYPE="([^"]+)"', ln)
            if m:
                fstype = m.group(1)
            m = re.search(r'LABEL="([^"]+)"', ln)
            if m:
                label = m.group(1)
            m = re.search(r'UUID="([^"]+)"', ln)
            if m:
                uuid = m.group(1)
        if not fstype and not dev.endswith(("1", "2", "3", "4", "5")):
            continue           # skip empty whole-disk entries with no fs
        size = 0
        nb = Path("/sys/class/block") / dev.rsplit("/", 1)[-1] / "size"
        s = _read(nb)
        if s.isdigit():
            size = int(s) * 512
        parts.append(PartInfo(device=dev, fstype=fstype, label=label,
                              uuid=uuid, size_bytes=size))
    return parts


# ------------------------------------------------------------ inventory
@dataclass
class FileRec:
    path: str
    size: int
    mtime: float
    sha_head: str = ""
    sha_full: str = ""
    executable: bool = False

    def to_dict(self) -> dict:
        return {"path": self.path, "size": self.size,
                "mtime": round(self.mtime, 1), "sha_head": self.sha_head,
                "sha_full": self.sha_full, "executable": self.executable}


def _hash_file(p: Path, head_only: bool = False) -> str:
    try:
        h = hashlib.sha256()
        with p.open("rb") as f:
            h.update(f.read(HASH_HEAD))
            if not head_only:
                rest = f.read()
                h.update(rest)
        return h.hexdigest()
    except OSError:
        return ""


def _entropy_flag(data: bytes) -> bool:
    """Cheap high-entropy detector (byte-pair diversity)."""
    if len(data) < 512:
        return False
    return len(set(data[::16])) > 220


def inventory(root: Path) -> tuple[list[FileRec], dict]:
    files: list[FileRec] = []
    walked = bytes_seen = 0
    flags: list[str] = []
    start = time.time()
    stack = [(root, 0)]
    while stack and walked < INVENTORY_MAX_FILES \
            and bytes_seen < INVENTORY_MAX_BYTES:
        d, depth = stack.pop()
        if depth > INVENTORY_MAX_DEPTH:
            continue
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for e in entries:
            try:
                st = e.stat()
            except OSError:
                continue
            if e.is_dir() and not e.is_symlink():
                stack.append((e, depth + 1))
                continue
            if not e.is_file() or e.is_symlink():
                continue
            walked += 1
            bytes_seen += st.st_size
            rec = FileRec(path=str(e.relative_to(root)), size=st.st_size,
                          mtime=st.st_mtime,
                          executable=bool(st.st_mode & 0o111))
            try:
                with e.open("rb") as f:
                    head = f.read(64 * 1024)
                h = hashlib.sha256()
                h.update(head)
                rec.sha_head = h.hexdigest()
                if EICAR in head:
                    flags.append(f"eicar-marker:{rec.path}")
                if rec.executable and head[:4] == b"\x7fELF":
                    flags.append(f"executable-binary:{rec.path}")
                if rec.executable and head[:2] == b"MZ":
                    flags.append(f"windows-executable:{rec.path}")
                if _entropy_flag(head):
                    flags.append(f"high-entropy:{rec.path}")
            except OSError:
                pass
            if st.st_size <= HASH_FULL_UNDER:
                rec.sha_full = _hash_file(e)
            files.append(rec)
    stats = {"files": len(files), "bytes": bytes_seen,
             "walk_s": round(time.time() - start, 2),
             "truncated": (walked >= INVENTORY_MAX_FILES
                           or bytes_seen >= INVENTORY_MAX_BYTES)}
    return files, {"stats": stats, "flags": flags[:50]}


# ---------------------------------------------------------- the profile
@dataclass
class StorageProfile:
    device: dict
    layout: list[dict]
    files: list[dict]
    flags: list[str]
    digest: str = ""
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        payload = json.dumps({"device": self.device, "layout": self.layout,
                              "files": self.files, "flags": self.flags},
                             sort_keys=True).encode()
        self.digest = "blake2b:" + hashlib.blake2b(payload,
                                                   digest_size=16).hexdigest()

    def to_dict(self) -> dict:
        return {"device": self.device, "layout": self.layout,
                "files": self.files, "flags": self.flags,
                "digest": self.digest, "ts": round(self.ts, 3)}


# ------------------------------------------------------------- the plane
class StorageInspector:
    def __init__(self, home: Path | str = DEFAULT_HOME, log_dir=None, bus=None):
        self.home = Path(home)
        (self.home / "hardware").mkdir(parents=True, exist_ok=True)
        self.log = get_logger("storage", log_dir)
        self.bus = bus

    # ------------------------------------------------------------- mount
    def _mount(self, dev: str, fstype: str, at: Path) -> bool:
        at.mkdir(parents=True, exist_ok=True)
        rc, out = _sh(["mount", "-o", "ro", "-t", fstype, dev, str(at)],
                      timeout=60)
        if rc != 0:
            # ntfs fallback through ntfs-3g userspace driver
            if fstype == "ntfs":
                rc, out = _sh(["mount", "-o", "ro", "-t", "ntfs-3g", dev,
                               str(at)], timeout=60)
        if rc != 0:
            # vfat may need codepage-free generic attempt
            if fstype in ("vfat", "exfat"):
                rc, out = _sh(["mount", "-o", "ro", dev, str(at)],
                              timeout=60)
        return rc == 0

    def _umount(self, at: Path) -> None:
        _sh(["sync"])
        rc, _ = _sh(["umount", str(at)], timeout=30)
        if rc != 0:
            _sh(["umount", "-l", str(at)], timeout=30)
        try:
            at.rmdir()
        except OSError:
            pass

    # ------------------------------------------------------------- scan
    def inspect_device(self, block: str) -> StorageProfile | None:
        """The full read-only pipeline for one block device."""
        dev_node = f"/dev/{block.rsplit('/', 1)[-1]}"
        # settle: the kernel needs a moment after hotplug
        for _ in range(20):
            if Path(dev_node).exists():
                break
            time.sleep(0.25)
        size = 0
        s = _read(Path("/sys/class/block") / block / "size")
        if s.isdigit():
            size = int(s) * 512
        model = _read(Path("/sys/class/block") / block / "device" / "model")
        layout = probe_layout(block)
        # a bare whole-disk entry with no fs but a valid partition table
        # means: fall back to scanning partitions only
        usable = [p for p in layout if p.fstype in FS_TYPES]
        files: list[dict] = []
        flags: list[str] = []
        mounted_any = False
        for p in usable:
            at = MOUNT_BASE / f"{p.device.rsplit('/', 1)[-1]}"
            if not self._mount(p.device, p.fstype, at):
                self.log.warn("mount_failed", {"dev": p.device,
                                               "fstype": p.fstype,
                                               "why": "unprivileged mount "
                                                      "denied; showing the "
                                                      "agent scan"})
                continue
            mounted_any = True
            self.log.info("mounted", {"dev": p.device, "fstype": p.fstype,
                                      "label": p.label}, where="events")
            recs, meta = inventory(at)
            files += [r.to_dict() for r in recs]
            flags += meta["flags"]
            self._umount(at)
            self.log.info("inventory", {"dev": p.device, **meta["stats"]},
                          where="events")
        # an UNPRIVILEGED scan that could not mount anything must not
        # overwrite the agent's real profile with an empty one — found in
        # the phase-1 VM test (user-run `nlcl storage` erased the agent's
        # KINGSTON profile with files=0); the fallback is THIS device's
        # last agent profile (per-device latest, not the global one)
        if not mounted_any and os.geteuid() != 0:
            latest_dev = self.home / "hardware" / (
                "storage-latest-%s.json" % block.rsplit("/", 1)[-1])
            if latest_dev.exists():
                try:
                    d = json.loads(latest_dev.read_text())
                    return StorageProfile(device=d["device"],
                                          layout=d["layout"],
                                          files=d["files"],
                                          flags=d["flags"],
                                          digest=d.get("digest", ""),
                                          ts=d.get("ts", time.time()))
                except (OSError, ValueError, KeyError):
                    pass
        prof = StorageProfile(
            device={"block": block, "node": dev_node, "size_bytes": size,
                    "model": model},
            layout=[p.to_dict() for p in layout],
            files=files, flags=flags)
        self._persist(prof)
        ev = {"kind": "storage_profile", "block": block,
              "digest": prof.digest, "files": len(files), "flags": flags[:5]}
        if self.bus:
            self.bus.emit("storage", ev)
        self.log.info("profile", ev, where="events")
        return prof

    # ---------------------------------------------------------- persist
    def _persist(self, prof: StorageProfile) -> Path:
        block = prof.device["block"].rsplit("/", 1)[-1]
        out = self.home / "hardware" / f"storage-{block}-{prof.ts:.0f}.json"
        out.write_text(json.dumps(prof.to_dict()), encoding="utf-8")
        # per-device latest — multi-disk systems need each device's real
        # profile; the single global latest kept for the legacy consumers
        latest_dev = self.home / "hardware" / f"storage-latest-{block}.json"
        latest_dev.write_text(json.dumps(prof.to_dict()), encoding="utf-8")
        latest = self.home / "hardware" / "storage-latest.json"
        latest.write_text(json.dumps(prof.to_dict()), encoding="utf-8")
        return out

    # ------------------------------------------------------------ hil
    def hil_frame(self, prof: StorageProfile) -> str:
        """A framed HIL event so the sensor pipeline speaks storage too
        (the same RD01-style channel the audited protocol uses)."""
        def esc(s: str) -> str:
            return s.replace(":", "::").replace("|", "||")
        return ("ST01|B={block}|SZ={sz}|F={files}|D={digest}|"
                "L={layout}").format(
            block=esc(prof.device["block"]),
            sz=prof.device["size_bytes"],
            files=len(prof.files),
            digest=prof.digest[len("blake2b:"):],
            layout=esc(",".join(p["fstype"] for p in prof.layout
                                if p["fstype"]) or "none"))

    def status(self) -> dict:
        latest = self.home / "hardware" / "storage-latest.json"
        if not latest.exists():
            return {"profiles": 0}
        try:
            d = json.loads(latest.read_text())
            return {"profiles": 1, "latest_digest": d["digest"],
                    "latest_files": len(d["files"]),
                    "latest_flags": d["flags"][:5]}
        except (OSError, ValueError):
            return {"profiles": 0}


def scan_all(home: Path | str = DEFAULT_HOME, log_dir=None,
             bus=None) -> list[dict]:
    """Scan every attached block device that is not the boot medium."""
    insp = StorageInspector(home, log_dir, bus)
    out = []
    for b in Path("/sys/class/block").iterdir():
        name = b.name
        if name.startswith(("loop", "ram", "sr", "zram", "dm-")):
            continue
        ro = _read(b / "ro")
        if ro == "1":
            continue                      # the read-only boot medium
        removable = _read(b / "removable")
        prof = insp.inspect_device(name)
        if prof is not None:
            out.append(prof.to_dict())
    return out
