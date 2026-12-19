"""Persistent state for the LIVE system (v11 — limitation removal #4).

v10's honest limitation: live-mode writes lived in tmpfs, so logs and
learned state survived only on an installed system or attached storage.
v11 removes it with a real state plane:

  * DISCOVER   at boot, every block device is checked for a partition
               labelled NLCL_STATE (ext4)
  * PROVISION  when none exists, the OS claims ONE blank, writable,
               unpartitioned disk (>= 64 MB, not the boot medium, no
               partition table at all) and creates it: sfdisk one
               Linux partition + mkfs.ext4 -L NLCL_STATE.  Disks with
               ANY existing partition or filesystem are NEVER touched —
               the OS prefers losing persistence over eating data, and
               says so in the log when it skips a candidate.
  * RESTORE    the state partition is mounted and its snapshot is copied
               back over /var/lib/nlcl, /var/log/nlcl and /etc/nlcl
               BEFORE the daemon starts (boot service), with a
               generation marker so a fresh OS never adopts a stale
               incompatible snapshot
  * SYNC       a background thread in agentd continuously mirrors the
               live directories to the state partition (incremental:
               size+mtime compare, deletions honoured, atomic writes),
               plus a full flush at shutdown; the boot counter, brain
               weights, admitted synthesized modules, research ledger,
               audit keys, account store and structured logs all persist
               across live reboots

Everything is plain filesystem work on a real partition — the same
commands an operator would type, run by the OS itself.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .logs import get_logger

STATE_LABEL = "NLCL_STATE"
MOUNT = Path("/run/nlcl-state")
SYNC_SET = ["/var/lib/nlcl", "/var/log/nlcl", "/etc/nlcl"]
MARKER = "generation.txt"
GENERATION = "11.0"
MIN_STATE_MB = 64


def _sh(argv: list[str], timeout: int = 120) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def _read(p: Path, limit: int = 512) -> str:
    try:
        return p.read_text()[:limit].strip()
    except OSError:
        return ""


# ------------------------------------------------------------- discovery
def mounted_device() -> str | None:
    """The source device when the state mount is ALREADY up — e.g. root's
    agentd provisioned+mounted it at boot. Unprivileged CLIs (`nlcl state`
    run as the desktop user) cannot blkid/mount, but /proc/mounts is
    world-readable, so they can still report the truth. Found in the
    phase-1 VM test: the user-run CLI said 'no device' while the agent
    had the volume mounted."""
    try:
        for ln in Path("/proc/mounts").read_text().splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[1] == str(MOUNT) \
                    and parts[2] == "ext4":
                return parts[0]
    except OSError:
        pass
    return None


def find_state_partition() -> str | None:
    """The device path of the NLCL_STATE partition, or None."""
    for b in sorted(Path("/sys/class/block").iterdir()):
        name = b.name
        if name.startswith(("loop", "ram", "zram", "dm-", "sr")):
            continue
        parts = [name] + [p.name for p in b.iterdir()
                          if p.name.startswith(name) and p.is_dir()]
        for cand in parts:
            dev = f"/dev/{cand}"
            if not Path(dev).exists():
                continue
            # busybox blkid (the live OS) has no `-o value`: it prints the
            # whole device line, so the old `out.strip() == STATE_LABEL`
            # NEVER matched on Alpine — the persistence volume was found
            # only when it was blank (provision path). Match on the
            # LABEL=\"...\" token instead; util-linux output matches too.
            rc, out = _sh(["blkid", dev], timeout=15)
            if rc == 0 and f'LABEL="{STATE_LABEL}"' in out:
                return dev
    return None


def _is_blank_disk(name: str) -> bool:
    """TRUE only when a disk has NO partition table entries at all.

    v12 CONFLICT RULE (found in the live settle test): the state plane
    may NOT auto-claim a big FIXED blank disk — that disk is the settle
    plane's installation target (the user's core requirement: the OS
    installs itself onto the first blank disk).  Auto-provisioning is
    reserved for removable volumes (the original flash-drive purpose)
    or disks smaller than the settle minimum (8 GiB by default).  On an
    installed machine persistence is unnecessary (the root filesystem
    IS persistent), and an explicitly-labelled NLCL_STATE volume is
    still honoured by find_state_partition() regardless of size."""
    b = Path("/sys/class/block") / name
    if _read(b / "ro") == "1":
        return False
    size = _read(b / "size")
    if not size.isdigit():
        return False
    size_bytes = int(size) * 512
    if size_bytes < MIN_STATE_MB * 1024 * 1024:
        return False
    removable = _read(b / "removable") == "1"
    if not removable and size_bytes >= 8 * (1 << 30):
        return False                 # settle's territory, not ours
    has_parts = any(p.name.startswith(name) and p.is_dir()
                    for p in b.iterdir())
    if has_parts:
        return False
    # even without kernel partitions, an ISO-hybrid disk can carry a
    # partition table in its MBR — check with sfdisk --dump, refuse when
    # any usable entry exists
    dev = f"/dev/{name}"
    if not Path(dev).exists():
        return False
    rc, out = _sh(["sfdisk", "--dump", dev], timeout=30)
    if rc == 0:
        for ln in out.splitlines():
            ln = ln.strip()
            if ln.startswith("/dev") and not ln.startswith(("start", "Units")):
                return False            # a real entry exists: not blank
    # final safety: blkid sees no signature
    rc, out = _sh(["blkid", dev], timeout=15)
    if rc == 0 and out.strip():
        return False
    return True


def provision_state_partition() -> str | None:
    """Claim ONE blank disk for persistence. Refuses anything with data."""
    for b in sorted(Path("/sys/class/block").iterdir()):
        name = b.name
        if name.startswith(("loop", "ram", "zram", "dm-", "sr")):
            continue
        if not _is_blank_disk(name):
            continue
        dev = f"/dev/{name}"
        rc, out = _sh(["sh", "-c", f"echo ',,' | sfdisk --no-reread {dev}"],
                      timeout=120)
        if rc != 0:
            continue
        # ask the kernel to re-read the table (best effort, several ways)
        for _ in range(20):
            part = f"{dev}1" if name[-1].isdigit() else f"{dev}1"
            part = f"/dev/{name}1"
            if Path(part).exists():
                break
            _sh(["blockdev", "--rereadpt", dev], timeout=30)
            _sh(["mdev", "-s"], timeout=30)
            time.sleep(0.5)
        part = f"/dev/{name}1"
        if not Path(part).exists():
            continue
        rc, out = _sh(["mkfs.ext4", "-q", "-L", STATE_LABEL, part],
                      timeout=180)
        if rc == 0:
            return part
    return None


# ------------------------------------------------------------- the plane
class StatePlane:
    def __init__(self, log_dir=None):
        self.log = get_logger("state", log_dir)
        self.device: str | None = None
        self.mounted = False
        self.last_sync = 0.0
        self.dirty = True
        self.sync_errors = 0

    # ------------------------------------------------------------- mount
    def mount(self) -> bool:
        if self.mounted and MOUNT.is_mount():
            return True
        up = mounted_device()
        if up:
            # already mounted by the root daemon — adopt it (unprivileged
            # callers get here instead of failing on blkid/mount)
            self.device, self.mounted = up, True
            return True
        dev = find_state_partition()
        if dev is None:
            dev = provision_state_partition()
            if dev is not None:
                self.log.info("provisioned", {"device": dev}, where="events")
            else:
                self.log.warn("no_state_device",
                              {"note": "no blank disk / labelled partition "
                                       "found; live state stays in RAM "
                                       "(install to disk for persistence)"},
                              where="events")
                return False
        MOUNT.mkdir(parents=True, exist_ok=True)
        rc, out = _sh(["mount", "-t", "ext4", dev, str(MOUNT)], timeout=60)
        if rc != 0:
            self.log.warn("mount_failed", {"device": dev, "error": out[-200:]})
            return False
        self.device = dev
        self.mounted = True
        self.log.info("mounted", {"device": dev}, where="events")
        return True

    # ------------------------------------------------------------ restore
    def restore(self) -> dict:
        """Boot path: copy the snapshot back into the live system."""
        if not self.mount and not self.mounted:
            return {"restored": False, "why": "no state device"}
        marker = MOUNT / MARKER
        gen = _read(marker)
        if gen != GENERATION:
            self.log.warn("generation_mismatch",
                          {"snapshot_gen": gen or "none",
                           "system_gen": GENERATION},
                          where="events")
            if gen:
                return {"restored": False,
                        "why": f"snapshot generation {gen} != {GENERATION}"}
        n = 0
        for src in SYNC_SET:
            s = MOUNT / src.strip("/")
            if not s.is_dir():
                continue
            d = Path(src)
            d.parent.mkdir(parents=True, exist_ok=True)
            _tree_copy(s, d)
            n += _count(d)
        self.log.info("restored", {"files": n}, where="events")
        return {"restored": True, "files": n, "device": self.device}

    # --------------------------------------------------------------- sync
    def mark_dirty(self) -> None:
        self.dirty = True

    def sync_now(self) -> dict:
        t0 = time.time()
        if not self.mounted and not self.mount():
            return {"ok": False, "why": "no state device"}
        (MOUNT / MARKER).write_text(GENERATION)
        stats = {"copied": 0, "removed": 0, "scanned": 0, "bytes": 0}
        for src in SYNC_SET:
            s = Path(src)
            if not s.is_dir():
                continue
            # map the absolute source path onto the volume: /var/lib/nlcl
            # -> MOUNT/var/lib/nlcl. (s is a PosixPath: the old
            # `MOUNT / s.strip("/")` died with AttributeError on every
            # sync since v11.0 — silently, inside the mirror thread.
            # Found live in the phase-1 VM test.)
            rel = Path(*s.parts[1:]) if s.is_absolute() else s
            d = MOUNT / rel
            d.mkdir(parents=True, exist_ok=True)
            _tree_sync(s, d, stats)
        n0 = self.sync_errors
        _prune(MOUNT / "var", stats)
        self.last_sync = time.time()
        self.dirty = False
        card = {"ok": self.sync_errors == n0, "wall_s": round(time.time() - t0, 2),
                **stats, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())}
        self.log.info("sync", card, where="events")
        return card

    def sync_loop(self, interval: float = 45.0, stop=None) -> None:
        """Background thread body used by the daemon."""
        while not (stop and stop.is_set()):
            if self.dirty or time.time() - self.last_sync > interval:
                try:
                    self.sync_now()
                except Exception:                      # noqa: BLE001
                    self.sync_errors += 1
            time.sleep(2.0)

    def status(self) -> dict:
        up = mounted_device()
        if up and not self.device:
            self.device = up
        return {"device": self.device or "none",
                "mounted": bool((self.mounted and MOUNT.is_mount()) or up),
                "generation": GENERATION,
                "last_sync_ago_s": round(time.time() - self.last_sync, 1)
                if self.last_sync else None,
                "dirty": self.dirty}


# ------------------------------------------------------------- fs helpers
def _tree_sync(src: Path, dst: Path, stats: dict) -> None:
    try:
        dst.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    src_names = set()
    try:
        for e in os.scandir(src):
            src_names.add(e.name)
            s = Path(e.path)
            d = dst / e.name
            stats["scanned"] += 1
            if e.is_dir(follow_symlinks=False):
                _tree_sync(s, d, stats)
                continue
            if e.is_symlink():
                try:
                    if d.is_symlink() or d.exists():
                        d.unlink()
                    d.symlink_to(os.readlink(s))
                except OSError:
                    pass
                continue
            if not e.is_file():
                continue
            st = e.stat()
            need = True
            try:
                if d.is_file():
                    dt = d.stat()
                    need = (dt.st_size != st.st_size
                            or abs(dt.st_mtime - st.st_mtime) > 1.0)
            except OSError:
                pass
            if need:
                try:
                    tmp = d.with_suffix(d.suffix + ".part")
                    shutil.copy2(s, tmp)
                    os.replace(tmp, d)
                    stats["copied"] += 1
                    stats["bytes"] += st.st_size
                except OSError:
                    pass
    except OSError:
        pass
    # deletions: files that vanished from src disappear from the snapshot
    try:
        for e in os.scandir(dst):
            if e.name not in src_names:
                p = Path(e.path)
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                stats["removed"] += 1
    except OSError:
        pass


def _prune(base: Path, stats: dict) -> None:
    """Never prune the state root itself; deletions are handled in sync."""
    return


def _tree_copy(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _count(p: Path) -> int:
    n = 0
    for _ in p.rglob("*"):
        n += 1
    return n


# ------------------------------------------------------------- CLI entry
def boot_restore(log_dir=None, wait_s: float = 0.0) -> dict:
    """The nlcl-state boot service body.

    wait_s > 0 keeps retrying the mount until the state device shows up or
    the window closes: at boot, USB/xHCI enumeration can take several
    seconds LONGER than the openrc 'modules' service needs to load the
    drivers, so a single probe races and loses (found in the phase-2 VM
    test: second boot, stick present, "no state device" — nothing ever
    mounted it again). The boot service passes --wait 12.
    """
    plane = StatePlane(log_dir)
    t0 = time.time()
    while True:
        if plane.mount():
            return plane.restore()
        if wait_s <= 0 or time.time() - t0 >= wait_s:
            return {"restored": False, "why": "no state device"}
        time.sleep(1.0)


def flush(log_dir=None) -> dict:
    """Shutdown path: one last full sync."""
    plane = StatePlane(log_dir)
    if plane.mounted or plane.mount():
        return plane.sync_now()
    return {"ok": False, "why": "no state device"}
