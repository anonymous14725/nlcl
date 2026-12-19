#!/usr/bin/env python3
"""NLCL AgentOS ISO builder — the ONE build script used by BOTH:

  * the factory (this repo, non-root: builds staging from a rootfs dir)
  * the OS itself (`nlcl rebuild` — the running system re-builds its own
    next bootable ISO: real self-build, nothing symbolic)

Stages (all real, all logged):
  0. PREFLIGHT   free disk space >= min (the class of the user's original
                 `os error 112` failure — now it can never happen silently)
  1. INITRAMFS   busybox + init script + kernel modules (loop/squashfs/
                 overlay/iso9660 or ext4) packed as a newc cpio archive,
                 written by THIS script (no root needed: uid/gid fixed up)
  2. SQUASHFS    mksquashfs of the rootfs (live mode) — in-OS mode uses
                 the running merged root with virtual fs excluded
  3. BOOT ASSETS  isolinux.cfg (BIOS), grub early-config + grubx64.EFI
                 (built with grub-mkimage when available, else the shipped
                 prebuilt), efi.img (FAT, mtools)
  4. ISO         xorriso: El Torito BIOS (isolinux.bin) + El Torito UEFI
                 (efi.img) + isohybrid MBR/GPT → boots BIOS AND UEFI

Non-root safe everywhere: cpio ownership is written as 0:0 by this script;
mksquashfs runs with -all-root; mtools writes into a file, not a device.

Usage (factory, non-root):
  build_iso.py --staging OUT_DIR --rootfs OS_ROOTFS --tools TOOLS_ROOTFS \
               --kernel VMLINUZ --kver 6.12.x-lts --label NLCL_AGENTOS

Usage (self-build, inside the OS):
  build_iso.py --self --staging /var/lib/nlcl/builds/stage \
               --rootfs / --label NLCL_AGENTOS
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MUSL_LOADER_HINTS = ("/lib/ld-musl-x86_64.so.1",)


# ---------------------------------------------------------------------------
# tool execution: native (in-OS) or musl-loader + rootfs (factory, non-root)
# ---------------------------------------------------------------------------
class Tools:
    def __init__(self, tools_rootfs: Path | None = None, rootfs: Path | None = None):
        self.tools_rootfs = tools_rootfs          # where xorriso/mtools/etc live
        self.rootfs = rootfs                     # the OS rootfs dir
        self.loader: Path | None = None
        if tools_rootfs:
            for hint in MUSL_LOADER_HINTS:
                p = tools_rootfs / hint.lstrip("/")
                if p.exists():
                    self.loader = p
                    break

    def _resolve(self, name: str) -> tuple[list[str], str | None]:
        """Return (argv prefix incl. musl loader + lib path, real path)."""
        for base in (self.tools_rootfs, self.rootfs):
            if base:
                for sub in ("usr/bin", "usr/sbin", "bin", "sbin"):
                    p = base / sub / name
                    if p.exists():
                        if self.loader is not None:
                            libs = ":".join(str(b) for b in (
                                base / "lib", base / "usr/lib",
                                self.rootfs / "lib" if self.rootfs else None,
                                self.rootfs / "usr/lib" if self.rootfs else None
                            ) if b and (Path(b)).is_dir())
                            return ([str(self.loader), "--library-path",
                                     libs], str(p))
                        return [], str(p)
        return [str(self.loader)] if self.loader else [], None

    def run(self, name: str, args: list[str], env_extra: dict | None = None,
            timeout: int = 900) -> subprocess.CompletedProcess:
        prefix, path = self._resolve(name)
        if path is None:
            # fall back to PATH (in-OS everything is native)
            argv = [name] + args
        else:
            argv = prefix + [path] + args
        env = dict(os.environ)
        env.update(env_extra or {})
        return subprocess.run(argv, capture_output=True, timeout=timeout, env=env)


# ---------------------------------------------------------------------------
# newc cpio writer (why: no root, correct 0:0 ownership, dev nodes)
# ---------------------------------------------------------------------------
def cpio_newc(entries: dict[str, dict], out_path: Path) -> None:
    """Write a newc-format cpio archive (the Linux initramfs format).

    entries: path -> {mode:int, type:4|8|10|12|2, data:bytes|None,
                       target:str|None, rdev_major:int, rdev_minor:int}
    (type 2 = S_IFCHR char device, 4 = dir, 8 = regular, 10 = symlink)
    Regular files carry their bytes in `data`; symlinks carry the target
    string as `data` (the cpio convention the kernel unpacker expects).
    """
    buf = bytearray()

    def _hdr(magic_ok: bool, ino: int, mode: int, filesize: int,
             rdevmaj: int, rdevmin: int, namesize: int) -> bytes:
        h = b"070701"
        for f in (ino, mode, 0, 0, 1, 0, filesize, 0, 0,
                  rdevmaj, rdevmin, namesize, 0):
            h += b"%08X" % f
        assert len(h) == 110, len(h)
        return h

    for name, meta in sorted(entries.items()):
        ino = abs(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)) \
            % 0xffffff + 1
        ftype = meta["type"]
        mode = (ftype << 12) | (meta["mode"] & 0o7777)
        if ftype == 10:                       # symlink: target is the data
            data = (meta.get("target") or "").encode()
        else:
            data = meta.get("data") or b""
        filesize = len(data)
        nm = name.encode() + b"\x00"
        namesize = len(nm)
        h = _hdr(True, ino, mode, filesize,
                 meta.get("rdev_major", 0), meta.get("rdev_minor", 0),
                 namesize)
        buf += h + nm + b"\x00" * ((-(110 + namesize)) % 4)
        buf += data + b"\x00" * ((-filesize) % 4)
    # trailer
    nm = b"TRAILER!!!\x00"
    buf += _hdr(True, 0, 0, 0, 0, 0, len(nm)) + nm \
        + b"\x00" * ((-(110 + len(nm))) % 4)
    out_path.write_bytes(bytes(buf))


def add_file_tree(entries: dict, src_root: Path, prefix: str) -> None:
    """Recursively add real files (as regular files with their modes)."""
    for p in sorted(src_root.rglob("*")):
        rel = prefix + "/" + str(p.relative_to(src_root))
        if p.is_symlink():
            entries[rel] = {"type": 10, "mode": 0o777,
                            "target": os.readlink(p), "data": None}
        elif p.is_dir():
            entries[rel] = {"type": 4, "mode": p.stat().st_mode & 0o7777,
                           "data": None}
        elif p.is_file():
            entries[rel] = {"type": 8, "mode": p.stat().st_mode & 0o7777,
                           "data": p.read_bytes()}


def add_file(entries: dict, path: str, data: bytes, mode: int = 0o644):
    entries[path] = {"type": 8, "mode": mode, "data": data}


def add_dir(entries: dict, path: str, mode: int = 0o755):
    entries[path] = {"type": 4, "mode": mode, "data": None}


def add_symlink(entries: dict, path: str, target: str):
    entries[path] = {"type": 10, "mode": 0o777, "target": target,
                    "data": None}


# ---------------------------------------------------------------------------
# init script for the live overlay boot
# ---------------------------------------------------------------------------
INIT_LIVE = r"""#!/bin/busybox sh
# NLCL AgentOS live init — overlay boot (real code, runs in the initramfs)
export PATH=/bin
/bin/busybox --install -s /bin 2>/dev/null
mkdir -p /proc /sys /dev /run/iso /run/ro /run/ro2 /run/rw /run/newroot
mount -t proc none /proc
mount -t sysfs none /sys
mount -t devtmpfs none /dev
echo "NLCL AgentOS: initramfs starting (live overlay boot)"
# kernel modules: filesystems + the full storage chain (AHCI/ATA/virtio
# + SCSI CD: without sr_mod/ahci the CD simply does not exist)
# v11.1: + the USB storage chain — a dd'd isohybrid stick boots the
# same image from bare-metal USB, so xhci/ehci/usb-storage must be in
# the initramfs (audit finding: USB boot was impossible without them)
for m in iso9660 isofs loop squashfs overlay scsi_mod libata ahci ata_piix sr_mod cdrom sd_mod virtio_blk virtio_pci virtio_scsi usb_common usbcore xhci_hcd xhci_pci ehci_hcd ehci_pci uhci_hcd usb_storage uas e1000 e1000e virtio_net; do
  modprobe $m 2>/dev/null
done
# best-effort fallback: THREE blind passes (chains like
# ahci<-libahci<-libata<-scsi_mod need more than two; modprobe above is
# the primary path — this sweep catches anything modprobe misses)
for _pass in 1 2 3 4 5; do
  for ko in $(find /lib/modules -name '*.ko*' | sort); do
    [ -e "$ko" ] && insmod "$ko" 2>/dev/null
  done
done
# find the boot medium: any block device whose fs carries our label.
# USB boot (dd'd isohybrid stick): the xHCI/usb-storage chain needs a
# moment to enumerate — probe patiently (~6s) instead of racing once
find_boot_dev() {
  for d in $(ls /sys/class/block 2>/dev/null | grep -v loop | grep -v ram); do
    for cand in /dev/$d /dev/${d}1 /dev/${d}2 /dev/${d}3; do
      [ -e "$cand" ] || continue
      if blkid -o value -s LABEL $cand 2>/dev/null | grep -q '__LABEL__'; then
        echo $cand; return
      fi
    done
  done
}
DEV=""
_try=0
while [ $_try -lt 12 ]; do
  DEV=$(find_boot_dev)
  [ -n "$DEV" ] && break
  sleep 0.5; _try=$((_try+1))
done
[ -z "$DEV" ] && DEV=/dev/sr0
echo "NLCL AgentOS: boot medium: $DEV"
i=0
while [ $i -lt 20 ]; do
  if mount -t iso9660 -o ro $DEV /run/iso 2>/dev/null; then break; fi
  if mount -t ext4 -o ro $DEV /run/iso 2>/dev/null; then break; fi
  sleep 0.5; i=$((i+1))
done
[ -e /run/iso/rootfs.squashfs ] || { echo "FATAL: rootfs.squashfs not found on $DEV"; exec sh; }
mount -t squashfs -o loop,ro /run/iso/rootfs.squashfs /run/ro
# v11: the toolchain layer (gcc + rust + the kernel build tree) stacks
# under the OS layer — the same layering the in-OS self-build reproduces
if [ -e /run/iso/toolchain.squashfs ]; then
  if mount -t squashfs -o loop,ro /run/iso/toolchain.squashfs /run/ro2; then
    echo "NLCL AgentOS: toolchain layer attached (gcc + rust + kbuild)"
  fi
fi
mount -t tmpfs -o size=__TMPFS__M tmpfs /run/rw
mkdir -p /run/rw/upper /run/rw/work /run/newroot/upper /run/newroot/work
# layer order: the OS layer (ro) is the PRIMARY lower layer; the
# toolchain (ro2) only ADDS what the OS lacks (gcc, rust, kernel tree).
# The previous order (ro2:ro) let the toolchain's stock minirootfs
# shadow OS-critical files (/etc/passwd, /etc/shadow, /etc/hostname) —
# found in QEMU: chronyd saw no chrony user, hostname stayed localhost
# and login could not authenticate. With ro:ro2 the OS wins every
# conflicting path and the toolchain stays purely additive.
if [ -d /run/ro2 ] && [ "$(ls /run/ro2 2>/dev/null | head -1)" ]; then
  mount -t overlay overlay -o lowerdir=/run/ro:/run/ro2,upperdir=/run/rw/upper,workdir=/run/rw/work /run/newroot
else
  mount -t overlay overlay -o lowerdir=/run/ro,upperdir=/run/rw/upper,workdir=/run/rw/work /run/newroot
fi
# keep the boot medium visible in the merged root (self-build reads it)
mkdir -p /run/newroot/run/iso
mkdir -p /run/newroot/dev /run/newroot/proc /run/newroot/sys /run/newroot/run
# bind the boot medium and its squash layers into the merged root so the
# OS can self-build from them without re-finding the device
for _m in /run/iso /run/ro /run/ro2; do
  case "$_m" in
    /run/ro2) [ "$(ls $_m 2>/dev/null | head -1)" ] || continue ;;
    /run/ro|/run/iso) ;;
  esac
  mkdir -p /run/newroot$_m 2>/dev/null
  mount --bind $_m /run/newroot$_m 2>/dev/null
  mount -o remount,ro,bind /run/newroot$_m 2>/dev/null
done
mount --move /proc /run/newroot/proc
mount --move /sys /run/newroot/sys
mount --move /dev /run/newroot/dev
echo "NLCL AgentOS: switching to the merged root"
exec switch_root /run/newroot /sbin/init
"""

INIT_DISK = r"""#!/bin/busybox sh
# NLCL AgentOS disk init — mounts the installed root (ext4)
export PATH=/bin
/bin/busybox --install -s /bin 2>/dev/null
mkdir -p /proc /sys /dev /run/newroot
mount -t proc none /proc
mount -t sysfs none /sys
mount -t devtmpfs none /dev
echo "NLCL AgentOS: initramfs starting (disk boot)"
for m in ext4 virtio_blk virtio_pci ata_piix ahci sd_mod e1000 e1000e virtio_net; do
  modprobe $m 2>/dev/null
done
for _pass in 1 2 3 4 5; do
  for ko in $(find /lib/modules -name '*.ko*' | sort); do
    [ -e "$ko" ] && insmod "$ko" 2>/dev/null
  done
done

# v12: the devtmpfs partition-node quirk fallback. On the measured live
# boot the kernel registers partitions but devtmpfs misses the /dev
# nodes; mknod them from /sys math so root=UUID=... can resolve.
mkpartnodes() {
  for _d in /sys/class/block/sd* /sys/class/block/vd* /sys/class/block/nvme*; do
    [ -d "$_d" ] || continue
    _base=${_d#/sys/class/block/}
    _dev=$(cat $_d/dev 2>/dev/null) || continue
    _maj=${_dev%%:*}; _min=${_dev##*:}
    _n=1
    while [ $_n -le 8 ]; do
      [ -d "$_d/$_base$_n" ] || break
      [ -e "/dev/$_base$_n" ] || mknod /dev/$_base$_n b $_maj $(( _min + _n )) 2>/dev/null
      _n=$(( _n + 1 ))
    done
  done
}
mkpartnodes
ROOT=__ROOTDEV__
i=0
while [ $i -lt 30 ]; do
  if mount -t ext4 -o rw $ROOT /run/newroot 2>/dev/null; then break; fi
  sleep 0.5; i=$((i+1))
done
[ -e /run/newroot/sbin/init ] || { echo "FATAL: root fs not mounted"; exec sh; }
mkdir -p /run/newroot/dev /run/newroot/proc /run/newroot/sys /run/newroot/run
mount --move /proc /run/newroot/proc
mount --move /sys /run/newroot/sys
mount --move /dev /run/newroot/dev
exec switch_root /run/newroot /sbin/init
"""

INIT_FRUGAL = r"""#!/bin/busybox sh
# NLCL AgentOS FRUGAL disk init — the settle auto-installer's fast mode:
# the disk holds rootfs.squashfs (+toolchain.squashfs) as BLOCK files and
# a PERSISTENT overlay directory; this init mounts them the same way the
# live init mounts the CD, so the installed machine behaves exactly like
# the live one — but every write PERSISTS on the disk's own ext4.
export PATH=/bin
/bin/busybox --install -s /bin 2>/dev/null
mkdir -p /proc /sys /dev /run/disk /run/ro /run/ro2 /run/newroot
mount -t proc none /proc
mount -t sysfs none /sys
mount -t devtmpfs none /dev
echo "NLCL AgentOS: initramfs starting (frugal disk boot)"
for m in ext4 loop squashfs overlay virtio_blk virtio_pci ata_piix ahci sd_mod e1000 e1000e virtio_net; do
  modprobe $m 2>/dev/null
done
for _pass in 1 2 3 4 5; do
  for ko in $(find /lib/modules -name '*.ko*' | sort); do
    [ -e "$ko" ] && insmod "$ko" 2>/dev/null
  done
done

# v12: the devtmpfs partition-node quirk fallback. On the measured live
# boot the kernel registers partitions but devtmpfs misses the /dev
# nodes; mknod them from /sys math so root=UUID=... can resolve.
mkpartnodes() {
  for _d in /sys/class/block/sd* /sys/class/block/vd* /sys/class/block/nvme*; do
    [ -d "$_d" ] || continue
    _base=${_d#/sys/class/block/}
    _dev=$(cat $_d/dev 2>/dev/null) || continue
    _maj=${_dev%%:*}; _min=${_dev##*:}
    _n=1
    while [ $_n -le 8 ]; do
      [ -d "$_d/$_base$_n" ] || break
      [ -e "/dev/$_base$_n" ] || mknod /dev/$_base$_n b $_maj $(( _min + _n )) 2>/dev/null
      _n=$(( _n + 1 ))
    done
  done
}
mkpartnodes
ROOT=__ROOTDEV__
# v12: the installed-boot cmdline carries root=UUID=... (extlinux/grub
# write it) — prefer the LIVE cmdline over the baked value so the SAME
# initramfs works on any install (cached copies are reusable)
for _x in $(cat /proc/cmdline 2>/dev/null); do
  case "$_x" in
    root=*) ROOT=${_x#root=} ;;
  esac
done
echo "NLCL AgentOS: frugal root: $ROOT"
i=0
while [ $i -lt 30 ]; do
  if mount -t ext4 -o rw $ROOT /run/disk 2>/dev/null; then break; fi
  sleep 0.5; i=$((i+1))
done
[ -e /run/disk/rootfs.squashfs ] || { echo "FATAL: rootfs.squashfs not found on $ROOT"; exec sh; }
mount -t squashfs -o loop,ro /run/disk/rootfs.squashfs /run/ro
if [ -e /run/disk/toolchain.squashfs ]; then
  if mount -t squashfs -o loop,ro /run/disk/toolchain.squashfs /run/ro2; then
    echo "NLCL AgentOS: toolchain layer attached"
  fi
fi
mkdir -p /run/disk/nlcl-persist/upper /run/disk/nlcl-persist/work
mkdir -p /run/newroot/upper /run/newroot/work
# layer order: OS primary, toolchain additive (ro:ro2 — the QEMU lesson)
if [ -d /run/ro2 ] && [ "$(ls /run/ro2 2>/dev/null | head -1)" ]; then
  mount -t overlay overlay -o lowerdir=/run/ro:/run/ro2,upperdir=/run/disk/nlcl-persist/upper,workdir=/run/disk/nlcl-persist/work /run/newroot
else
  mount -t overlay overlay -o lowerdir=/run/ro,upperdir=/run/disk/nlcl-persist/upper,workdir=/run/disk/nlcl-persist/work /run/newroot
fi
mkdir -p /run/newroot/dev /run/newroot/proc /run/newroot/sys /run/newroot/run
mkdir -p /run/newroot/run/disk
mount --bind /run/disk /run/newroot/run/disk 2>/dev/null
# the medium view: /run/iso in the merged root points at the disk's OS
# files (rootfs.squashfs lives at the disk root), so the in-OS
# self-build finds its layers exactly like on the live medium
mkdir -p /run/newroot/run/iso
mount --bind /run/disk /run/newroot/run/iso 2>/dev/null
mount -o remount,ro,bind /run/newroot/run/iso 2>/dev/null
mount --move /proc /run/newroot/proc
mount --move /sys /run/newroot/sys
mount --move /dev /run/newroot/dev
echo "NLCL AgentOS: switching to the merged persistent root"
exec switch_root /run/newroot /sbin/init
"""


# ---------------------------------------------------------------------------
# the builder
# ---------------------------------------------------------------------------
class IsoBuildError(Exception):
    pass


class IsoBuilder:
    def __init__(self, args):
        self.a = args
        self.staging = Path(args.staging)
        self.rootfs = Path(args.rootfs)
        self.tools = Tools(Path(args.tools_rootfs) if args.tools_rootfs else None,
                           self.rootfs if not args.self else None)
        self.label = args.label
        self.kver = args.kver
        self.log = print
        self.t0 = time.time()

    # ------------------------------------------------------------- preflight
    def preflight(self) -> None:
        # measure the filesystem the STAGING DIRECTORY actually lives on
        # (shutil.disk_usage resolves the mount via the path itself —
        # using Path.anchor here measured the ROOT fs and produced the
        # exact misleading "disk full" error class this preflight exists
        # to prevent; found by the in-VM self-build test)
        self.staging.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(str(self.staging)).free
        need = getattr(self.a, "min_free_mb", 1500) * 1024 * 1024
        if free < need:
            raise IsoBuildError(
                f"not enough disk space: {free // (1<<20)} MiB free, "
                f"{need // (1<<20)} MiB required — free space first "
                f"(os error 112 class). Refusing to build.")
        self.log(f"[preflight] free={free // (1<<20)} MiB OK")

    # ------------------------------------------------------------- modules
    def collect_modules(self, names: list[str]) -> dict:
        """Find kernel modules (+ deps) in rootfs/lib/modules/<kver>."""
        entries: dict[str, dict] = {}
        base = self.rootfs / "lib" / "modules"
        mods_dir = base / self.kver if self.kver else None
        if mods_dir is None or not mods_dir.is_dir():
            if base.is_dir():
                for d in base.iterdir():
                    mods_dir = d
                    break
        if mods_dir is None or not mods_dir.is_dir():
            return entries
        # v12: ONE rglob pass builds a name->path index; the previous
        # per-name rglob was O(names x files) and measured MINUTES when
        # the in-OS settle build ran it on the emulated CPU (found in
        # the live test). Same result, ~30x faster.
        wanted = {n + ".ko" for n in names}
        wanted |= {n + ".ko.gz" for n in names}
        index: dict[str, Path] = {}
        for p in mods_dir.rglob("*"):
            if p.is_file():
                index.setdefault(p.name, p)
        found: list[Path] = [index[n] for n in wanted if n in index]
        # include module deps (modprobe dep file)
        dep = mods_dir / "modules.dep"
        deps_of: dict[str, list[str]] = {}
        if dep.exists():
            for line in dep.read_text().splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                deps_of.setdefault(k.strip().split("/")[-1],
                                    [x.split("/")[-1] for x in v.split()])
        seen: set[str] = set()
        stack = [p.name for p in found]
        all_files: list[Path] = []
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            p = index.get(n)
            if p is not None:
                all_files.append(p)
                for d in deps_of.get(n, []):
                    if d not in seen:
                        stack.append(d)
        for p in all_files:
            rel = "lib/modules/" + p.relative_to(mods_dir.parent).as_posix()
            data = p.read_bytes()
            if rel.endswith(".gz"):
                # busybox insmod cannot read gzip'd modules (kmod-less
                # initramfs) — decompress at build time, found in QEMU
                import gzip as _gz
                data = _gz.decompress(data)
                rel = rel[:-3]
            # the kernel unpacker does NOT create intermediate dirs:
            # every ancestor must exist as a dir entry, or the file is
            # silently skipped (found in QEMU: /lib/modules was empty)
            parts = rel.split("/")
            for i in range(1, len(parts)):
                anc = "/".join(parts[:i])
                if anc not in entries:
                    entries[anc] = {"type": 4, "mode": 0o755, "data": None}
            entries[rel] = {"type": 8, "mode": 0o644, "data": data}
        # busybox modprobe resolves dependency chains from modules.dep —
        # the ONLY reliable way to load ahci<-libahci<-libata<-scsi_mod in
        # order (found in QEMU: blind insmod passes left the chain broken).
        # The .ko files were decompressed above, so the .dep/.alias/.symbols
        # text is rewritten to match the new (uncompressed) paths.
        kdir = mods_dir.name
        for meta_name in ("modules.dep", "modules.alias", "modules.symbols"):
            mp = mods_dir / meta_name
            if mp.exists():
                text = mp.read_text().replace(".ko.gz:", ".ko:") \
                                     .replace(".ko.gz ", ".ko ") \
                                     .replace(".ko.gz", ".ko")
                entries[f"lib/modules/{kdir}/{meta_name}"] = {
                    "type": 8, "mode": 0o644, "data": text.encode()}
        self.log(f"[initramfs] modules included: {len(all_files)}")
        return entries

    # ------------------------------------------------------------ initramfs
    def build_initramfs(self, mode: str = "live", root_dev: str = "",
                        tmpfs_mb: int = 768) -> Path:
        bb = None
        for sub in ("bin/busybox.static", "usr/bin/busybox.static",
                    "usr/bin/busybox", "usr/sbin/busybox", "bin/busybox"):
            p = self.rootfs / sub
            if p.exists():
                bb = p
                break
        if bb is None and self.a.tools_rootfs:
            p = Path(self.a.tools_rootfs) / "bin/busybox.static"
            if p.exists():
                bb = p
        if bb is None:
            raise IsoBuildError("busybox not found in rootfs — install "
                                "busybox-static")
        entries: dict[str, dict] = {}
        add_dir(entries, "proc"); add_dir(entries, "sys")
        add_dir(entries, "dev"); add_dir(entries, "run")
        add_dir(entries, "bin"); add_dir(entries, "lib")
        add_dir(entries, "lib/modules")
        entries["dev/console"] = {"type": 2, "mode": 0o600, "data": None,
                                  "rdev_major": 5, "rdev_minor": 1}
        entries["dev/null"] = {"type": 2, "mode": 0o666, "data": None,
                               "rdev_major": 1, "rdev_minor": 3}
        entries["dev/tty"] = {"type": 2, "mode": 0o666, "data": None,
                              "rdev_major": 5, "rdev_minor": 0}
        # busybox + its applet symlinks (sh first: the interpreter of init)
        entries["bin/busybox"] = {"type": 8, "mode": 0o755,
                                  "data": bb.read_bytes()}
        r = None
        if bb.name == "busybox":
            # applet list: try NATIVE exec first (busybox-static runs on
            # any host and in-OS), then the musl-loader trick (dynamic
            # busybox in a factory rootfs), then the static list below.
            try:
                r = subprocess.run([str(bb), "--list-full"],
                                  capture_output=True, timeout=30)
            except OSError:
                r = None
            if r is None or r.returncode != 0 or not r.stdout.strip():
                r = self.tools.run("busybox", ["--list-full"])
        applets: list[str] = []
        if r is not None and r.returncode == 0 and r.stdout.strip():
            applets = [ln.strip() for ln in r.stdout.decode().splitlines()
                       if ln.strip()]
        else:
            # static fallback list (everything the init scripts + rescue
            # shell need; kept explicit because a busybox whose applet
            # list cannot be read would otherwise produce a crippled
            # initramfs: found in QEMU, where `sort`/`find` missing broke
            # the module sweep)
            applets = ["bin/sh", "bin/mount", "bin/umount", "bin/mkdir",
                       "bin/switch_root", "bin/modprobe", "bin/insmod",
                       "bin/rmmod", "bin/ls", "bin/grep", "bin/cat",
                       "bin/echo", "bin/sleep", "bin/blkid", "sbin/blkid",
                       "bin/cp", "bin/rm", "bin/rmdir", "bin/findfs",
                       "bin/test", "bin/[", "bin/cut", "bin/head",
                       "bin/tail", "bin/xargs", "sbin/mdev", "bin/ln",
                       "bin/readlink", "bin/basename", "bin/dirname",
                       "sbin/hwclock", "bin/date", "bin/dd", "bin/sync",
                       "bin/touch", "bin/chmod", "bin/chown", "bin/mv",
                       "usr/bin/find", "usr/bin/sort", "usr/bin/awk",
                       "usr/bin/wc", "usr/bin/env", "usr/bin/expr",
                       "usr/bin/mktemp", "usr/bin/stat", "usr/bin/seq",
                       "usr/bin/tr", "usr/bin/tee", "usr/bin/vi",
                       "usr/bin/printf", "usr/bin/id", "usr/bin/setsid",
                       "usr/bin/which", "usr/bin/ps", "usr/bin/kill",
                       "usr/bin/pwd", "usr/bin/realpath", "usr/bin/lsmod",
                       "sbin/losetup", "sbin/poweroff", "sbin/reboot",
                       "sbin/fdisk", "sbin/mkfs.ext4", "sbin/fsck.ext4",
                       "sbin/swapon", "sbin/swapoff", "bin/true",
                       "bin/false", "bin/uname"]
        for a in applets:
            if "/" in a:
                d, n = a.rsplit("/", 1)
                depth = a.count("/")
                # ../<depth>/bin/busybox resolves to /bin/busybox from any
                # applet directory (bin/, sbin/, usr/bin/, usr/sbin/)
                target = "../" * depth + "bin/busybox"
                entries[a] = {"type": 10, "mode": 0o777,
                              "target": target, "data": None}
                entries.setdefault(d, {"type": 4, "mode": 0o755, "data": None})
        if mode == "live":
            script = INIT_LIVE.replace("__LABEL__", self.label).replace(
                "__TMPFS__", str(tmpfs_mb))
            mods = ["iso9660", "isofs", "loop", "squashfs", "overlay",
                    "scsi_mod", "libata", "ahci", "ata_piix", "sr_mod",
                    "cdrom", "sd_mod", "ext4", "virtio_blk", "virtio_pci",
                    "virtio_scsi", "e1000", "e1000e", "virtio_net",
                    # v11.1: the USB storage chain so the dd'd stick can
                    # BE the boot medium (xhci/ehci/uhci + mass storage)
                    "xhci-hcd", "xhci-pci", "ehci-hcd", "ehci-pci",
                    "uhci-hcd", "usb-storage", "uas"]
        elif mode == "frugal":
            script = INIT_FRUGAL.replace("__ROOTDEV__", root_dev)
            mods = ["ext4", "loop", "squashfs", "overlay",
                    "virtio_blk", "virtio_pci", "ata_piix", "ahci",
                    "sd_mod", "e1000", "e1000e", "virtio_net",
                    "xhci-hcd", "xhci-pci", "ehci-hcd", "ehci-pci",
                    "uhci-hcd", "usb-storage", "uas"]
        else:
            script = INIT_DISK.replace("__ROOTDEV__", root_dev)
            mods = ["ext4", "virtio_blk", "virtio_pci", "ata_piix", "ahci",
                    "sd_mod", "e1000", "e1000e", "virtio_net",
                    # v11.1: a disk-installed system may itself live on USB
                    "xhci-hcd", "xhci-pci", "ehci-hcd", "ehci-pci",
                    "uhci-hcd", "usb-storage", "uas"]
        entries["init"] = {"type": 8, "mode": 0o755, "data": script.encode()}
        entries.update(self.collect_modules(mods))
        out = self.staging / f"initramfs-{mode}.cpio"
        cpio_newc(entries, out)
        self.log(f"[initramfs] {out.name}: {out.stat().st_size // 1024} KiB "
                 f"({len(entries)} entries)")
        return out

    # -------------------------------------------------------------- squashfs
    def build_squashfs(self) -> Path:
        out = self.staging / "rootfs.squashfs"
        if out.exists():
            out.unlink()
        if self.a.self:
            # self-build: squash the RUNNING merged root (virtual fs out,
            # toolchain-layer paths re-attached verbatim from the ISO —
            # they are read-only layers, re-squashing them would only copy
            # bytes the next boot re-reads from the same file)
            src = "/"
            argv = [src, str(out), "-noappend", "-all-root",
                    "-no-progress", "-comp", "gzip",
                    "-Xcompression-level", "3", "-wildcards", "-e",
                    "proc", "sys", "dev", "run", "tmp", "mnt", "media",
                    "var/tmp", "var/lib/nlcl/builds", "boot/efi",
                    "root/.cache", "home/*/.cache",
                    "usr/src", "usr/lib/rustlib", "usr/lib/gcc",
                    "usr/libexec/gcc",
                    "usr/bin/gcc", "usr/bin/g++", "usr/bin/cc",
                    "usr/bin/c++", "usr/bin/rustc", "usr/bin/cargo",
                    "usr/bin/rust-*"]
        else:
            argv = [str(self.rootfs), str(out), "-noappend", "-all-root",
                    "-no-progress", "-comp", "gzip",
                    "-Xcompression-level", "3"]
        r = self.tools.run("mksquashfs", argv, timeout=3600)
        if r.returncode != 0 or not out.exists():
            raise IsoBuildError("mksquashfs failed: " +
                                r.stderr.decode()[-400:])
        self.log(f"[squashfs] rootfs.squashfs: "
                 f"{out.stat().st_size // (1<<20)} MiB")
        return out

    # ------------------------------------------------------- toolchain layer
    def build_toolchain_squashfs(self) -> Path | None:
        """v11: the second, read-only layer — the compiler plane (gcc,
        rust, the kernel build tree).  Factory mode squashes the tool
        rootfs; self-build mode reuses the layer the running system
        booted from (no re-compression, byte-identical)."""
        out = self.staging / "toolchain.squashfs"
        if out.exists():
            out.unlink()
        if self.a.self:
            src = Path("/run/iso/toolchain.squashfs")
            if not src.exists():
                self.log("[toolchain] no toolchain layer on the boot "
                         "medium — self-built ISO will be core-only")
                return None
            shutil.copy2(src, out)
            self.log(f"[toolchain] layer re-attached from the boot medium "
                     f"({out.stat().st_size // (1<<20)} MiB)")
            return out
        tc_root = Path(self.a.toolchain_rootfs) \
            if self.a.toolchain_rootfs else None
        if tc_root is None:
            return None
        if not (tc_root / "usr/bin/gcc").exists() \
                and not (tc_root / "usr/bin/rustc").exists():
            raise IsoBuildError(
                f"toolchain rootfs has no gcc/rustc: {tc_root}")
        excludes = ["usr/bin/qemu*", "usr/share/qemu", "usr/bin/qemu-img",
                    "var/cache", "root", "home", "tmp", "proc", "sys",
                    "dev", "run", "etc/ssl/private",
                    # the toolchain layer must stay PURELY ADDITIVE: no
                    # system state of its own, or it shadows the OS layer
                    # (found in QEMU: toolchain /etc/passwd hid the OS
                    # users). /etc and /var come from the OS layer only.
                    "etc", "var"]
        argv = [str(tc_root), str(out), "-noappend", "-all-root",
                "-no-progress", "-comp", "gzip",
                "-Xcompression-level", "3", "-wildcards", "-e", *excludes]
        r = self.tools.run("mksquashfs", argv, timeout=3600)
        if r.returncode != 0 or not out.exists():
            raise IsoBuildError("toolchain mksquashfs failed: " +
                                r.stderr.decode()[-400:])
        self.log(f"[toolchain] toolchain.squashfs: "
                 f"{out.stat().st_size // (1<<20)} MiB")
        return out

    # ------------------------------------------------------------- bootfiles
    def build_boot_assets(self, initramfs: Path, kernel: Path) -> None:
        boot = self.staging / "boot"
        iso_dir = self.staging / "iso"
        (iso_dir / "boot" / "isolinux").mkdir(parents=True, exist_ok=True)
        (iso_dir / "boot" / "grub").mkdir(parents=True, exist_ok=True)
        # kernel + initramfs into the ISO tree
        shutil.copy2(kernel, iso_dir / "boot" / "vmlinuz-lts")
        shutil.copy2(initramfs, iso_dir / "boot" / "initramfs-nlcl")
        # v12: the PREBUILT frugal initramfs — the settle auto-installer
        # copies THIS onto the target instead of building one in-OS
        # (the in-OS build measured minutes on emulated CPUs; the frugal
        # init reads root= from the boot cmdline, so one artifact serves
        # every install)
        frugal = self.staging / "initramfs-frugal.cpio"
        if not frugal.exists():
            frugal = self.build_initramfs("frugal", root_dev="UUID=auto")
        shutil.copy2(frugal,
                     iso_dir / "boot" / "initramfs-nlcl-frugal")
        # rootfs.squashfs from staging
        shutil.move(str(self.staging / "rootfs.squashfs"),
                    str(iso_dir / "rootfs.squashfs"))
        # toolchain.squashfs (v11: the second layer, when built)
        tc = self.staging / "toolchain.squashfs"
        if tc.exists():
            shutil.move(str(tc), str(iso_dir / "toolchain.squashfs"))
            self.log("[boot] toolchain.squashfs staged onto the ISO")
        # ---- isolinux (BIOS)
        sysl_src = None
        for base in (self.rootfs, Path(self.a.tools_rootfs)
                     if self.a.tools_rootfs else None):
            if base:
                p = base / "usr/share/syslinux"
                if (p / "isolinux.bin").exists() and (p / "ldlinux.c32").exists():
                    sysl_src = p
                    break
        if sysl_src is None:
            raise IsoBuildError("syslinux files not found (install syslinux)")
        shutil.copy2(sysl_src / "isolinux.bin",
                    iso_dir / "boot" / "isolinux" / "isolinux.bin")
        shutil.copy2(sysl_src / "isohdpfx.bin",
                    iso_dir / "boot" / "isolinux" / "isohdpfx.bin")
        # ldlinux.c32 is REQUIRED by isolinux 6.x — without it the boot
        # silently dies before printing anything (found in QEMU testing)
        ldlinux = sysl_src / "ldlinux.c32"
        if ldlinux.exists():
            shutil.copy2(ldlinux,
                         iso_dir / "boot" / "isolinux" / "ldlinux.c32")
        else:
            raise IsoBuildError("ldlinux.c32 not found in syslinux files")
        (iso_dir / "boot" / "isolinux" / "isolinux.cfg").write_text(
            f"""SERIAL 0 115200
DEFAULT nlcl
PROMPT 0
TIMEOUT 40
LABEL nlcl
  SAY NLCL AgentOS — booting (isolinux/BIOS)...
  KERNEL /boot/vmlinuz-lts
  APPEND initrd=/boot/initramfs-nlcl console=tty0 console=ttyS0,115200 quiet
""")
        # ---- grub (UEFI): early config embedded in grubx64.efi
        early = f"""search --no-floppy --set=root --label {self.label}
set timeout=3
set default=0
menuentry 'NLCL AgentOS (UEFI)' --class nlcl {{
  linux /boot/vmlinuz-lts console=tty0 console=ttyS0,115200 quiet
  initrd /boot/initramfs-nlcl
}}
menuentry 'NLCL AgentOS (UEFI, verbose)' --class nlcl {{
  linux /boot/vmlinuz-lts console=tty0 console=ttyS0,115200
  initrd /boot/initramfs-nlcl
}}
"""
        (iso_dir / "boot" / "grub" / "grub.cfg").write_text(early)
        efi_img = self.build_efi_image(early)
        shutil.copy2(efi_img, iso_dir / "boot" / "efi.img")
        self.log("[boot] isolinux.cfg + grub.cfg + efi.img written")

    def build_efi_image(self, early_cfg: str) -> Path:
        """Build grubx64.EFI (grub-mkimage when possible) and pack a FAT
        efi.img with mtools — no root, no loop device."""
        efi_out = self.staging / "grubx64.efi"
        made = False
        # try grub-mkimage from the rootfs/tools
        for base in (self.rootfs, Path(self.a.tools_rootfs)
                     if self.a.tools_rootfs else None):
            if not base:
                continue
            mk = None
            for sub in ("usr/bin/grub-mkimage", "usr/sbin/grub-mkimage"):
                if (base / sub).exists():
                    mk = base / sub
                    break
            moddir = base / "usr/lib/grub/x86_64-efi"
            if mk and (moddir / "linux.mod").exists():
                cfg_path = self.staging / "early.cfg"
                cfg_path.write_text(early_cfg)
                to = self.tools
                r = to.run("grub-mkimage",
                           ["-O", "x86_64-efi", "-o", str(efi_out),
                            "-p", "(cd0)/boot/grub", "-c", str(cfg_path),
                            "-d", str(moddir),
                            "memdisk", "configfile", "linux", "normal",
                            "echo", "search", "search_label", "iso9660",
                            "fat", "ext2", "part_gpt", "part_msdos",
                            "all_video", "boot", "test", "sleep", "minicmd"],
                           timeout=120)
                if r.returncode == 0 and efi_out.exists():
                    made = True
                    self.log("[boot] grubx64.efi built via grub-mkimage")
                    break
        if not made:
            pre = self.rootfs / "usr/share/nlcl/efi/grubx64.efi"
            if pre.exists():
                shutil.copy2(pre, efi_out)
                made = True
                self.log("[boot] using shipped prebuilt grubx64.efi")
        if not made:
            raise IsoBuildError("no grubx64.efi available: install grub-efi")
        # FAT image via mtools (size the file first — mformat on an empty
        # file cannot guess the geometry; 4 MiB is ample for BOOTX64.EFI)
        img = self.staging / "efi.img"
        if img.exists():
            img.unlink()
        with img.open("wb") as f:
            f.truncate(4 * 1024 * 1024)
        to = self.tools
        r = to.run("mformat", ["-i", str(img), "-N", "0x4e4c434c",
                               "-v", "NLCL_EFI", "::"])
        if r.returncode != 0:
            raise IsoBuildError("mformat failed: " + r.stderr.decode()[-200:])
        r = to.run("mmd", ["-i", str(img), "::/EFI", "::/EFI/BOOT"])
        r = to.run("mcopy", ["-i", str(img), str(efi_out),
                             "::/EFI/BOOT/BOOTX64.EFI"])
        if r.returncode != 0:
            raise IsoBuildError("mcopy BOOTX64.EFI failed: "
                                + r.stderr.decode()[-200:])
        cfg = self.staging / "grub-early.cfg"
        cfg.write_text(early_cfg)
        r = to.run("mcopy", ["-i", str(img), str(cfg),
                             "::/EFI/BOOT/grub.cfg"])
        return img

    # ------------------------------------------------------------------- iso
    def build_iso(self, out_path: Path) -> Path:
        iso_dir = self.staging / "iso"
        isohybrid = iso_dir / "boot" / "isolinux" / "isohdpfx.bin"
        argv = ["-as", "mkisofs",
                "-isohybrid-mbr", str(isohybrid),
                "-c", "boot/isolinux/boot.cat",
                "-b", "boot/isolinux/isolinux.bin",
                "-no-emul-boot", "-boot-load-size", "4", "-boot-info-table",
                "-eltorito-alt-boot",
                "-e", "boot/efi.img", "-no-emul-boot",
                "-isohybrid-gpt-basdat",
                "-V", self.label,
                "-quiet",
                "-o", str(out_path), str(iso_dir)]
        r = self.tools.run("xorriso", argv, timeout=1800)
        if r.returncode != 0 or not out_path.exists():
            raise IsoBuildError("xorriso failed: " +
                                (r.stderr or r.stdout).decode()[-500:])
        size = out_path.stat().st_size
        digest = hashlib.blake2b(out_path.read_bytes()[:64 * 1024 * 1024],
                                 digest_size=32).hexdigest()
        self.log(f"[iso] {out_path.name}: {size // (1<<20)} MiB")
        return out_path

    # ---------------------------------------------------------------- build
    def build(self) -> Path:
        self.staging.mkdir(parents=True, exist_ok=True)
        self.preflight()
        kernel = Path(self.a.kernel) if self.a.kernel else None
        if kernel is None:
            for cand in (self.rootfs / "boot/vmlinuz-lts",
                         Path("/boot/vmlinuz-lts")):
                if cand.exists():
                    kernel = cand
                    break
        if kernel is None or not kernel.exists():
            raise IsoBuildError("kernel image not found (vmlinuz-lts)")
        initramfs = self.build_initramfs("live")
        self.build_toolchain_squashfs()
        self.build_squashfs()
        self.build_boot_assets(initramfs, kernel)
        out = Path(self.a.out) if self.a.out else \
            self.staging / f"{self.label}.iso"
        iso = self.build_iso(out)
        manifest = {
            "label": self.label, "iso": str(iso),
            "size_bytes": iso.stat().st_size,
            "kernel": str(kernel), "kver": self.kver,
            "built_by": "self" if self.a.self else "factory",
            "layers": ["rootfs.squashfs"]
            + (["toolchain.squashfs"]
               if (self.staging / "iso" / "toolchain.squashfs").exists()
               else []),
            "wall_seconds": round(time.time() - self.t0, 1),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                      time.gmtime()),
        }
        (self.staging / f"{iso.stem}.manifest.json").write_text(
            json.dumps(manifest, indent=2))
        return iso

    def build_disk_initramfs_only(self) -> Path:
        """--disk-init mode: just the ext4 disk-boot initramfs (used by
        nlcl-install when it installs the running system to a disk).
        v12: --frugal-init builds the FRUGAL one (squashfs + persistent
        overlay on ext4) used by the settle auto-installer."""
        self.staging.mkdir(parents=True, exist_ok=True)
        self.preflight()
        mode = "frugal" if getattr(self.a, "frugal_init", False) else "disk"
        out = self.build_initramfs(mode, root_dev=self.a.root_dev or
                                   "UUID=NLCL_ROOT")
        if self.a.out:
            dst = Path(self.a.out)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, dst)
            out = dst
        self.log(f"[{mode}-initramfs] {out}")
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    ap.add_argument("--rootfs", default="/")
    ap.add_argument("--tools-rootfs", default=None)
    ap.add_argument("--toolchain-rootfs", default=None,
                    help="second read-only layer: gcc + rust + kernel build "
                         "tree (v11 toolchain plane; becomes "
                         "toolchain.squashfs on the ISO)")
    ap.add_argument("--kernel", default=None)
    ap.add_argument("--kver", default=None)
    ap.add_argument("--label", default="NLCL_AGENTOS")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self", action="store_true",
                    help="build from the RUNNING root (in-OS self-build)")
    ap.add_argument("--disk-init", action="store_true",
                    help="only build the ext4 disk-boot initramfs")
    ap.add_argument("--frugal-init", action="store_true",
                    help="--disk-init variant: the FRUGAL initramfs "
                         "(squashfs + persistent overlay on ext4) — the "
                         "settle auto-installer's fast install mode")
    ap.add_argument("--root-dev", default=None,
                    help="root device for --disk-init (e.g. UUID=...)")
    ap.add_argument("--min-free-mb", type=int, default=1500)
    a = ap.parse_args()
    b = IsoBuilder(a)
    try:
        if a.disk_init:
            p = b.build_disk_initramfs_only()
            print(json.dumps({"ok": True, "initramfs": str(p)}))
            return 0
        iso = b.build()
        print(json.dumps({"ok": True, "iso": str(iso),
                          "size_mb": iso.stat().st_size // (1 << 20)},
                         indent=2))
        return 0
    except IsoBuildError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
