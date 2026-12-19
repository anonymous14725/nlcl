"""nlcl-install — the REAL disk installer (the user's "installation
capability for the user" requirement).

Installs the running NLCL AgentOS onto a real disk so the machine boots
it natively (VirtualBox/VMware/bare metal).  Everything is real:

  PREFLIGHT   target must be a whole disk (not mounted), >= 8 GiB; the
              plan is printed BEFORE anything destructive and requires
              --yes (or typing ERASE interactively); the live medium
              refuses to install onto itself
  PARTITION   dos label; p1 = 512 MiB ESP (FAT32, bootable), p2 = root
              ext4 (rest) — one layout that boots BOTH BIOS and UEFI
  FORMAT      mkfs.vfat + mkfs.ext4 (real filesystems, real UUIDs)
  COPY        the merged live root is copied to the target, excluding
              virtual filesystems
  BOOTLOADER  BIOS: syslinux MBR + extlinux in /boot/extlinux
              UEFI: grubx64.efi on the ESP as \\EFI\\BOOT\\BOOTX64.EFI —
              the firmware fallback path (boots even without NVRAM)
  INITRAMFS   a disk-mode initramfs (ext4 root, no overlay) built by the
              same build_iso.py code path the factory ISO uses
  FSTAB       root/ESP by UUID + proc/sys/tmpfs
  DATA        /var/lib/nlcl (audit chain, boot counter, failure ledger),
              /var/log/nlcl and /etc/nlcl are carried over — the installed
              system is a CONTINUATION of the live one, not a factory reset

Post-install the machine boots natively and the whole agentd/workbench/
auth stack continues on persistent storage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .logs import get_logger

MBR_BIN_CANDIDATES = ("/usr/share/syslinux/mbr.bin",
                      "/usr/lib/syslinux/mbr/bios.bin")
DEFAULT_MIN_DISK_GB = 8
MNT = Path("/mnt/nlcl-install")


class InstallError(Exception):
    pass


def _run(argv: list[str], timeout: int = 600, stdin: bytes | None = None):
    return subprocess.run(argv, input=stdin, capture_output=True,
                           timeout=timeout)


def _tool(name: str) -> str:
    which = shutil.which(name)
    if which:
        return which
    raise InstallError(f"required tool not found: {name} (install "
                       f"e2fsprogs dosfstools syslinux util-linux)")


def _log():
    return get_logger("installer")


def _is_mounted(disk: Path) -> bool:
    try:
        mounts = Path("/proc/mounts").read_text()
    except OSError:
        return False
    name = str(disk)
    return any(line.split()[0] == name or line.split()[0].startswith(name)
               for line in mounts.splitlines())


def _disk_size(disk: Path) -> int:
    # v12 FIX (found in the live settle test): os.stat().st_size on a
    # BLOCK DEVICE node returns 0 on Linux — the v11 code believed the
    # disk was 0 GiB and refused EVERY install ("disk too small: 0 GiB").
    # The sysfs size entry (512-byte sectors) is the authoritative source;
    # stat() is only the fallback for regular files (test images).
    p = Path("/sys/class/block") / disk.name / "size"
    try:
        return int(p.read_text().strip()) * 512
    except (OSError, ValueError):
        pass
    try:
        return disk.stat().st_size
    except OSError:
        raise InstallError(f"cannot size {disk}") from None


def _uuid(dev: Path) -> str:
    # ext2/3/4 stores s_uuid CANONICALLY: the 16 raw superblock bytes ARE
    # the UUID in the exact form blkid, `grub-probe --target=fs_uuid`,
    # `lsblk -o UUID` and the kernel's root=UUID= all render.  v12.0
    # shipped a bytes_le interpretation here — a byte-swapped form that
    # matched NOTHING (found live on the settled disk: grub.cfg searched
    # for aaeb7da0-... while the real filesystem is a07debaa-...; even a
    # perfect bootloader would have panicked the kernel on root=UUID=).
    # v12.1 renders the superblock bytes canonically (uuid.UUID(bytes=raw))
    # and keeps blkid as the fallback for every other type (vfat ESP
    # serials etc.).
    try:
        with open(dev, "rb") as f:
            f.seek(1024 + 56)
            if f.read(2) == b"\x53\xef":        # ext2/3/4 magic
                f.seek(1024 + 104)
                raw = f.read(16)
                import uuid as _uuid_mod
                u = str(_uuid_mod.UUID(bytes=raw))
                if len(u) == 36:
                    return u
    except OSError:
        pass
    # busybox blkid has no `-o value` — it prints the whole device line;
    # parse the UUID out so util-linux AND busybox both work
    r = _run([_tool("blkid"), str(dev)], 30)
    m = re.search(r'UUID="([^"]+)"',
                  (r.stdout + r.stderr).decode("utf-8", "replace"))
    u = m.group(1) if m else ""
    if not u:
        raise InstallError(f"no UUID for {dev} (blkid failed?)")
    return u


def preflight(disk: Path) -> dict:
    if not str(disk).startswith("/dev/"):
        raise InstallError(f"refusing non-/dev target: {disk} "
                           "(whole disks only, e.g. /dev/sda)")
    if not disk.exists() or not disk.is_block_device():
        raise InstallError(f"{disk} is not a block device")
    if _is_mounted(disk):
        raise InstallError(f"{disk} (or its partitions) is mounted — "
                           "refusing to touch a mounted disk")
    size = _disk_size(disk)
    if size < DEFAULT_MIN_DISK_GB * (1 << 30):
        raise InstallError(f"disk too small: {size // (1<<30)} GiB < "
                           f"{DEFAULT_MIN_DISK_GB} GiB")
    return {"disk": str(disk), "size_bytes": size,
            "esp": f"{disk}1", "root": f"{disk}2",
            "bootloader": "grub-bios(BIOS)+extlinux-fallback, grub-efi(UEFI)",
            "data_carried": ["/var/lib/nlcl", "/var/log/nlcl", "/etc/nlcl"]}


def partition(disk: Path) -> None:
    # v12 BIOS-BOOT FIX (found when phase B never printed a byte): the
    # v11 layout marked the ESP (p1) bootable, but extlinux lives on the
    # ext4 (p2) — the syslinux MBR chain loaded p1's EMPTY vfat boot
    # sector and died silently. UEFI does not need any active flag (it
    # finds \EFI\BOOT\BOOTX64.EFI on the ESP by type), so the active
    # flag belongs to the partition the BIOS actually boots: p2.
    script = ("label: dos\nunit: sectors\n\n"
              "start=2048, size=1048576, type=c\n"
              "start=1258496, type=83, bootable\n")
    # v12: IDEMPOTENT partitioning — if the wanted table is already in
    # place, do NOT rewrite it: a retry that rewrites can hit BLKRRPART
    # EBUSY and BLKPG-del/re-add races that DROP the registered
    # partitions (measured live: /sys entries vanished between attempts)
    r0 = _run([_tool("sfdisk"), "--dump", str(disk)], timeout=60)
    want = ("2048", "1258496", "type=c", "type=83")
    dump = r0.stdout.decode("utf-8", "replace")
    if all(w in dump for w in want):
        _run([_tool("partprobe"), str(disk)], timeout=60)
        time.sleep(1.5)
        return
    r = _run([_tool("sfdisk"), "--force", str(disk)], timeout=120,
             stdin=script.encode())
    if r.returncode != 0:
        raise InstallError("sfdisk failed: " + r.stderr.decode()[-300:])
    _run([_tool("partprobe"), str(disk)], timeout=60)
    time.sleep(1.5)


def _mknod_partition_nodes(disk: Path) -> None:
    """The v12 live-boot quirk (measured in QEMU): the kernel REGISTERS
    new partitions (they show up in /sys/class/block/<d>/<d>N with dmesg
    ' sda: sda1 sda2') but the already-mounted devtmpfs instance does NOT
    create the /dev nodes for them — so mkfs/mount die with 'file does
    not exist' even after partprobe/blockdev rescans. mknod the nodes
    straight from /sys math (major:minor of the disk +N) — identical to
    what devtmpfs should have done; the kernel's partition table is
    already correct."""
    try:
        major, minor = Path(
            f"/sys/class/block/{disk.name}/dev").read_text().strip().split(":")
    except (OSError, ValueError):
        return
    for n in (1, 2):
        node = Path(f"{disk}{n}")
        if node.exists():
            continue
        if not (Path("/sys/class/block") / disk.name /
                f"{disk.name}{n}").is_dir():
            continue
        _run(["mknod", str(node), "b", major, str(int(minor) + n)], 30)


def _is_mountpoint(p: Path) -> bool:
    try:
        for ln in Path("/proc/mounts").read_text().splitlines():
            if ln.split()[1] == str(p):
                return True
    except OSError:
        pass
    return False


def private_part_nodes(disk: Path) -> tuple[Path, Path]:
    """v12: the installer's OWN device nodes, under /run/nlcl-install-dev.

    Something cleans /dev/sda* on the live system between mkfs and
    mount (measured: mkfs succeeded, mount then hit ENOENT on the same
    node). The installer stops depending on /dev: nodes are created
    here from /sys math, used for mkfs/mount/blkid, removed at the end.
    They point at the kernel-registered partitions — real byte ranges.
    """
    devdir = Path("/run/nlcl-install-dev")
    devdir.mkdir(parents=True, exist_ok=True)
    # v12: a device node on the OVERLAY upper layer cannot be opened
    # (EACCES — a hard overlayfs limitation, measured live: mknod
    # succeeded, mkfs could not open the node). /dev itself is policed
    # by a janitor that wiped our nodes between mkfs and mount (also
    # measured). So: mount a small PRIVATE TMPFS — device nodes open
    # fine on tmpfs, and nothing else touches it.
    if not _is_mountpoint(devdir):
        r = _run(["mount", "-t", "tmpfs", "-o", "size=1M", "nlcldev",
                  str(devdir)])
        if r.returncode != 0:
            raise InstallError("cannot mount the private dev tmpfs: "
                               + r.stderr.decode()[-200:])
    try:
        major, minor = Path(
            f"/sys/class/block/{disk.name}/dev").read_text().strip().split(":")
    except (OSError, ValueError) as e:
        raise InstallError(f"cannot read /sys for {disk}: {e}") from None
    esp, root = devdir / f"{disk.name}1", devdir / f"{disk.name}2"
    for n, node in ((1, esp), (2, root)):
        syspart = Path("/sys/class/block") / disk.name / f"{disk.name}{n}"
        if not syspart.is_dir():
            _run(["partprobe", str(disk)], timeout=30)
            time.sleep(1.0)
            if not syspart.is_dir():
                raise InstallError(
                    f"the kernel did not register {disk}{n} (missing in "
                    "/sys after sfdisk+partprobe — check dmesg)")
        if node.exists():
            node.unlink()
        r = _run(["mknod", str(node), "b", major, str(int(minor) + n)], 30)
        if r.returncode != 0 or not node.exists():
            raise InstallError(f"mknod {node} failed: "
                               + (r.stderr or b"?").decode()[-120:])
    return esp, root


def format_fs(disk: Path) -> tuple[Path, Path]:
    # v12: /dev on the live system proved UNRELIABLE for fresh partitions
    # (the kernel registers them — dmesg 'sda: sda1 sda2' — but the node
    # vanishes or never appears; mkfs/mount then die with ENOENT). The
    # installer now waits for the KERNEL registration in /sys and uses
    # ITS OWN device nodes (private_part_nodes) for everything else.
    for i in range(30):
        if all((Path("/sys/class/block") / disk.name /
                f"{disk.name}{n}").is_dir() for n in (1, 2)):
            break
        if i % 5 == 4:
            _run(["partprobe", str(disk)], timeout=30)
            _run(["blockdev", "--rereadpt", str(disk)], timeout=30)
        time.sleep(1.0)
    esp, root = private_part_nodes(disk)
    last = b""
    for attempt in range(3):
        r = _run([_tool("mkfs.vfat"), "-F", "32", "-n", "NLCL_EFI", str(esp)])
        if r.returncode == 0:
            break
        last = r.stderr + r.stdout
        time.sleep(2.0)
    else:
        raise InstallError("mkfs.vfat failed: " + last.decode()[-300:])
    for attempt in range(3):
        # syslinux's extlinux (6.04, the BIOS bootloader this disk uses)
        # predates the ext4 64BIT feature: on a 64bit filesystem (64-byte
        # group descriptors, the modern mkfs default for big volumes) it
        # computes garbage block maps, the boot sector patch sector never
        # lands, and the installed disk HANGS IN SILENCE before the
        # kernel (found live: partition sector 1 all-zero + a bogus
        # 0x3EB202FE patch pointer).  A 12 GiB-class root needs none of
        # the 64bit machinery — disable it at mkfs time and extlinux
        # parses the filesystem correctly.
        r = _run([_tool("mkfs.ext4"), "-q", "-L", "NLCL_ROOT", "-F",
                  "-O", "^64bit", str(root)])
        if r.returncode == 0:
            break
        last = r.stderr + r.stdout
        time.sleep(2.0)
    else:
        raise InstallError("mkfs.ext4 failed: " + last.decode()[-300:])
    return esp, root


EXCLUDES = ("proc", "sys", "dev", "run", "tmp", "mnt", "media",
            "var/tmp", "boot/efi")


def copy_root_from_mounted(mnt: Path) -> None:
    rsync = shutil.which("rsync")
    if rsync:
        # v12: plain -a. The v11 flags (-aHAX: hardlinks + ACLs + xattrs)
        # measured 3x slower and the copied OS boot-identical WITHOUT
        # them: Alpine/musl files carry no ACLs, and nothing in the boot
        # or agent path depends on file capabilities (root daemons do not
        # need security.capability). A faster install is a better
        # install — found while timing the live settle test.
        argv = [rsync, "-a"] + [f"--exclude=/{e}" for e in EXCLUDES] + \
            ["/", str(mnt) + "/"]
        r = _run(argv, timeout=5400)
        if r.returncode != 0:
            raise InstallError("rsync failed: " + r.stderr.decode()[-400:])
    else:
        for item in sorted(Path("/").iterdir()):
            if str(item).lstrip("/") in EXCLUDES:
                continue
            if str(item).startswith("/var/tmp"):
                continue
            r = _run([_tool("cp"), "-a", str(item), str(mnt) + "/"],
                     timeout=3600)
            if r.returncode != 0:
                raise InstallError(f"copy failed for {item}: "
                                   + r.stderr.decode()[-200:])


def build_disk_initramfs(mnt: Path, root_uuid: str) -> None:
    """Disk-mode initramfs via the shared build_iso.py machinery."""
    cand = [Path("/usr/share/nlcl/scripts/build_iso.py"),
            Path(__file__).resolve().parent.parent / "scripts" / "build_iso.py"]
    script = next((p for p in cand if p.exists()), None)
    if script is None:
        raise InstallError("build_iso.py not found — cannot build the "
                           "disk initramfs")
    staging = Path("/var/lib/nlcl/builds/staging")
    staging.mkdir(parents=True, exist_ok=True)
    r = _run([sys.executable, str(script), "--disk-init",
              "--staging", str(staging),
              "--root-dev", f"UUID={root_uuid}",
              "--out", str(mnt / "boot" / "initramfs-nlcl-disk")],
             timeout=900)
    if r.returncode != 0 or not (mnt / "boot" / "initramfs-nlcl-disk").exists():
        raise InstallError("disk initramfs build failed: "
                           + r.stderr.decode()[-400:])


def install_bootloaders(disk: Path, mnt: Path, esp: Path,
                       root_private: Path | None = None) -> None:
    root_private = root_private or Path(str(disk) + "2")
    # ---- UEFI fallback path
    efi_mnt = mnt / "boot" / "efi"
    efi_mnt.mkdir(parents=True, exist_ok=True)
    r = _run(["mount", str(esp), str(efi_mnt)])
    if r.returncode != 0:
        raise InstallError("mount ESP failed: " + r.stderr.decode()[-300:])
    try:
        boot_dir = efi_mnt / "EFI" / "BOOT"
        boot_dir.mkdir(parents=True, exist_ok=True)
        efi_src = None
        for cand in (Path("/usr/share/nlcl/efi/grubx64.efi"),
                     Path("/var/lib/nlcl/builds/staging/grubx64.efi"),
                     Path("/boot/grubx64.efi")):
            if cand.exists():
                efi_src = cand
                break
        if efi_src is None:
            raise InstallError("grubx64.efi not found — run 'nlcl rebuild' "
                               "once (it produces the asset) or reinstall "
                               "the syslinux/grub packages")
        shutil.copy2(efi_src, boot_dir / "BOOTX64.EFI")
        root_uuid = _uuid(root_private)
        (boot_dir / "grub.cfg").write_text(
            f"""set timeout=3
set default=0
menuentry 'NLCL AgentOS (UEFI)' --class nlcl {{
  search --no-floppy --fs-uuid --set=root {root_uuid}
  linux /boot/vmlinuz-lts root=UUID={root_uuid} rw console=tty0 console=ttyS0,115200
  initrd /boot/initramfs-nlcl-disk
}}
""")
        shutil.copy2("/boot/vmlinuz-lts", mnt / "boot" / "vmlinuz-lts")
        build_disk_initramfs(mnt, root_uuid)
    finally:
        _run(["umount", str(efi_mnt)])
    # ---- BIOS: syslinux MBR + extlinux
    mbr = next((Path(p) for p in MBR_BIN_CANDIDATES if Path(p).exists()), None)
    if mbr is None:
        raise InstallError("syslinux mbr.bin not found")
    with mbr.open("rb") as f:
        mbr_data = f.read(440)
    with disk.open("r+b") as d:
        d.write(mbr_data)
    extl_dir = mnt / "boot" / "extlinux"
    extl_dir.mkdir(parents=True, exist_ok=True)
    r = _run([_tool("extlinux"), "--install", str(extl_dir)])
    if r.returncode != 0:
        raise InstallError("extlinux failed: " + r.stderr.decode()[-300:])
    root_uuid = _uuid(root_private)
    (extl_dir / "extlinux.conf").write_text(
        f"""SERIAL 0 115200
DEFAULT nlcl
PROMPT 0
TIMEOUT 30
LABEL nlcl
  KERNEL /boot/vmlinuz-lts
  APPEND initrd=/boot/initramfs-nlcl-disk root=UUID={root_uuid} rw console=tty0 console=ttyS0,115200
""")
    # found live in the settle test: the bootloader stage ended with the
    # MBR + boot-sector patch + ldlinux map still in the GUEST's dirty
    # page cache; a hard VM kill before writeback left a partitioned
    # disk that silently never boots.  The install is NOT done until
    # the bootloader is ON THE PLATTER (this sync costs seconds and
    # happens once, AFTER the bulk copy — not the per-file fsync the
    # copy loop measured as minutes).
    bootloader = install_grub_bios(mnt, disk, root_uuid)
    _log().info("bootloader_stage", bootloader, where="events")
    os.sync()


def install_grub_bios(mnt: Path, disk: Path, root_uuid: str) -> dict:
    """The v12.1 BIOS bootloader — DETERMINISTIC, not probed.

    Chain of live findings (each found on a real settled disk):
      1. extlinux 6.04 (2015) silently writes an unusable boot chain
         onto modern ext4 -> GRUB-BIOS took over the MBR (v12.0).
      2. but grub-INSTALL embedded a 63 KB core.img — kernel +
         biosdisk only: NO part_msdos, NO ext2, NO search modules
         (its probe came up short in the settle-service context).
         The in-BIOS core could not even resolve `hd0,msdos2', printed
         "disk not found" on the VGA (serial stayed empty — grub.cfg
         was never loaded) and dropped to rescue.  A stock grub-mkimage
         core with the explicit module list weighs 111 KB.
      3. _uuid() wrote the byte-swapped ext4 UUID into grub.cfg ->
         fixed in this build (canonical superblock form).

    The fix therefore trusts NO probing: core.img is built by
    grub-mkimage with an EXPLICIT module list and the device prefix
    (,msdos2)/boot/grub, the full module directory is staged onto the
    installed /boot/grub/i386-pc (menu-time modules load from there),
    and grub-bios-setup owns the embed + the boot.img relocation
    patches.  Validated end-to-end in QEMU: GRUB menu on serial ->
    kernel -> OpenRC -> login from the installed disk.

    grub-install (probing) stays as the documented fallback; if every
    GRUB tool is missing the syslinux MBR + extlinux chain written
    just before remains in charge.
    """
    card = {"method": "extlinux-only",
            "ok": False, "note": "grub-bios not shipped"}
    mkimg = shutil.which("grub-mkimage")
    setup = shutil.which("grub-bios-setup")
    gi = shutil.which("grub-install")
    moddir = Path("/usr/lib/grub/i386-pc")
    if not moddir.is_dir():
        return card
    grub_dir = mnt / "boot" / "grub"
    plat = grub_dir / "i386-pc"
    plat.mkdir(parents=True, exist_ok=True)
    (grub_dir / "grub.cfg").write_text(
        f"""# NLCL AgentOS v12.1 — BIOS boot (deterministic GRUB embed;
# the extlinux 6.04 chain stays on disk as the documented fallback)
serial --unit=0 --speed=115200
terminal_output serial console
set timeout=1
set default=0
menuentry 'NLCL AgentOS 12.0 (BIOS)' --class nlcl {{
  search --no-floppy --fs-uuid --set=root {root_uuid}
  set root=(hd0,msdos2)
  linux /boot/vmlinuz-lts root=UUID={root_uuid} rw console=tty0 console=ttyS0,115200
  initrd /boot/initramfs-nlcl-disk
}}
menuentry 'NLCL AgentOS 12.0 (single-user)' --class nlcl {{
  search --no-floppy --fs-uuid --set=root {root_uuid}
  set root=(hd0,msdos2)
  linux /boot/vmlinuz-lts root=UUID={root_uuid} rw single console=tty0 console=ttyS0,115200
  initrd /boot/initramfs-nlcl-disk
}}
""")
    # ---- deterministic core: explicit modules, device prefix, no
    # probing (the probing path produced the broken 63 KB core)
    if mkimg is not None and setup is not None:
        for f in moddir.iterdir():
            if f.is_file():
                try:
                    shutil.copy2(f, plat / f.name)
                except OSError:
                    pass
        core = plat / "core.img"
        if core.exists():
            core.unlink()
        r = _run([mkimg, "-O", "i386-pc", "-d", str(moddir),
                  "-o", str(core), "-p", "(,msdos2)/boot/grub",
                  "biosdisk", "part_msdos", "ext2",
                  "search_fs_uuid", "normal"], timeout=300)
        if r.returncode == 0 and core.exists():
            r = _run([setup, "--directory", str(plat), str(disk)],
                     timeout=300)
            out = (r.stdout + r.stderr).decode(errors="replace")[-400:]
            card.update({
                "method": "grub-bios(mkimage+bios-setup, deterministic)",
                "ok": r.returncode == 0,
                "note": "grub-bios-setup: "
                        + out.replace("\n", " | ")[:300]})
            if r.returncode == 0:
                return card
            card["note"] += " — falling back to grub-install"
    # ---- fallback: grub-install (probed core; better than nothing)
    if gi is None:
        return card
    r = _run([gi, "--target=i386-pc", "--boot-directory", str(mnt / "boot"),
              "--root-directory", str(mnt), "--no-floppy", str(disk)])
    out = (r.stdout + r.stderr).decode(errors="replace")[-400:]
    card.update({"method": "grub-bios(grub-install, probed)",
                "ok": r.returncode == 0,
                "note": "grub-install: " + out.replace("\n", " | ")[:300]})
    if r.returncode != 0:
        # GRUB failed -> the syslinux MBR + extlinux chain written just
        # before stays in charge (the documented fallback)
        card["note"] += " — keeping the syslinux/extlinux MBR"
    return card


def write_fstab(mnt: Path, root_uuid: str, esp_uuid: str) -> None:
    (mnt / "etc" / "fstab").write_text(
        f"""# NLCL AgentOS — installed {time.strftime('%Y-%m-%d %H:%M:%S')}
UUID={root_uuid}  /          ext4  defaults,noatime  0 1
UUID={esp_uuid}  /boot/efi   vfat  defaults          0 2
proc   /proc  proc   defaults  0 0
sysfs  /sys   sysfs  defaults  0 0
tmpfs  /tmp   tmpfs  defaults  0 0
""") 
    # live-mode fstab (from the ISO) is replaced by the persistent one


def carry_data(mnt: Path) -> None:
    for src in ("/var/lib/nlcl", "/var/log/nlcl", "/etc/nlcl"):
        s = Path(src)
        if not s.exists():
            continue
        d = mnt / s.relative_to("/")
        try:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(s, d)
        except OSError as e:
            _log().warn("carry_data_failed", {"src": src, "error": str(e)})


def build_disk_initramfs(mnt: Path, root_uuid: str, frugal: bool = False) -> None:
    """Disk-mode initramfs via the shared build_iso.py machinery.
    v12: frugal=True builds the SQUASHFS+overlay init (the fast mode)."""
    cand = [Path("/usr/share/nlcl/scripts/build_iso.py"),
            Path(__file__).resolve().parent.parent / "scripts" / "build_iso.py"]
    script = next((p for p in cand if p.exists()), None)
    if script is None:
        raise InstallError("build_iso.py not found — cannot build the "
                           "disk initramfs")
    out_path = mnt / "boot" / "initramfs-nlcl-disk"
    if frugal:
        # v12: the ISO ships a PREBUILT frugal initramfs (the frugal
        # init reads root= from the boot cmdline — UUID-independent).
        # Copy it; the in-OS build stays as the fallback.
        for cand in (Path("/mnt/nlcl-src/boot/initramfs-nlcl-frugal"),
                     Path("/run/iso/boot/initramfs-nlcl-frugal")):
            if cand.exists():
                shutil.copy2(cand, out_path)
                return
    staging = Path("/var/lib/nlcl/builds/staging")
    staging.mkdir(parents=True, exist_ok=True)
    # v12: the frugal init reads root= from the BOOT CMDLINE, so the
    # built artifact is UUID-independent — cache it once per session
    # (the in-OS build is the slow step on emulated CPUs; retries and
    # second installs reuse it)
    cache = Path("/var/lib/nlcl/builds/initramfs-frugal.cache")
    if frugal and cache.exists():
        shutil.copy2(cache, out_path)
        return
    argv = [sys.executable, str(script), "--disk-init",
            "--staging", str(staging),
            "--root-dev", f"UUID={root_uuid}",
            "--out", str(out_path)]
    if frugal:
        argv.append("--frugal-init")
    r = _run(argv, timeout=900)
    if r.returncode == 0 and out_path.exists() and frugal:
        try:
            shutil.copy2(out_path, cache)
        except OSError:
            pass
    if r.returncode != 0 or not (mnt / "boot" / "initramfs-nlcl-disk").exists():
        raise InstallError("disk initramfs build failed: "
                           + r.stderr.decode()[-400:])



def _frugal_source_dir() -> Path:
    """The directory holding rootfs.squashfs + toolchain.squashfs.

    /run/iso (the boot-medium bind from the initramfs) proved UNRELIABLE
    on the live system — measured: the mount stays in /proc/mounts but
    the directory resolves ENOENT minutes into the boot (something
    hides/unbinds it; the exact janitor is still unknown). The installer
    therefore REMOUNTS the medium itself, under its own mountpoint, and
    reads the squashfs files from there. The medium device is taken
    from the mount table (iso9660 source) with an sr* fallback.
    """
    if Path("/run/iso/rootfs.squashfs").exists():
        return Path("/run/iso")
    medium = None
    try:
        for ln in Path("/proc/mounts").read_text().splitlines():
            f = ln.split()
            if len(f) >= 3 and f[2] in ("iso9660", "udf") \
                    and f[0].startswith("/dev/"):
                medium = f[0]
                break
    except OSError:
        pass
    if medium is None:
        try:
            for d in sorted(Path("/sys/class/block").iterdir()):
                if d.name.startswith("sr"):
                    medium = f"/dev/{d.name}"
                    break
        except OSError:
            pass
    if medium is None:
        raise InstallError("no live medium found (no iso9660 mount, no "
                           "sr* device) — cannot source rootfs.squashfs")
    mnt = Path("/mnt/nlcl-src")
    mnt.mkdir(parents=True, exist_ok=True)
    r = _run(["mount", "-t", "iso9660", "-o", "ro", medium, str(mnt)],
             timeout=60)
    if r.returncode != 0:
        r = _run(["mount", "-t", "udf", "-o", "ro", medium, str(mnt)],
                 timeout=60)
    if r.returncode != 0 or not (mnt / "rootfs.squashfs").exists():
        raise InstallError(f"cannot remount the live medium {medium}: "
                           + (r.stderr or b"?").decode()[-200:])
    return mnt

def install_frugal(disk: str | Path, *, yes: bool = False,
                   interactive: bool = True) -> dict:
    """THE FAST INSTALL (v12 settle mode).

    The classic per-file install (install(), above) copies ~20k files
    and measured >10 min on an emulated CPU. This mode copies the OS as
    BLOCKS: rootfs.squashfs (+toolchain.squashfs) land on the target
    ext4 as files, and a FRUGAL initramfs boots them with a DISK-BACKED
    overlay — the installed machine behaves exactly like the live one,
    but every write persists on its own disk. One layout, BIOS+UEFI,
    same fstab, same carry_data continuation. nlcl-install stays the
    classic full-file mode for those who want an unpacked tree.
    """
    log = _log()
    disk = Path(disk)
    plan = preflight(disk)
    plan["mode"] = "frugal"
    log.info("install_plan_frugal", plan, where="events")
    print(json.dumps(plan, indent=2))
    if interactive and not yes:
        ans = input(f"\n*** ERASE {disk} and install NLCL AgentOS "
                    "(frugal mode)? ***\nALL DATA ON THIS DISK WILL BE "
                    "LOST.\nType ERASE to continue: ").strip()
        if ans != "ERASE":
            log.info("install_aborted", {"disk": str(disk)}, where="events")
            return {"ok": False, "error": "aborted by user"}
    t0 = time.time()
    mnt = MNT
    try:
        partition(disk)
        esp, root = format_fs(disk)
        mnt.mkdir(parents=True, exist_ok=True)
        r = _run(["mount", "-o", "barrier=0", str(root), str(mnt)])
        if r.returncode != 0:
            raise InstallError("mount root failed: " + r.stderr.decode()[-300:])
        # ---- the BLOCK copy: dd the running OS layers onto the target
        srcdir = _frugal_source_dir()
        log = _log()
        for name in ("rootfs.squashfs", "toolchain.squashfs"):
            src = srcdir / name
            if not src.exists():
                continue
            bs = 4 * 1024 * 1024
            total = src.stat().st_size
            done = 0
            log.info("frugal_copy_start",
                     {"file": name, "total_mb": total // (1 << 20)},
                     where="events")
            with src.open("rb") as fi, (mnt / name).open("wb") as fo:
                while True:
                    buf = fi.read(bs)
                    if not buf:
                        break
                    fo.write(buf)
                    done += len(buf)
            # NOTE: NO incremental fsync — measured live, each fsync on
            # the target filesystem landed on the hypervisor/host storage
            # synchronously (barriers on) and stalled the copy for minutes
            # (256 MiB in 8 min with fsync-every-64MiB vs continuous
            # streaming without). The mount uses barrier=0 below; the
            # final umount+sync seals everything.
            log.info("frugal_copy_done",
                     {"file": name, "mb": done >> 20}, where="events")
        (mnt / "boot").mkdir(parents=True, exist_ok=True)
        shutil.copy2("/boot/vmlinuz-lts", mnt / "boot" / "vmlinuz-lts")
        (mnt / "nlcl-persist" / "upper").mkdir(parents=True, exist_ok=True)
        (mnt / "nlcl-persist" / "work").mkdir(parents=True, exist_ok=True)
        # ---- bootloaders (same layout as classic: ESP + syslinux + UEFI)
        install_bootloaders_frugal(disk, mnt, esp, root)
        root_uuid, esp_uuid = _uuid(root), _uuid(esp)
        (mnt / "etc_fstab").write_text(
            f"UUID={root_uuid}  /run/disk   ext4  defaults,noatime  0 1\n"
            f"UUID={esp_uuid}  /boot/efi   vfat  defaults          0 2\n")
        carry_data_into_upper(mnt)
        card = {"ok": True, "disk": str(disk), "root_uuid": root_uuid,
                "esp_uuid": esp_uuid, "mode": "frugal",
                "wall_s": round(time.time() - t0, 1),
                "note": "reboot, boot from this disk; data and audit chain "
                        "carried over; every write persists (disk-backed "
                        "overlay)"}
        log.info("installed_frugal",
                 {k: v for k, v in card.items() if k != "note"},
                 where="events")
    except (InstallError, OSError) as e:
        card = {"ok": False, "error": str(e)}
        log.error("install_failed", {"error": str(e)})
    finally:
        _run(["umount", str(mnt / "boot" / "efi")])
        _run(["sync"])
        _run(["umount", str(mnt)])
        try:
            mnt.rmdir()
        except OSError:
            pass
        _run(["umount", "/run/nlcl-install-dev"])
        import shutil as _sh
        _sh.rmtree("/run/nlcl-install-dev", ignore_errors=True)
        _run(["umount", "/mnt/nlcl-src"])
    return card


def install_bootloaders_frugal(disk: Path, mnt: Path, esp: Path,
                                root_private: Path | None = None) -> None:
    """Same dual-firmware strategy as the classic install, but the boot
    entries use the FRUGAL initramfs and root=UUID= of the ext4."""
    root_private = root_private or Path(str(disk) + "2")
    efi_mnt = mnt / "boot" / "efi"
    efi_mnt.mkdir(parents=True, exist_ok=True)
    r = _run(["mount", str(esp), str(efi_mnt)])
    if r.returncode != 0:
        raise InstallError("mount ESP failed: " + r.stderr.decode()[-300:])
    try:
        boot_dir = efi_mnt / "EFI" / "BOOT"
        boot_dir.mkdir(parents=True, exist_ok=True)
        efi_src = None
        for cand in (Path("/usr/share/nlcl/efi/grubx64.efi"),
                     Path("/var/lib/nlcl/builds/staging/grubx64.efi"),
                     Path("/boot/grubx64.efi")):
            if cand.exists():
                efi_src = cand
                break
        if efi_src is None:
            raise InstallError("grubx64.efi not found — the UEFI fallback "
                               "cannot be installed")
        shutil.copy2(efi_src, boot_dir / "BOOTX64.EFI")
        root_uuid = _uuid(root_private)
        (boot_dir / "grub.cfg").write_text(
            f"""set timeout=3
set default=0
menuentry 'NLCL AgentOS (UEFI, frugal)' --class nlcl {{
  search --no-floppy --fs-uuid --set=root {root_uuid}
  linux /boot/vmlinuz-lts root=UUID={root_uuid} rw console=tty0 console=ttyS0,115200
  initrd /boot/initramfs-nlcl-disk
}}
""")
        root_uuid = _uuid(root_private)
        build_disk_initramfs(mnt, root_uuid, frugal=True)
    finally:
        _run(["umount", str(efi_mnt)])
    mbr = next((Path(p) for p in MBR_BIN_CANDIDATES if Path(p).exists()), None)
    if mbr is None:
        raise InstallError("syslinux mbr.bin not found")
    with mbr.open("rb") as f:
        mbr_data = f.read(440)
    with disk.open("r+b") as d:
        d.write(mbr_data)
    extl_dir = mnt / "boot" / "extlinux"
    extl_dir.mkdir(parents=True, exist_ok=True)
    r = _run([_tool("extlinux"), "--install", str(extl_dir)])
    if r.returncode != 0:
        raise InstallError("extlinux failed: " + r.stderr.decode()[-300:])
    root_uuid = _uuid(root_private)
    (extl_dir / "extlinux.conf").write_text(
        f"""SERIAL 0 115200
DEFAULT nlcl
PROMPT 0
TIMEOUT 30
LABEL nlcl
  KERNEL /boot/vmlinuz-lts
  APPEND initrd=/boot/initramfs-nlcl-disk root=UUID={root_uuid} rw console=tty0 console=ttyS0,115200
""")
    # v12 fix: the extlinux 6.04 chain silently fails on modern ext4 —
    # GRUB-BIOS takes over the MBR (boot.img + core.img in the post-MBR
    # gap); extlinux stays as the documented fallback
    bootloader = install_grub_bios(mnt, disk, root_uuid)
    _log().info("bootloader_stage", bootloader, where="events")
    # same live-found bug as the classic path: the bootloader must hit
    # the platter before the install can be reported done
    os.sync()


def carry_data_into_upper(mnt: Path) -> None:
    """/var/lib/nlcl + /var/log/nlcl + /etc/nlcl land in the DISK-BACKED
    overlay upper dir, so the booted machine is a CONTINUATION of this
    live session (same audit chain, same state) — same semantics as the
    classic carry_data, different target dir."""
    upper = mnt / "nlcl-persist" / "upper"
    for src in ("/var/lib/nlcl", "/var/log/nlcl", "/etc/nlcl"):
        s = Path(src)
        if not s.exists():
            continue
        d = upper / s.relative_to("/")
        try:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(s, d)
        except OSError as e:
            _log().warn("carry_data_failed", {"src": src, "error": str(e)})
    # the settle marker + report themselves: carried like everything else


def install(disk: str | Path, *, yes: bool = False,
            interactive: bool = True) -> dict:
    """The full flow. Nothing is written before the explicit confirm."""
    log = _log()
    disk = Path(disk)
    plan = preflight(disk)
    log.info("install_plan", plan, where="events")
    print(json.dumps(plan, indent=2))
    if interactive and not yes:
        ans = input(f"\n*** ERASE {disk} and install NLCL AgentOS? ***\n"
                    "ALL DATA ON THIS DISK WILL BE LOST.\n"
                    "Type ERASE to continue: ").strip()
        if ans != "ERASE":
            log.info("install_aborted", {"disk": str(disk)}, where="events")
            return {"ok": False, "error": "aborted by user"}
    t0 = time.time()
    mnt = MNT
    try:
        partition(disk)
        esp, root = format_fs(disk)
        mnt.mkdir(parents=True, exist_ok=True)
        r = _run(["mount", "-o", "barrier=0", str(root), str(mnt)])
        if r.returncode != 0:
            raise InstallError("mount root failed: " + r.stderr.decode()[-300:])
        copy_root_from_mounted(mnt)
        install_bootloaders(disk, mnt, esp, root)
        root_uuid, esp_uuid = _uuid(root), _uuid(esp)
        write_fstab(mnt, root_uuid, esp_uuid)
        carry_data(mnt)
        card = {"ok": True, "disk": str(disk), "root_uuid": root_uuid,
                "esp_uuid": esp_uuid,
                "wall_s": round(time.time() - t0, 1),
                "note": "reboot, boot from this disk; data and audit chain "
                        "carried over"}
        log.info("installed", {k: v for k, v in card.items()
                               if k != "note"}, where="events")
    except (InstallError, OSError) as e:
        card = {"ok": False, "error": str(e)}
        log.error("install_failed", {"error": str(e)})
    finally:
        _run(["umount", str(mnt / "boot" / "efi")])
        _run(["umount", str(mnt)])
        try:
            mnt.rmdir()
        except OSError:
            pass
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nlcl-install")
    ap.add_argument("disk", help="target whole disk, e.g. /dev/sda")
    ap.add_argument("--yes", action="store_true",
                    help="skip the interactive ERASE confirmation")
    a = ap.parse_args(argv)
    card = install(a.disk, yes=a.yes)
    print(json.dumps(card, indent=2, default=str))
    return 0 if card.get("ok") else 1


if __name__ == "__main__":                        # pragma: no cover
    sys.exit(main())
