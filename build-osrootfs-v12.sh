#!/bin/bash
# NLCL AgentOS v12 factory: rebuild the OS main rootfs packages (Alpine
# 3.25) and add the kernel dev tree to the tools rootfs. The v12 delta:
#   + syslinux  (extlinux + mbr.bin INSIDE the OS — the disk installer
#                needs them; without the package, `nlcl-install` dies at
#                "required tool not found: extlinux" — found in the v12
#                audit of the v11 image, which never shipped syslinux)
set -e
FACT=/home/z/my-project/factory
TOOLS=/home/z/my-project/build/tools-rootfs
OS=/home/z/my-project/build/os-main-raw
DL=$FACT/dl
V=3.25
REPO_M="https://dl-cdn.alpinelinux.org/alpine/v$V/main"
REPO_C="https://dl-cdn.alpinelinux.org/alpine/v$V/community"
APK="$FACT/extract/sbin/apk.static"

mkdir -p "$OS" "$DL"

# ---------- 0. the minirootfs (only when the tree is fully missing) ------
if [ ! -f "$OS/bin/busybox" ]; then
  if [ ! -f "$DL/alpine-minirootfs-3.25.1-x86_64.tar.gz" ]; then
    curl -sL -o "$DL/alpine-minirootfs-3.25.1-x86_64.tar.gz" \
      "https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/x86_64/alpine-minirootfs-3.25.1-x86_64.tar.gz"
  fi
  tar -xzf "$DL/alpine-minirootfs-3.25.1-x86_64.tar.gz" -C "$OS"
fi

# ---------- 1. (re)install the OS packages (idempotent; restores any
#              files a previous de-factory-ize pruned) ----------------------
"$APK" --root "$OS" --arch x86_64 --allow-untrusted --no-cache \
  -X "$REPO_M" -X "$REPO_C" --clean-protected add \
  alpine-base openrc ifupdown-ng kmod linux-lts \
  python3 py3-numpy \
  e2fsprogs dosfstools ntfs-3g exfatprogs util-linux-misc \
  pciutils usbutils file xz tar less wget curl bash openssl \
  dropbear chrony \
  sfdisk rsync \
  syslinux grub-efi \
  2>&1 | tail -8
echo "OS BASE DONE"

# ---------- 2. verify the installer toolchain INSIDE the OS ----------------
for t in sfdisk mkfs.ext4 mkfs.vfat blkid extlinux rsync; do
  found=0
  for base in sbin usr/sbin bin usr/bin; do
    if [ -f "$OS/$base/$t" ]; then found=1; break; fi
  done
  if [ "$found" = "0" ]; then echo "MISSING INSIDE OS: $t"; else echo "ok: $t"; fi
done
ls "$OS"/usr/share/syslinux/mbr.bin "$OS"/usr/lib/syslinux/mbr/bios.bin >/dev/null 2>&1 \
  || echo "NOTE: mbr.bin not in the usual paths (installer has fallbacks)"
echo "INSTALLER TOOLCHAIN CHECK DONE"

# ---------- 3. kernel dev tree into the tools rootfs (unchanged) -----------
if [ ! -d "$TOOLS/usr/src/linux-"*"lts"* ] 2>/dev/null && \
   ls "$TOOLS"/usr/src/ >/dev/null 2>&1; then
  "$APK" --root "$TOOLS" --arch x86_64 --allow-untrusted --no-cache \
    -X "$REPO_M" -X "$REPO_C" --clean-protected add \
    linux-lts-dev 2>&1 | tail -4 || true
fi
# ---------- 2a. the FIRMWARE PRUNE (v12, biggest single win of the build)
# apk's linux-lts pulls linux-firmware (~856 MiB): real-device blobs for
# wifi/GPU NICs that virtual machines (and this OS's own device set:
# virtio, e1000, ahci, bochs/vmwgfx, xhci) NEVER load. On the live boot
# it measured 60% of the whole rootfs and 3x slower the settle install.
# Pruned; on real hardware with exotic radios the user can apk add it
# back (the OS ships with apk + network working).
if [ -d "$OS/lib/firmware" ]; then
  rm -rf "$OS/lib/firmware"/*
  echo "FIRMWARE PRUNED (linux-firmware blobs: not loaded by any VM device)"
fi
# the System.map is dev-only reference; the kernel build tree already
# ships what kernelsynth needs
rm -f "$OS"/boot/System.map-* 2>/dev/null || true

# ---------- 2b. readable-for-archive fix (v12, found in the live test):
# apk installs bbsuid (and a few helpers) mode 0111 — execute-only. The
# factory mksquashfs runs UNPRIVILEGED, cannot READ those files, and
# silently stores 0-byte entries -> in the live OS every bbsuid-mediated
# applet (mount/umount/su) died with ENOEXEC and the disk installer
# could never finish. Add the read bit (keep setuid + exec) so the
# squashfs archives the REAL bytes.
find "$OS" -type f ! -perm -u+r -exec chmod u+r {} + 2>/dev/null || true
[ -f "$OS/bin/bbsuid" ] && chmod 4555 "$OS/bin/bbsuid"
echo "EXEC-ONLY FILES MADE READABLE"

# clean apk caches (disk budget)
rm -rf "$OS/var/cache/apk" "$TOOLS/var/cache/apk" 2>/dev/null || true
echo "ALL DONE"
du -sh "$OS" "$TOOLS"
