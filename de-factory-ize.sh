#!/bin/bash
# De-factory-ize the toolchain subset of the tools rootfs BEFORE it is
# squashed into toolchain.squashfs: restore the standard musl interpreter
# path (/lib/ld-musl-x86_64.so.1 — present in the OS main rootfs) and drop
# the factory RUNPATH, so every compiler binary runs NATIVELY inside the
# OS exactly as Alpine shipped it.
set -u
FACT=/home/z/my-project/factory
T=/home/z/my-project/build/tools-rootfs
pe() { env LD_LIBRARY_PATH="$FACT/pt/usr/lib/x86_64-linux-gnu" \
  "$FACT/pt/usr/bin/patchelf" "$@"; }

GDIR="$T/usr/libexec/gcc/x86_64-alpine-linux-musl/15.2.0"

# 1. pristine cc1/lto1 back (the factory shims are host-side only)
if [ -f "$GDIR/cc1.real" ]; then
  mv -f "$GDIR/cc1.real" "$GDIR/cc1"
  echo "cc1: pristine restored"
fi
if [ -f "$GDIR/lto1.real" ]; then
  mv -f "$GDIR/lto1.real" "$GDIR/lto1"
  echo "lto1: pristine restored"
fi

# 2. restore standard interp + drop rpath for the toolchain subset.
#    (qemu/xorriso/mtools/mksquashfs/grub stay factory-patched: the
#    factory itself still needs them AFTER this script runs.)
n=0
for f in \
  "$T"/usr/bin/gcc "$T"/usr/bin/g++ "$T"/usr/bin/cc \
  "$T"/usr/bin/rustc "$T"/usr/bin/cargo "$T"/usr/bin/rust-* \
  "$T"/usr/bin/make "$T"/usr/bin/python3 "$T"/usr/bin/python3.* \
  "$T"/usr/bin/as "$T"/usr/bin/ld "$T"/usr/bin/ar "$T"/usr/bin/nm \
  "$T"/usr/bin/objcopy "$T"/usr/bin/ranlib "$T"/usr/bin/readelf \
  "$T"/usr/bin/strip "$T"/usr/bin/addr2line "$T"/usr/bin/elfedit \
  "$T"/bin/busybox.static "$T"/usr/bin/busybox.static \
  "$GDIR"/cc1 "$GDIR"/cc1plus "$GDIR"/lto1 "$GDIR"/lto-wrapper \
  "$GDIR"/collect2 "$GDIR"/g++-mapper-server \
  "$T"/usr/lib/rustlib/x86_64-alpine-linux-musl/bin/* \
  "$T"/usr/libexec/gcc/x86_64-alpine-linux-musl/*/*; do
  [ -f "$f" ] || continue
  if pe --print-interpreter "$f" 2>/dev/null | grep -q "factory/loader"; then
    pe --set-interpreter /lib/ld-musl-x86_64.so.1 "$f" >/dev/null 2>&1 \
      && n=$((n+1))
    pe --remove-rpath "$f" >/dev/null 2>&1
  fi
done
echo "de-factory-ized $n toolchain binaries"

# 3. proof: the loader path they now want exists in the MAIN rootfs
ls -la /home/z/my-project/build/os-main-raw/lib/ld-musl-x86_64.so.1 2>/dev/null \
  || echo "WARN: main rootfs loader not found yet (rootfs still building?)"
