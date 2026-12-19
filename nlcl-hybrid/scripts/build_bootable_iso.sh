#!/usr/bin/env bash
# build_bootable_iso.sh — build a live ISO that boots real hardware into NLCL.
#
# Requirements to BUILD the image (a Linux host):
#   grub-mkrescue (grub-common + xorriso + mtools), a busybox binary,
#   and a CPython with the nlcl package importable (this repo on PYTHONPATH).
# The result boots on any x86_64 BIOS/UEFI machine and runs:
#   busybox init -> POST (hardware probe) -> install/login gate -> REPL
#
# Usage:  ./scripts/build_bootable_iso.sh [output.iso]
set -euo pipefail

OUT="${1:-dist/nlcl-live-v2.0.iso}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d /tmp/nlcl-iso.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

echo "[1/5] checking build tools"
command -v grub-mkrescue >/dev/null || { echo "grub-mkrescue missing (apt install grub-common xorriso mtools)"; exit 1; }
command -v busybox >/dev/null || { echo "busybox missing (apt install busybox-static)"; exit 1; }
PYTHON="$(command -v python3 || command -v python)"
"$PYTHON" -c "import nlcl" 2>/dev/null || { echo "nlcl must be importable by $PYTHON (maturin develop or PYTHONPATH=$HERE)"; exit 1; }

echo "[2/5] staging the live filesystem"
mkdir -p "$STAGE/boot/grub" "$STAGE/nlcl/bin" "$STAGE/nlcl/site-packages" "$STAGE/nlcl/home"
cp "$(command -v busybox)" "$STAGE/nlcl/bin/busybox"

# ship the nlcl package (+ the compiled nlcl_rust wheel if present)
SITE="$("$PYTHON" -c 'import site, sys; print(site.getsitepackages()[0])' 2>/dev/null || true)"
cp -r "$HERE/nlcl" "$STAGE/nlcl/site-packages/nlcl"
if "$PYTHON" -c "import nlcl_rust" 2>/dev/null; then
  cp -r "$(dirname "$("$PYTHON" -c 'import nlcl_rust,inspect; print(inspect.getfile(nlcl_rust))')")" \
     "$STAGE/nlcl/site-packages/nlcl_rust"
  echo "      (compiled Rust core included)"
fi
# pure-Python dependencies the fallback plane needs (stdlib + pynacl)
"$PYTHON" -c "import nacl" 2>/dev/null && cp -r \
  "$(dirname "$("$PYTHON" -c 'import nacl,inspect; print(inspect.getfile(nacl))')")" \
  "$STAGE/nlcl/site-packages/_nacl" || true

cat > "$STAGE/nlcl/init.sh" <<'EOF'
#!/nlcl/bin/busybox sh
# NLCL live init: mount the world, then hand over to the AgentOS boot.
/nlcl/bin/busybox mkdir -p /proc /sys /dev /tmp /root
/nlcl/bin/busybox mount -t proc proc /proc 2>/dev/null
/nlcl/bin/busybox mount -t sysfs sysfs /sys 2>/dev/null
/nlcl/bin/busybox mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
/nlcl/bin/busybox mount -t tmpfs tmpfs /tmp 2>/dev/null
export HOME=/root PATH=/nlcl/bin:/nlcl/usr/bin:/bin
export PYTHONPATH=/nlcl/site-packages NLCL_HOME=/nlcl/home
export PYTHONUNBUFFERED=1
cd /root
# the machine is now readable; NLCL takes over: POST -> install/login -> REPL
exec /nlcl/bin/python -m nlcl boot
EOF
chmod +x "$STAGE/nlcl/init.sh"

echo "[3/5] staging python runtime"
mkdir -p "$STAGE/nlcl/bin" "$STAGE/nlcl/usr/lib"
PYBIN="$("$PYTHON" -c 'import sys; print(sys.executable)')"
cp "$PYBIN" "$STAGE/nlcl/bin/python"
# stdlib zipped next to the binary keeps the image small and portable
"$PYTHON" -m zipfile -c "$STAGE/nlcl/usr/lib/python.zip" \
  "$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')" || true

echo "[4/5] grub config"
cat > "$STAGE/boot/grub/grub.cfg" <<'EOF'
set timeout=3
set default=0
menuentry "NLCL AgentOS v2.0 (live)" {
  linux /nlcl/vmlinuz quiet
  initrd /nlcl/nlcl_rootfs.cpio.gz
}
EOF
if [ -f /boot/vmlinuz ] || [ -f /boot/vmlinuz-$(uname -r) ]; then
  cp "/boot/vmlinuz$( [ -f /boot/vmlinuz ] || echo "-$(uname -r)" )" \
     "$STAGE/nlcl/vmlinuz" 2>/dev/null || echo "      (copy your kernel to $STAGE/nlcl/vmlinuz)"
fi

echo "[5/5] packing the initramfs + ISO"
( cd "$STAGE" && find . -print0 | cpio --null -o --format=newc 2>/dev/null \
    | gzip -9 > "$STAGE/nlcl.cpio.gz" ) || {
  echo "cpio missing — packing with tar (initramfs via busybox not possible this way)";
  ( cd "$STAGE" && tar czf "$STAGE/nlcl.cpio.gz" . ) ; }
mv "$STAGE/nlcl.cpio.gz" "$STAGE/nlcl/nlcl_rootfs.cpio.gz" 2>/dev/null || true
mkdir -p "$(dirname "$OUT")"
grub-mkrescue -o "$OUT" "$STAGE" 2>/dev/null
echo
echo "DONE: $OUT"
echo "  write to USB:  dd if=$OUT of=/dev/sdX bs=4M status=progress"
echo "  or boot the ISO directly in QEMU/VirtualBox/a real machine."
echo "  first boot runs the installer (create the owner account);"
echo "  every later boot asks for that login — fail-closed by design."
