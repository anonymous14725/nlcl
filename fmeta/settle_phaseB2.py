#!/usr/bin/env python3
"""v12 settle phase B (compact): boot THE INSTALLED DISK (no cdrom) and
prove: the MBR boots, settle reports already-installed, the services are
up, the guardian watches, and — the v16 addition — the NEURAL
VERIFICATION LAYER is live in the installed system (nlcl verify status,
the verification graph, the provenance chain, the trust plane).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pexpect

TOOLS = "/home/z/my-project/build/tools-rootfs"
DISK = "/home/z/my-project/build/settle-disk.raw"
LOG = "/home/z/my-project/build/settle-v12-B2.log"
LOADER = f"{TOOLS}/lib/ld-musl-x86_64.so.1"
LIBS = f"{TOOLS}/lib:{TOOLS}/usr/lib"
QEMU = f"{TOOLS}/usr/bin/qemu-system-x86_64"
QEMU_L = f"{TOOLS}/usr/share/qemu"
PW = "Nlcl!Bd5qfyWfMJ4i"

CHECKS = [
    # (name, command, grep-in-output)
    ("settle_state",
     "nlcl settle status | head -3", "already-installed"),
    ("guardian",
     "nlcl guardian status | head -4", "boot-grace"),
    ("verify_layer",
     "nlcl verify status | head -14", "neural verification"),
    ("verify_live_gate",
     "nlcl verify status | grep -E 'gate|score' | head -3",
     "gate"),
    ("verification_graph",
     "nlcl graphs list 2>/dev/null | grep -o verification | head -1",
     "verification"),
    ("provenance_chain",
     "nlcl verify provenance --n 2 | grep -E 'ok|checked' | head -2",
     '"ok"'),
    ("trust_plane",
     "nlcl verify trust | head -14", "tpm"),
    ("pretrain",
     "nlcl pretrain status | head -4", "shipped brain"),
]


def main() -> int:
    cmd = [LOADER, "--library-path", LIBS, QEMU,
           "-L", QEMU_L, "-L", f"{TOOLS}/usr/share/seabios",
           "-machine", "q35,accel=tcg", "-cpu", "max", "-m", "2560",
           "-smp", "4", "-display", "none", "-serial", "mon:stdio",
           "-drive", "if=none,id=d0,"
           f"file={DISK},format=raw,cache=unsafe",
           "-device", "virtio-blk,drive=d0", "-boot", "c"]
    results: list[tuple[str, bool, str]] = []
    with open(LOG, "w") as logf:
        child = pexpect.spawn(cmd[0], cmd[1:], timeout=240,
                              encoding="utf-8", codec_errors="replace")
        child.logfile_read = logf
        print("[B2] booting THE INSTALLED DISK...")
        try:
            child.expect("login:", timeout=420)
        except pexpect.TIMEOUT:
            print("[B2] FATAL: the disk does not boot")
            return 1
        child.sendline("nlcl")
        child.expect("Password:", timeout=90)
        child.sendline(PW)
        child.expect("nlcl> ", timeout=240)
        child.sendline(":quit")
        child.expect(r"[$#] ", timeout=180)
        print("[B2] logged in from the installed disk")
        import time
        # settle: give the boot-grace services a moment on the emulated
        # CPU before hammering the console with checks
        time.sleep(20)
        for idx, (name, check, needle) in enumerate(CHECKS):
            ok = False
            out = ""
            marker = f"__B2D{idx}__"
            for _try in range(3):
                # v12.1 fix: a UNIQUE marker per check (the shared
                # __B2DONE__ marker matched the PREVIOUS command's echo
                # on the lagging serial line, so every capture window
                # held the wrong bytes and slow checks failed spuriously)
                child.sendline(check)
                time.sleep(2.5)
                child.sendline(f"echo {marker}")
                try:
                    # the marker must stand ALONE on a line: the serial
                    # ECHO of "echo __B2Dn__" also contains the marker
                    # text (preceded by a space) and must NOT match
                    child.expect(f"[\r\n]{marker}[\r\n]", timeout=200)
                    out = child.before or ""
                    ok = needle in out
                    break
                except pexpect.TIMEOUT:
                    continue
            results.append((name, ok, out.strip()[-600:]))
            print(f"[B2] {'PASS' if ok else 'FAIL'}  {name}")
        # poweroff needs root; just terminate the VM (the disk already
        # holds everything the checks verified)
        try:
            child.terminate(force=True)
        except Exception:                                # noqa: BLE001
            pass
        try:
            child.expect(pexpect.EOF, timeout=60)
        except pexpect.TIMEOUT:
            pass
    failed = [n for n, ok, _ in results if not ok]
    print(f"[B2] {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("[B2] FAILED:", ", ".join(failed))
        for n, ok, out in results:
            if not ok:
                print(f"--- {n} output ---\n{out}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
