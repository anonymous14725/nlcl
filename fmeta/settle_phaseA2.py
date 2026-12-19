#!/usr/bin/env python3
"""v12 settle phase A (compact): boot the ISO with a blank 12 GiB disk,
log in as nlcl (which kicks the auto-installer a second time), poll the
settle report SPARSELY, and power off the moment state=installed.
The proof commands run in phase B against the installed disk.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pexpect

TOOLS = "/home/z/my-project/build/tools-rootfs"
ISO = "/home/z/my-project/build/nlcl-agentos-12.0-amd64.iso"
DISK = "/home/z/my-project/build/settle-disk.raw"
LOG = "/home/z/my-project/build/settle-v12-A2.log"
LOADER = f"{TOOLS}/lib/ld-musl-x86_64.so.1"
LIBS = f"{TOOLS}/lib:{TOOLS}/usr/lib"
QEMU = f"{TOOLS}/usr/bin/qemu-system-x86_64"
QEMU_L = f"{TOOLS}/usr/share/qemu"

PW = "Nlcl!Bd5qfyWfMJ4i"


def main() -> int:
    # ALWAYS start from a blank disk: a leftover partially-installed disk
    # is NOT blank and the installer correctly refuses it (the v12
    # require_blank safety) — exactly the case this test must exercise
    import subprocess
    Path(DISK).unlink(missing_ok=True)
    subprocess.run([LOADER, "--library-path", LIBS,
                    f"{TOOLS}/usr/bin/qemu-img", "create", "-f", "raw",
                    DISK, "12G"], check=True)
    cmd = [LOADER, "--library-path", LIBS, QEMU,
           "-L", QEMU_L, "-L", f"{TOOLS}/usr/share/seabios",
           "-machine", "q35,accel=tcg", "-cpu", "max", "-m", "2560",
           "-smp", "4", "-display", "none", "-serial", "mon:stdio",
           "-cdrom", ISO, "-boot", "d",
           "-drive", "if=none,id=d0,"
           f"file={DISK},format=raw,cache=unsafe",
           "-device", "virtio-blk,drive=d0"]
    with open(LOG, "w") as logf:
        child = pexpect.spawn(cmd[0], cmd[1:], timeout=240,
                              encoding="utf-8", codec_errors="replace")
        child.logfile_read = logf
        print("[A2] booting the ISO (blank disk attached)...")
        try:
            child.expect("login:", timeout=330)
        except pexpect.TIMEOUT:
            print("[A2] FATAL: no login prompt")
            return 1
        child.sendline("nlcl")
        child.expect("Password:", timeout=90)
        child.sendline(PW)
        # the nlcl login lands in the Glass Box REPL; leave it for the
        # POSIX shell (nlcl-shell ends with exec /bin/sh after :quit)
        child.expect("nlcl> ", timeout=240)
        child.sendline(":quit")
        child.expect(r"[$#] ", timeout=180)
        print("[A2] logged in; the auto-installer is running")
        deadline = time.time() + 540
        state = "unknown"
        while time.time() < deadline:
            child.sendline("nlcl settle status 2>/dev/null | grep -E "
                           "'state|note|blocker' | head -4 ; echo __PDX__")
            try:
                child.expect(r"__PDX__", timeout=90)
            except pexpect.TIMEOUT:
                continue
            out = child.before or ""
            if "installed" in out and "already-installed" not in out:
                state = "installed"
                break
            if "state        blocked" in out or "state blocked" in out:
                print("[A2] BLOCKED — the installer refused:")
                print(out[-1500:])
                return 2
            time.sleep(15)
        if state != "installed":
            print("[A2] install did not finish in the window "
                  f"(state={state}); see {LOG}")
            return 3
        # the installer now os.sync()s the bootloader stage; give the
        # guest a short writeback window anyway, then stop the VM
        # (poweroff needs root; the install is synced to the platter)
        print("[A2] INSTALLED — final writeback window")
        time.sleep(25)
        child.terminate(force=True)
        try:
            child.expect(pexpect.EOF, timeout=60)
        except pexpect.TIMEOUT:
            pass
    print("[A2] OK: the OS installed itself onto the blank disk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
