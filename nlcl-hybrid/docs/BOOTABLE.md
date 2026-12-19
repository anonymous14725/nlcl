# Bootable NLCL — three honest levels

The request was: "make it REALLY bootable, and make it understand the
hardware."  There are three levels of "bootable", and v2.0 ships all of them
honestly:

## Level 1 — the OS experience (works everywhere, including Windows)

`python -m nlcl install` then `python -m nlcl boot`:

```
POST: cpu        : Intel(R) Xeon ... (16 cores)
POST: memory     : 32678 MB total, ...
POST: storage    : C:\:475GB, ...
POST: network    : eth0, wlan0
POST: os         : Windows 11 10.0.22631 (AMD64) kernel ...
POST: toolchains : cargo, node, git, make, python, pip, pytest
POST: hardware tier 'high'
login: username: _
login: password: _
boot ok=True backend=rust user=mahdi
tool plane: 17 registered, 0 skipped (environment-aware)
autonomous cycles completed: 1
```

- The **POST** reads the real machine (Linux `/proc`, `/sys`, Windows CIM,
  macOS `sysctl`) — fail-soft, so a missing probe never blocks boot.
- The **install** asks the owner's username + password (PBKDF2-HMAC-SHA256
  verifier at 150k iterations; the password itself is never stored; 5 failed
  attempts lock the account for 60s).
- The **login gate** is fail-closed: no account, no boot
  (`SafeModeReason.AUTH_REQUIRED`).
- The hardware tier (low/mid/high/max) is derived from the real cores+RAM and
  caps the autonomous planes.

## Level 2 — the bootable live ISO (Linux host required to BUILD the image)

`scripts/build_bootable_iso.sh` builds a minimal live system that boots real
hardware straight into NLCL:

```
USB/BIOS → grub → busybox init → mounts a tmpfs home → runs `nlcl boot`
        → POST reads the machine → install/login gate → the AgentOS REPL
```

What it does:

1. Downloads a static busybox and a portable Python (or uses the system ones).
2. Copies the `nlcl` package (and the `nlcl_rust` wheel when it is built).
3. Stages a tiny `init` that mounts `/proc`, `/sys`, `/dev`, creates
   `/root/.nlcl`, and execs `python -m nlcl boot` with a console.
4. Packs an El Torito-bootable ISO with grub-pc (`grub-mkrescue`) —
   burn with `dd` or Rufus/etcher.

Requirements to BUILD (not to boot): a Linux host with `grub-mkrescue`
(`grub-common` + `xorriso` + `mtools`). The result boots on any x86_64
BIOS/UEFI box. Build command:

```bash
./scripts/build_bootable_iso.sh            # → dist/nlcl-live-v2.0.iso
dd if=dist/nlcl-live-v2.0.iso of=/dev/sdX bs=4M   # bootable USB
```

On first boot from the ISO the machine runs the installer (create the owner
account), then every subsequent boot requires the login. The state persists
on the USB stick itself (the second partition, if the ISO was written with
persistence), or in RAM for a session-only run.

## Level 3 — what "bootable" honestly does NOT mean here

This is an AgentOS that runs AS the userland of a live Linux kernel, not a
from-scratch kernel. It does not bring its own kernel, drivers, or init
system beyond busybox init. Making a true custom-kernel OS (a microkernel
with the Rust core as pid 1) is a different project — the architecture
documents say so, and v2.0 keeps that honesty.

## Why the login exists

From the architecture: the human is the approver, the grantor, the observer,
and the undoer. A node that can modify its own code, spawn processes and
fetch the network needs an accountable owner. The account answers:
"who told the machine to change itself?" — and the answer is on the signed
audit chain for every invocation.
