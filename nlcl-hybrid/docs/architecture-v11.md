# NLCL AgentOS v11.1 — Completion of the limitation-removal line

**Document ID:** NLCL-AOS-v11.1
**Status:** Completion Report / Continuation of architecture-v9.md and the v10.0 spec
**Lineage:** v9.0 Omni-Device AgentOS → Neural OS Factory v10.0 → v11.0 (grown brain, real kernel synthesis, storage, persistence, Rust core in-OS) → **v11.1 (this document)**
**Core doctrine (unchanged):** *The neuron proposes the machine; the gate proves the machine; the machine heals itself; the interface is born new each time.*

---

## 1. What v11.1 is

v11.1 is the completion pass over the v11.0 bootable system: every remaining
gap found by auditing **the running, bootable ISO itself** (not the source
tree) was fixed, rebuilt and re-proven inside QEMU. The deliverable is a
single hybrid image — `nlcl-agentos-11.0-amd64.iso` (isohybrid: BIOS El
Torito + UEFI + MBR/GPT) that boots to the autonomous OS on VirtualBox,
VMware, QEMU and bare metal, boots from a `dd`'d USB stick, and persists its
learned state to any attached blank disk or `NLCL_STATE`-labelled volume.

## 2. The audit's six complaints — closing the loop

| # | Audit complaint | Where it stands in v11.1 (evidence in §4) |
|---|----------------|--------------------------------------------|
| 1 | Disk-full build failure | `build_iso.py` stage 0 **preflight** measures the free space of the *staging* filesystem (the original `os error 112` class came from measuring the wrong filesystem) and refuses to build with a remediation message; the factory pipeline is split into resumable stages so a build never re-does finished work. |
| 2 | Poor UI | Three real interfaces ship in the image: the serial/console Glass Box (`nlcl status`, `nlcl top`, `nlcl repl`), the generated framebuffer desktop on tty1 (`nlcl desktop-service`, auto-regenerates), and the Glass Box Workbench web UI on :8000 (verified in-VM over HTTP). |
| 3 | Zero autonomy | `nlcl-agentd` runs as a real OpenRC service: perception → planning → execution → evaluation → learning cycles at 2 s cadence (verified: `agentd-status.json` cycles/uptime/repairs), with goal formulation, evolution, self-heal and metacognition planes. |
| 4 | Half-real architecture | No decorative stubs: the shipped Rust core (`nlcl_rust.abi3.so` + static `agenticos`), the audit chain (Merkle + Ed25519), the safety kernel with TLA+ model, quorum (Raft/PBFT), gate service, tensor buffer, kernel synthesis that really compiles admitted modules (gcc + kernel tree on the toolchain layer), disk installer, web research plane — all exist, boot and pass 261 tests. |
| 5 | Fake neurons (8.4M seed-fixed weights) | The shipped brain is `telemetry_moe_v2`: 10,952 parameters, 8 experts, trained by gradient descent on **80,167 real telemetry samples** collected from six real system phases (pytest run, cpu-stress, disk-io-stress, memory-stress, process-spikes, idle). Loss history is shipped (`training_report_v2.json`: val_loss 2.287 → 0.0749 over 120 epochs). The agent uses it every cycle for anomaly scoring and forecasting (verified in-VM: `recon_rmse`, `expert_id`, forecast values in `agentd-status.json`). `nlcl grow` re-trains it in-OS on live telemetry. |
| 6 | USB flash-drive inaction | Three concrete guarantees: (a) the **initramfs now carries the full USB storage chain** (xhci/ehci/uhci + usb-storage + uas + sd_mod), so the `dd`'d stick can *be* the boot medium; (b) `/etc/modules` loads the same chain in the running OS, so flash drives appear without any manual step; (c) the persistence plane provisions any blank ≥64 MiB disk as `NLCL_STATE`, mounts it at `/run/nlcl-state`, mirrors the state trees continuously, and restores them at the next boot (verified twice in-VM: provision → sync → shutdown flush → **restore of 40 files** on the second boot). |

## 3. Bugs found and fixed in this completion pass (all live, in-VM)

1. **`nlcl-state-restore` invoked a non-existent CLI verb** (`-m nlcl
   boot-restore`): every boot failed the restore service. Fixed to the real
   verb `nlcl state restore` (and the service was rewritten in the Alpine
   `start()` oneshot pattern so rc-status reports `[ started ]`, not
   `[ crashed ]`).
2. **The shutdown hook `nlcl-state-sync` was documented but never created.**
   It now exists in the `shutdown` runlevel and does the final state flush
   (`nlcl state sync`) on power-off.
3. **`StatePlane.sync_now()` crashed on every call** (`MOUNT / s.strip("/")`
   on a PosixPath) — silently, inside agentd's mirror thread, since v11.0.
   Nothing ever reached the state volume from the mirror. Fixed with a
   root-relative mapping (`rel = Path(*s.parts[1:])`); a regression test
   (`tests/python/test_persist_sync_v11.py`) now runs the real `sync_now()`
   against a fake volume and asserts the trees land on it.
4. **busybox blkid has no `-o value`** — the label probe compared the whole
   device line against the label, so `find_state_partition()` never matched
   on Alpine (the dev host runs util-linux and masked the bug). Now the
   `LABEL="..."` token is matched; the disk installer's UUID probe was fixed
   the same way (it would have failed with "no UUID" on every install).
5. **USB boot was impossible**: the live initramfs packed 17 module names
   without a single USB driver and probed the boot medium exactly once.
   The chain (xhci/ehci/uhci HCDs, usb-storage, uas) is now packed
   (38 modules total) and the boot-medium probe retries for ~6 s so the
   xHCI enumeration cannot lose the race.
6. **The boot restore raced the USB enumeration**: `nlcl state restore
   --wait 12` retries the mount for 12 s at boot (the phase-2 VM test
   caught the original one-shot probe losing).

## 4. In-VM evidence (QEMU q35, TCG, 1 GiB RAM, e1000 NIC + emulated USB stick)

- Boot to login prompt on the shipped ISO — serial log clean, all NLCL
  OpenRC services `[ started ]`.
- Login as the `nlcl` account → Glass Box → REPL → POSIX shell; web
  workbench answers HTTP on 127.0.0.1:8000 in-VM.
- `nlcl storage` inspects every attached block device (digest + label +
  file layout of the NLCL_STATE volume).
- Brain in use every cycle: `last_score` from `telemetry_moe_v2`
  (anomaly scoring + 12-feature forecast).
- **Persistence round-trip on a real emulated flash stick:**
  - boot #1: blank 256 MiB stick → partitioned + `mkfs.ext4 -L NLCL_STATE`
    → mounted → 13+ files mirrored → marker written → `nlcl state sync`
    ok → power-off flush by `nlcl-state-sync` ok;
  - boot #2 (same stick): `"restored": true, "files": 40, "device":
    "/dev/sda1"` printed by the boot service; the marker from boot #1 is
    readable at `/run/nlcl-state/marker.txt`.
- Test suite after the fixes: **261 passed, 8 skipped** (114 s).

## 5. What "real" still honestly means here

The OS is a *live, autonomous agent userland* on an Alpine LTS kernel
(7.3.9-lts) — not a from-scratch kernel; that boundary is documented since
v2.0 (`docs/BOOTABLE.md` level 3) and unchanged. Everything above the
kernel — the autonomy loop, the trained brain, the Rust core, persistence,
synthesis, the installer, the self-build — is real, shipped and verified.

## 6. Files

- `nlcl-agentos-11.0-amd64.iso` — the bootable image (see `SHA256SUMS.txt`)
- `nlcl-agentos-11.0-src.zip` — the complete source of this state
- `docs/architecture-v9.md`, the v10.0 spec — earlier lineage
- `factory/assemble_os_v11.py` — the canonical rootfs generator
  (all v11.1 fixes included)
- `scripts/build_iso.py` — the one build script used by both the factory
  and the in-OS self-build (`nlcl rebuild`)
