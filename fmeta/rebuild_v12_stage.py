#!/usr/bin/env python3
"""Staged v12 ISO rebuild driver.

The sandbox does not keep background processes between bash calls, and each
bash call is capped at 10 minutes — so the ISO build is split into stages,
each of which runs inside its own call and leaves its artifacts in the
staging directory for the next stage.

Stages: preflight | initramfs | toolchain | rootfs | boot | iso
        fast (= preflight + initramfs + toolchain) | all

v12 deltas vs the v11 driver: fresh staging dir (stage-v12), the kver is
read from the assembled tree (not hardcoded), and the output ISO is
nlcl-agentos-12.0-amd64.iso.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

SRC = Path("/home/z/my-project/src-v11/nlcl-hybrid")
SPEC = importlib.util.spec_from_file_location(
    "build_iso", SRC / "scripts" / "build_iso.py")
bi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bi)

R = Path("/home/z/my-project/build/os-main-raw")
KVER = next((R / "lib" / "modules").iterdir()).name
A = argparse.Namespace()
for _k, _v in {
    "staging": "/home/z/my-project/build/stage-v12",
    "rootfs": str(R),
    "tools_rootfs": "/home/z/my-project/build/tools-rootfs",
    "toolchain_rootfs": "/home/z/my-project/build/tools-rootfs",
    "kernel": None,
    "kver": KVER,
    "label": "NLCL_AGENTOS",
    "out": "/home/z/my-project/build/nlcl-agentos-12.0-amd64.iso",
    "self": False,
    "disk_init": False,
    "root_dev": None,
    "min_free_mb": 1200,
}.items():
    setattr(A, _k, _v)

b = bi.IsoBuilder(A)
import sys as _sys
_p = argparse.ArgumentParser()
_p.add_argument("stage")
stage = _p.parse_args(_sys.argv[1:2] or ["fast"]).stage


def kernel() -> Path:
    for cand in (Path(A.rootfs) / "boot/vmlinuz-lts",
                Path("/boot/vmlinuz-lts")):
        if cand.exists():
            return cand
    raise bi.IsoBuildError("kernel image not found (vmlinuz-lts)")


if stage == "preflight":
    b.staging.mkdir(parents=True, exist_ok=True)
    b.preflight()
elif stage == "initramfs":
    b.staging.mkdir(parents=True, exist_ok=True)
    b.preflight()
    print("initramfs:", b.build_initramfs("live"))
elif stage == "toolchain":
    b.build_toolchain_squashfs()
elif stage == "rootfs":
    b.build_squashfs()
elif stage == "boot":
    ir = b.staging / "initramfs-live.cpio"
    if not ir.exists():
        ir = b.build_initramfs("live")
    b.build_boot_assets(ir, kernel())
elif stage == "iso":
    b.build_iso(Path(A.out))
elif stage == "fast":
    b.staging.mkdir(parents=True, exist_ok=True)
    b.preflight()
    ir = b.build_initramfs("live")
    b.build_toolchain_squashfs()
    print("fast stage done, initramfs:", ir)
elif stage == "all":
    print("ALL DONE:", b.build())
else:
    raise SystemExit(f"unknown stage {stage}")
print("STAGE", stage, "OK  kver:", KVER)
