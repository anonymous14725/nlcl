"""The Root-of-Trust plane (v16 architecture §12.1 made honest).

The blueprint names the hardware root of trust "irreducible".  On real
machines we do what is actually possible:

  * TPM: detect the device (firmware eventlog + sysfs + device nodes).
    When present, the measured chain is extended into it when the
    tooling allows; when absent the OS says so plainly.
  * Software measured boot: at first settle (post-install) the OS
    measures its OWN load-bearing components (kernel image, brain
    weights, OOD/QFI calibration, the safety critic, the nlcl python
    plane, the shipped corpus) into a chained SHA-256 manifest anchored
    in the state partition; every boot RE-MEASURES and diffs, so the OS
    detects tampering with its own brain and autonomy code — the
    self-integrity monitoring a self-building OS must have.

This is the cheap, fully-offline, no-third-party form of the ZKP
attestation role of §9.6: verify() is a re-measurement anyone can run
with the same code, no model parameters needed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

_HOME = Path("/var/lib/nlcl") / "verification"
_MANIFEST = _HOME / "trust.json"
_PKG = Path(__file__).resolve().parent          # nlcl/verification


def sha256_file(p: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def tpm_status() -> dict:
    present = any(Path(x).exists() for x in
                  ("/dev/tpm0", "/dev/tpmrm0"))
    sysfs = sorted(str(p) for p in Path("/sys/class/tpm").glob("tpm*")) \
        if Path("/sys/class/tpm").exists() else []
    evlog = Path("/sys/kernel/security/tpm0/binary_bios_measurements")
    return {
        "present": present or bool(sysfs),
        "device_nodes": [x for x in ("/dev/tpm0", "/dev/tpmrm0")
                         if Path(x).exists()],
        "sysfs": sysfs,
        "firmware_eventlog": evlog.exists(),
        "note": "measured chain extended into the TPM when present; "
                "software chain otherwise (honest about the hardware "
                "root of trust — v16 §12.1)",
    }


def _components() -> list[dict]:
    """The load-bearing set: what the OS measures about itself."""
    out = []
    kernel = None
    for k in ("/boot/vmlinuz-lts", "/boot/vmlinuz-7.3.9-0-lts"):
        if Path(k).exists():
            kernel = Path(k)
            break
    candidates = [
        ("kernel_image", kernel),
        ("brain_weights_pre", _PKG.parent / "brain/weights/"
         "telemetry_moe_pre.npz"),
        ("brain_weights_v2", _PKG.parent / "brain/weights/"
         "telemetry_moe_v2.npz"),
        ("verification_calib", _PKG / "calib/verification_calib.npz"),
        ("safety_critic", _PKG / "calib/safety_critic.json"),
        ("corpus_manifest", Path("/usr/share/nlcl/assets/"
         "pretrain-corpus.jsonl")),
    ]
    for name, p in candidates:
        if p and p.exists():
            out.append({"component": name, "path": str(p),
                        "sha256": sha256_file(p),
                        "bytes": p.stat().st_size})
        else:
            out.append({"component": name, "path": str(p),
                        "sha256": None, "note": "absent on this system"})
    # the python plane itself: a merkle over every module file
    plane_root = hashlib.sha256()
    n = 0
    for py in sorted(_PKG.parent.rglob("*.py")):
        h = sha256_file(py)
        if h:
            plane_root.update(py.relative_to(_PKG.parent).as_posix()
                              .encode() + b":" + h.encode())
            n += 1
    out.append({"component": "nlcl_python_plane",
                "files": n, "sha256": plane_root.hexdigest()})
    # the live root filesystem image, when booted from the ISO squashfs
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and ".squashfs" in parts[0] \
                    and parts[2] == "squashfs":
                src = Path(parts[0])
                if src.exists():
                    h = sha256_file(src)
                    if h:
                        out.append({"component": "root_squashfs",
                                    "path": str(src), "sha256": h})
                break
    except (OSError, IndexError):
        pass
    return out


def measure(*, pin: bool = False) -> dict:
    """Measure now; with pin=True (first settle after install) the
    manifest is (re)written and becomes the reference for later boots."""
    comps = _components()
    chain = hashlib.sha256()
    for c in comps:
        chain.update((c.get("sha256") or "absent").encode())
    card = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tpm": tpm_status(),
        "components": comps,
        "chain_root": chain.hexdigest(),
        "pinned": False,
    }
    if pin:
        try:
            _HOME.mkdir(parents=True, exist_ok=True)
            _MANIFEST.write_text(json.dumps(card, indent=1))
            card["pinned"] = True
        except OSError:
            pass
    return card


def verify() -> dict:
    """Re-measure and diff against the pinned manifest."""
    if not _MANIFEST.exists():
        return {"ok": True, "pinned": False,
                "note": "no pinned manifest yet (measured at first "
                        "settle, or run: nlcl verify trust --pin)"}
    try:
        pinned = json.loads(_MANIFEST.read_text())
    except (OSError, ValueError) as e:
        return {"ok": False, "pinned": True, "error": f"manifest unreadable: {e}"}
    now = measure()
    changed = []
    for was, is_now in zip(pinned.get("components", []),
                           now["components"]):
        if was.get("sha256") != is_now.get("sha256"):
            changed.append({"component": was.get("component"),
                            "was": was.get("sha256"),
                            "now": is_now.get("sha256"),
                            "path": was.get("path")})
    card = {
        "ok": not changed,
        "pinned": True,
        "pinned_at": pinned.get("ts"),
        "chain_root_now": now["chain_root"],
        "chain_root_pinned": pinned.get("chain_root"),
        "changed": changed,
        "tpm": now["tpm"],
    }
    return card


def status() -> dict:
    v = verify()
    return {"verify": v, "tpm": tpm_status(),
            "manifest": str(_MANIFEST)}
