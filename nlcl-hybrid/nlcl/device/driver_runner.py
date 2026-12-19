"""Driver Runner — the subprocess that executes a GENERATED driver.

`python -m nlcl.device.driver_runner <driver.py> <spec.json> [N]`

The child reconstructs the device side (the MockUsbSensor for offline
runs; a PyUSB backend on real hardware) from a JSON spec, imports the
generated driver module, runs the full HIL validation (challenge-
response, open, N consecutive framed samples) and prints ONE JSON
verdict on stdout.  The parent NEVER imports generated code into its
own address space — the v3.0 review flagged exactly that gap (an
`exec_module` commented "sandboxed" with no sandbox); now the static
scan happens in the parent and the execution happens HERE, in a
throwaway process.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _build_backend(spec: dict):
    """The device side, reconstructed from the spec (child process)."""
    kind = spec.get("kind", "mock")
    if kind == "mock":
        from .hil import MockUsbSensor
        return MockUsbSensor(mode=spec.get("mode", "PLAINTEXT"),
                            serial=spec.get("serial", "SN-000000"),
                            salt=spec.get("salt", "static-salt"),
                            vid=spec.get("vid", "0x16c0"),
                            pid=spec.get("pid", "0x05e1"))
    # a real libusb device through pyusb when installed; the driver
    # speaks the same write/read surface either way
    try:
        import usb.core
        dev = usb.core.find(idVendor=int(spec["vid"], 16),
                            idProduct=int(spec["pid"], 16))
        if dev is None:
            raise RuntimeError(f"no USB device {spec['vid']}:{spec['pid']}")
        return dev
    except Exception as e:                                 # noqa: BLE001
        raise RuntimeError(f"pyusb backend unavailable: {e}") from e


def run(driver_path: Path, spec: dict, consecutive: int = 10) -> dict:
    """Load the driver (in HERE) and validate it against the device."""
    import importlib.util
    from .hil import HILResult
    backend = _build_backend(spec)
    res = HILResult(ok=False)
    mod_name = "generated_driver_" + Path(driver_path).stem
    spec_import = importlib.util.spec_from_file_location(
        mod_name, Path(driver_path))
    mod = importlib.util.module_from_spec(spec_import)
    try:
        spec_import.loader.exec_module(mod)      # contained: child process
    except Exception as e:                               # noqa: BLE001
        res.errors += 1
        res.notes.append(f"driver import failed: {type(e).__name__}: {e}")
        return {"ok": False, "samples": 0, "errors": res.errors,
                "notes": res.notes}

    driver = mod.Driver(backend, serial=spec.get("serial", ""))
    if getattr(backend, "mode", "") == "ENCRYPTED":
        if not hasattr(driver, "_challenge_response"):
            res.notes.append("encrypted device but driver has no "
                             "challenge-response (Stage 2 missed)")
            return {"ok": False, "samples": 0, "errors": 1,
                    "notes": res.notes}
        import hmac as _hmac
        challenge = bytes(range(32))
        resp = driver._challenge_response(challenge)
        if not _hmac.compare_digest(
                resp, backend._expected_response(challenge)):
            res.notes.append("challenge-response rejected by the device")
            return {"ok": False, "samples": 0, "errors": 1,
                    "notes": res.notes}
    try:
        driver.open()
        run_streak = 0
        best = 0
        for _ in range(consecutive):
            out = driver.read_sample()
            if len(out) < 6 or not out.startswith(b"T=") \
                    or out[-1] != sum(out[:-1]) % 256:
                res.errors += 1
                res.notes.append(f"malformed frame {out.hex()}")
                run_streak = 0
            else:
                run_streak += 1
                best = max(best, run_streak)
        res.samples = best
        res.ok = best >= consecutive
    except Exception as e:                                 # noqa: BLE001
        res.errors += 1
        res.notes.append(f"driver raised: {type(e).__name__}: {e}")
    return {"ok": res.ok, "samples": res.samples, "errors": res.errors,
            "notes": res.notes}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        sys.stderr.write(
            "usage: python -m nlcl.device.driver_runner "
            "<driver.py> <spec.json> [consecutive]\n")
        return 2
    driver_path = Path(argv[1])
    spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
    consecutive = int(argv[3]) if len(argv) > 3 else 10
    verdict = run(driver_path, spec, consecutive)
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
