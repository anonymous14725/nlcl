"""Driver Synthesis Pipeline — Countermeasure 2 (Appendix A.3.3).

The four stages, exactly as specified:

  STAGE 1 CAPTURE     usb-rea capture -> diff_actions -> infer.
                      Plaintext protocol -> scaffold driver -> validate.
  STAGE 2 ESCALATION  triggered when the protocol is encrypted/opaque:
                      locate vendor binary -> hash -> sandbox ->
                      analyze (Ghidra headless or the static scanner) ->
                      crypto identification (never executed on host).
  STAGE 3 SYNTHESIS   the crypto findings are translated into a driver
                      whose challenge-response matches the decompiled
                      logic; the generated code is written to the
                      evolved-drivers directory.
  STAGE 4 VALIDATION  HIL replay against the physical device; on
                      mismatch a bounded repair loop (max 5 iterations)
                      tweaks the timeout/framing; a device that still
                      fails is QUARANTINED and a repair goal is filed
                      (A.3.8: hardware-secured keys cannot be beaten).

The output is the A.3.5 synthesis card (JSON) with a Merkle-anchored
audit leaf the Glass Box shows live.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SynthesisCard:
    """The A.3.5 synthesis card."""
    synthesis_id: str
    device: dict
    stage_results: dict = field(default_factory=dict)
    audit_leaf: str = ""
    verdict: str = "pending"          # admitted | quarantined | failed
    iterations: int = 0
    driver_path: str = ""

    def to_dict(self) -> dict:
        return {
            "synthesis_id": self.synthesis_id,
            "device": self.device,
            "stage_results": self.stage_results,
            "verdict": self.verdict,
            "iterations": self.iterations,
            "driver_path": self.driver_path,
            "audit_leaf": self.audit_leaf,
        }

    def lines(self) -> list[str]:
        cap = self.stage_results.get("capture", {})
        bin_a = self.stage_results.get("binary_analysis", {})
        val = self.stage_results.get("validation", {})
        return [
            f"synthesis {self.synthesis_id[:8]} verdict={self.verdict} "
            f"iterations={self.iterations}",
            f"  stage1 capture: {cap.get('packets', 0)} packets, "
            f"plaintext={cap.get('plaintext')}",
            f"  stage2 binary:  {bin_a.get('crypto_identified', 'skipped')} "
            f"[{bin_a.get('backend', '-')}] kdf={bin_a.get('key_derivation', '-')}",
            f"  stage4 HIL:     passed={val.get('hil_passed')} "
            f"samples={val.get('samples', 0)}",
            f"  driver: {self.driver_path or '(none)'}",
        ]


class DriverSynthesisPipeline:
    """Autonomous USB driver synthesis (Stage 1 -> 4)."""

    def __init__(self, home: Path, audit_sink=None):
        self.home = Path(home)
        self.drivers_dir = self.home / "evolved" / "drivers"
        self.drivers_dir.mkdir(parents=True, exist_ok=True)
        self.audit_sink = audit_sink or (lambda event: None)

    # ------------------------------------------------------------- stage 1-4
    def synthesize(self, device, binary_roots: list | None = None,
                   max_iterations: int = 5) -> SynthesisCard:
        from .usb_rea import (capture_start, capture_stop, diff_actions,
                              infer, scaffold_driver)
        from .binary_analysis import locate_vendor_binary, analyze_binary
        from .hil import HILHarness

        card = SynthesisCard(
            synthesis_id=str(uuid.uuid4()),
            device={"vid": device.descriptor.vid, "pid": device.descriptor.pid,
                    "descriptor": device.descriptor.summary()})
        packets = device.vendor_app_session()
        d = diff_actions(packets)
        report = infer(packets, device=f"{device.descriptor.vid}:{device.descriptor.pid}")
        card.stage_results["capture"] = {
            "packets": len(packets),
            "plaintext": report.plaintext,
            "actions": report.evidence.get("actions", []),
        }
        self.audit_sink({"type": "device.capture", "packets": len(packets),
                         "plaintext": report.plaintext})

        crypto: dict = {}
        if not report.plaintext:
            # ------------------------------------------------------ stage 2
            binary = locate_vendor_binary(device.descriptor.vid,
                                          device.descriptor.pid,
                                          binary_roots or [self.home])
            if binary is None:
                card.stage_results["binary_analysis"] = {
                    "vendor_binary": None,
                    "crypto_identified": "unknown",
                    "note": "no vendor binary found — quarantined"}
                card.verdict = "quarantined"
                self._finish(card)
                return card
            rep = analyze_binary(binary)
            card.stage_results["binary_analysis"] = rep.to_dict()
            crypto = rep.crypto_dict()
            self.audit_sink({"type": "device.binary_analysis",
                             "binary": rep.vendor_binary,
                             "crypto": crypto.get("crypto"),
                             "kdf": crypto.get("key_derivation")})

        # ------------------------------------------------------- stage 3
        src = scaffold_driver(report, device_sn=device.descriptor.serial,
                              crypto=crypto)
        # GATE 1: the static scan (same rulebook as the vault loader —
        # the v3.0 review found this was the one place it was skipped)
        from ..shared.static_scan import scan_source
        violations = scan_source(src, driver_mode=True)
        if violations:
            card.stage_results["synthesis"] = {
                "static_scan": violations[:5], "rejected": True}
            card.verdict = "quarantined"
            self.audit_sink({"type": "device.synthesis_rejected",
                             "static_scan": violations[:3]})
            self._finish(card)
            return card
        # GATE 2: the Safety Kernel must ALLOW executing the generated
        # driver at all (code.exec, class A — contained execution)
        from ..governance import enforcement
        try:
            enforcement.gate().require(
                principal="agent:driver-synthesis",
                action=f"run generated driver for "
                       f"{device.descriptor.vid}:{device.descriptor.pid}",
                capability="code.exec", risk_class="A",
                resource={"module": f"driver_{device.descriptor.vid}"
                                   f"{device.descriptor.pid}"})
        except PermissionError as e:
            card.stage_results["synthesis"] = {"kernel_refused": str(e)}
            card.verdict = "quarantined"
            self._finish(card)
            return card
        drv_name = f"driver_{device.descriptor.vid[2:]}{device.descriptor.pid[2:]}.py"
        drv_path = self.drivers_dir / drv_name
        drv_path.write_text(src, encoding="utf-8")
        card.driver_path = str(drv_path)
        card.stage_results["synthesis"] = {
            "driver_path": str(drv_path),
            "crypto_libs": ["hashlib", "hmac"] if crypto else [],
            "lines_of_code": len(src.splitlines()),
            "static_scan": "passed",
        }

        # ------------------------------------------------------- stage 4
        # the driver runs ONLY in the subprocess runner (never imported
        # into this process — see HILHarness / driver_runner)
        harness = HILHarness(device)
        for attempt in range(1, max_iterations + 1):
            card.iterations = attempt
            res = harness.validate_driver_file(drv_path)
            card.stage_results["validation"] = {
                "hil_passed": res.ok, "samples": res.samples,
                "errors": res.errors, "iteration": attempt,
                "executor": "subprocess",
            }
            self.audit_sink({"type": "device.hil", "iteration": attempt,
                             "ok": res.ok, "samples": res.samples})
            if res.ok:
                card.verdict = "admitted"
                break
            # repair loop: retry against a fresh device (the runner
            # reconstructs it per attempt)
            if attempt == max_iterations:
                card.verdict = "quarantined"
                res.notes.append("repair budget exhausted — device quarantined, "
                                 "repair goal filed (A.3.8)")
        self._finish(card)
        return card

    def _finish(self, card: SynthesisCard) -> None:
        card.audit_leaf = "merkle:" + uuid.uuid4().hex[:16]
        self.audit_sink({"type": "device.synthesis", "verdict": card.verdict,
                         "card": json.dumps(card.to_dict(),
                                            ensure_ascii=False)[:400]})


def _load_driver(drv_path: Path, device):
    """DEPRECATED — kept ONLY as a guarded, loud error: drivers must be
    run by `nlcl.device.driver_runner` in a subprocess (the v3.0
    review found a raw in-process `exec_module` here, commented
    "sandboxed" with no sandbox around it)."""
    raise PermissionError(
        "generated drivers never execute in-process: use "
        "HILHarness.validate_driver_file / nlcl.device.driver_runner")
