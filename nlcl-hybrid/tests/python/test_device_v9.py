"""Acceptance tests — Countermeasure 2: USB driver synthesis with
binary escalation (Appendix A.3.7) + the State-as-a-File protocol."""
import struct
import pytest

from nlcl.device import (DriverSynthesisPipeline, MockUsbSensor,
                         HILHarness, StateFile, capture_start, capture_stop,
                         mark_action, diff_actions, infer, replay_packet,
                         analyze_binary, locate_vendor_binary, redact)


@pytest.fixture(scope="module")
def vendor_binary(tmp_path_factory):
    d = tmp_path_factory.mktemp("vendor")
    blob = struct.pack("<4I", 0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5)
    # a real vendor app embeds its config — the salt is EXTRACTED from
    # here (never hardcoded on both sides of the demo, A.3.5)
    blob += (b"OmniDevice EnvSense-1 0x16c0:0x05e1 firmware v1.2 "
             b"SALT=static-salt serial challenge HMAC-SHA256 unlock nonce ")
    p = d / "envsense_app.bin"
    p.write_bytes(blob)
    return p


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return DriverSynthesisPipeline(tmp_path_factory.mktemp("home"))


def test_plaintext_protocol(pipeline):
    """A.3.7: plaintext devices succeed in Stage 1; Stage 2 never fires."""
    dev = MockUsbSensor(mode="PLAINTEXT")
    card = pipeline.synthesize(dev, binary_roots=[])
    assert card.stage_results["capture"]["plaintext"] is True
    assert "binary_analysis" not in card.stage_results
    assert card.verdict == "admitted"
    assert card.stage_results["validation"]["samples"] >= 10


def test_encrypted_protocol(pipeline, vendor_binary):
    """A.3.7: encrypted protocols escalate to binary analysis; the crypto
    is identified correctly and the driver is admitted via HIL."""
    dev = MockUsbSensor(mode="ENCRYPTED")
    card = pipeline.synthesize(dev, binary_roots=[vendor_binary.parent])
    ba = card.stage_results["binary_analysis"]
    assert "SHA-256" in ba["crypto_identified"]
    assert "serial" in ba["key_derivation"]
    assert ba["challenge_response"] is True
    assert card.verdict == "admitted"
    assert card.stage_results["validation"]["hil_passed"]


def test_hil_validation(pipeline):
    """A.5.4-style success criteria: 10 consecutive samples, no error —
    and the generated driver runs in a SUBPROCESS, never in-process."""
    dev = MockUsbSensor(mode="PLAINTEXT")
    packets = dev.vendor_app_session()
    report = infer(packets, "0x16c0:0x05e1")
    from nlcl.device import scaffold_driver
    src = scaffold_driver(report, device_sn=dev.descriptor.serial)
    res = HILHarness(dev, consecutive=10).validate_source(src)
    assert res.ok and res.samples >= 10 and res.errors == 0


def test_generated_driver_never_runs_in_process(pipeline, tmp_path):
    """The one place that used to raw-exec generated code is gone:
    `_load_driver` now refuses loudly, and drivers that fail the static
    scan are quarantined before any execution."""
    import pytest as _pytest
    from nlcl.device.driver_synthesis import _load_driver
    with _pytest.raises(PermissionError):
        _load_driver(tmp_path / "x.py", None)
    dev = MockUsbSensor(mode="PLAINTEXT")
    evil_src = (
        "import subprocess\n"
        "class Driver:\n"
        "    def __init__(self, backend, serial=''): subprocess.run(['ls'])\n"
        "    def open(self): pass\n"
        "    def read_sample(self): return b''\n")
    res = HILHarness(dev).validate_source(evil_src)
    assert res.ok is False
    assert any("static scan" in n for n in res.notes)


# legacy helper removed: drivers execute only via the subprocess runner


def test_quarantine_without_binary(pipeline):
    """A.3.8: an encrypted device with no findable binary is quarantined
    with a repair goal — never silently 'solved'."""
    dev = MockUsbSensor(mode="ENCRYPTED")
    card = pipeline.synthesize(dev, binary_roots=[])
    assert card.verdict == "quarantined"
    assert "no vendor binary found" in card.stage_results["binary_analysis"]["note"]


def test_quarantine_ignores_own_bytecode(tmp_path):
    """Regression (found by the packaging roundtrip): after a successful
    encrypted synthesis, Python writes our generated driver's .pyc into
    __pycache__ — a binary that CONTAINS the device id and the crypto
    constants.  The locator must never mistake our own bytecode for the
    vendor application, or 'quarantine' silently becomes 'admitted'."""
    import sys
    from pathlib import Path
    pipe = DriverSynthesisPipeline(tmp_path)
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    blob = struct.pack("<4I", 0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5)
    blob += (b"OmniDevice EnvSense-1 0x16c0:0x05e1 "
             b"SALT=static-salt serial challenge HMAC-SHA256 unlock nonce ")
    (vendor / "envsense_app.bin").write_bytes(blob)
    # a successful synthesis leaves __pycache__/*.pyc under the home —
    # deterministically: compile the generated driver to bytecode the way
    # an import in ANY process would (immune to the runner's env)
    old_dwb = sys.dont_write_bytecode
    sys.dont_write_bytecode = False
    try:
        ok_card = pipe.synthesize(MockUsbSensor(mode="ENCRYPTED"),
                                  binary_roots=[vendor])
    finally:
        sys.dont_write_bytecode = old_dwb
    assert ok_card.verdict == "admitted"
    import py_compile
    assert ok_card.driver_path, "admitted card must carry the driver path"
    py_compile.compile(ok_card.driver_path,
                       cfile=str(Path(ok_card.driver_path).parent /
                                 "__pycache__" /
                                 (Path(ok_card.driver_path).stem + ".pyc")))
    pycs = list((tmp_path / "evolved" / "drivers").rglob("*.pyc"))
    assert pycs, "expected bytecode to exist for this regression to bite"
    # now the REAL assertion: remove the actual vendor binary, then scan
    # the whole home — ONLY our own bytecode remains in the tree, and it
    # must NOT satisfy Stage 2 -> quarantine
    (vendor / "envsense_app.bin").unlink()
    card = pipe.synthesize(MockUsbSensor(mode="ENCRYPTED"),
                           binary_roots=[tmp_path])
    assert card.verdict == "quarantined", (
        "the locator mistook our own .pyc for the vendor binary: "
        f"{card.stage_results.get('binary_analysis')}")


def test_key_redaction(vendor_binary):
    """A.3.6/A.3.7: the audit record keeps derivation LOGIC but never raw
    key material or the string table."""
    rep = analyze_binary(vendor_binary)
    red = redact(rep)
    assert "strings" not in red
    assert "key_derivation" in red           # the logic survives
    crypto = rep.crypto_dict()
    assert all("private" not in k and "key_material" not in k for k in crypto)


def test_salt_is_extracted_not_assumed(vendor_binary, tmp_path):
    """Honesty regression: the driver's KDF salt must come from the BINARY
    (extracted), not from a constant shared with the mock device.  A
    vendor app without an embedded salt leaves the crypto card empty —
    the synthesis would then fail HIL and quarantine, not 'admit'."""
    from nlcl.device.binary_analysis import extract_salt
    rep = analyze_binary(vendor_binary)
    assert rep.crypto_dict()["salt"] == "static-salt"     # extracted
    # a binary with no SALT= config line extracts nothing
    bare = tmp_path / "bare.bin"
    bare.write_bytes(b"serial challenge hmac nonce " + struct.pack(
        "<4I", 0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5))
    rep2 = analyze_binary(bare)
    assert rep2.crypto_dict()["salt"] == ""
    assert extract_salt(["SALT=\"quoted value\"", "x"]) == "quoted"


def test_binary_never_executed(vendor_binary, tmp_path):
    """A.3.6: the vendor binary is only READ — analysis is static, and
    the generator (vendors usually strip it) refuses binaries that carry
    the executable bit in the analysis path...  Here: a non-executable
    file analyzes identically (no exec ever attempted)."""
    import os
    os.chmod(vendor_binary, 0o444)          # read-only: exec impossible
    rep = analyze_binary(vendor_binary)
    assert rep.crypto_identified != "unknown"
    os.chmod(vendor_binary, 0o644)


def test_locator_skips_generated_code(pipeline, vendor_binary, tmp_path):
    """The locator must find the VENDOR binary, never our own generated
    driver or data files."""
    (vendor_binary.parent / "driver_16c005e1.py").write_text(
        'VID = "0x16c0:0x05e1"\n')
    found = locate_vendor_binary("0x16c0", "0x05e1",
                                 [vendor_binary.parent])
    assert found == vendor_binary


def test_replay_requires_confirmation():
    """v9.0 §3 replay_packet: the Safety Kernel's usb gate decides — an
    unconfirmed replay is denied by the KERNEL (not by a caller-supplied
    bool), and a fail-closed kernel denies both."""
    dev = MockUsbSensor(mode="PLAINTEXT")
    sess = capture_start(dev)
    mark_action(sess, "read_sample")
    sess.record(1, "OUT", b"RD01\x00\x00\x00")
    pkts = capture_stop(sess)
    with pytest.raises(PermissionError):
        replay_packet(dev, pkts[0], confirmed=False)
    out = replay_packet(dev, pkts[0], confirmed=True)
    assert out is None                    # OUT direction: nothing read back


def test_replay_fail_closed_without_kernel():
    """With no booted kernel the gate is fail-closed: even a 'confirmed'
    replay is refused (A.6.6 applied to hardware)."""
    from nlcl.governance import enforcement
    from nlcl.governance.enforcement import _FailClosedKernel
    enforcement.set_shared_kernel(_FailClosedKernel("test stub"))
    try:
        dev = MockUsbSensor(mode="PLAINTEXT")
        sess = capture_start(dev)
        mark_action(sess, "read_sample")
        sess.record(1, "OUT", b"RD01\x00\x00\x00")
        pkt = capture_stop(sess)[0]
        with pytest.raises(PermissionError):
            replay_packet(dev, pkt, confirmed=True)
    finally:
        enforcement.clear_shared_kernel()


def test_capture_diff_infer_roundtrip():
    """usb-rea's core toolset: capture -> mark -> diff -> infer templates."""
    dev = MockUsbSensor(mode="PLAINTEXT")
    packets = dev.vendor_app_session()
    d = diff_actions(packets)
    assert d.high_entropy() is False
    report = infer(packets, "0x16c0:0x05e1")
    names = [t.action for t in report.templates]
    assert "read_sample" in names and "read_sample:reply" in names
    assert report.plaintext is True
    # the reply template should expose the T= framing and a checksum byte
    reply = next(t for t in report.templates
                 if t.action == "read_sample:reply")
    assert reply.template[0] == ord("T") and reply.template[1] == ord("=")
    assert reply.checksum_positions == [5]


def test_state_file_roundtrip_and_staleness(tmp_path):
    """State-as-a-File: write/read round-trip; stale writers refused."""
    sf = StateFile(tmp_path / "device.md")
    f1 = sf.write({"device": "0x16c0:0x05e1"}, ["- phase: unlocked"])
    r = StateFile(tmp_path / "device.md").read()
    assert r.frontier() == f1 == 1
    assert r.meta["device"] == "0x16c0:0x05e1"
    assert r.lines == ["- phase: unlocked"]
    # stale write: caller expected frontier 0 but file is at 1
    with pytest.raises(RuntimeError):
        StateFile(tmp_path / "device.md").write(
            {"device": "x"}, ["- phase: locked"], expect_frontier=0)
    # correct optimistic write advances the frontier
    f2 = StateFile(tmp_path / "device.md").write(
        {"device": "0x16c0:0x05e1"}, ["- phase: locked"],
        expect_frontier=1)
    assert f2 == 2
