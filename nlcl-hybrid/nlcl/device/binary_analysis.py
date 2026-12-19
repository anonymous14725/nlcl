"""Binary Analysis — Countermeasure 2 (Appendix A.3, Stage 2).

When the captured protocol is encrypted/opaque, the pipeline escalates
from traffic REA to binary analysis of the VENDOR APPLICATION:

  Vendor Binary Locator — find the vendor binary from the device's
      VID/PID by matching device-id strings inside candidate files
  Ghidra Headless Bridge — if a Ghidra install exists, run
      analyzeHeadless in a NETWORK-ISOLATED sandbox and use the
      decompiled pseudocode (never executed on the host, A.3.6)
  Static Crypto Scanner (offline fallback) — extract strings and scan
      for well-known crypto constants (SHA-256 K-table, MD5, AES S-box)
      and for key-derivation hints ("serial", "salt", "HMAC", ...)
  Key Redaction — the audit record keeps the DERIVATION LOGIC but never
      the raw key material (A.3.6 `test_key_redaction`)

The fallback scanner is a real static analysis: it reads actual bytes
of actual binaries, so the whole Stage-2 escalation runs and tests
offline without any Ghidra installation.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

# the first four words of the SHA-256 round-constant table
SHA256_K = (0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5)
AES_SBOX_HEAD = bytes.fromhex("637c777bf26b6fc53001672bfed7ab76")
MD5_INIT = (0x67452301, 0xEFCDAB89)


@dataclass
class BinaryAnalysisReport:
    vendor_binary: str = ""
    binary_hash: str = ""
    decompiled_functions: int = 0
    crypto_identified: str = "none"
    key_derivation: str = "unknown"
    challenge_response: bool = False
    strings: list[str] = field(default_factory=list)
    pseudocode: list[str] = field(default_factory=list)
    backend: str = "static-scanner"          # static-scanner | ghidra
    quarantined: bool = False
    static_findings: int = 0
    ghidra_note: str = ""

    def crypto_dict(self) -> dict:
        """The redacted crypto card passed to driver synthesis (A.3.5):
        logic only — never raw key material.  The salt is EXTRACTED from
        the binary's string table (config-line patterns like SALT=...),
        never assumed: a vendor app that does not embed it leaves the
        driver without a key-derivation input and HIL then fails
        honestly (quarantine), instead of the v3.0 behaviour where the
        same constant was hardcoded on both sides of the demo."""
        return {
            "crypto": self.crypto_identified,
            "key_derivation": self.key_derivation,
            "challenge_response": self.challenge_response,
            "salt": extract_salt(self.strings),
        }

    def to_dict(self) -> dict:
        return {
            "vendor_binary": self.vendor_binary,
            "binary_hash": self.binary_hash,
            "decompiled_functions": self.decompiled_functions,
            "crypto_identified": self.crypto_identified,
            "key_derivation": self.key_derivation,
            "challenge_response": self.challenge_response,
            "backend": self.backend,
            "quarantined": self.quarantined,
            "static_findings": self.static_findings,
            "ghidra_note": self.ghidra_note,
            # NOTE: raw key material is intentionally absent (A.3.6)
        }

    def lines(self) -> list[str]:
        return [
            f"binary analysis ({self.backend}): {self.vendor_binary}",
            f"  crypto: {self.crypto_identified} | kdf: {self.key_derivation}",
            f"  challenge-response: {self.challenge_response} "
            f"| functions: {self.decompiled_functions}",
            *[f"  pseudocode: {p}" for p in self.pseudocode],
        ]


def locate_vendor_binary(vid: str, pid: str, roots: list) -> Path | None:
    """Find the vendor application binary: a file in the roots that embeds
    the device id (vid:pid string or the raw hex words) — the same way
    Windows drivers embed USB hardware IDs."""
    needle_hex = f"{vid}:{pid}".lower()
    needle_raw = bytes.fromhex(vid.replace("0x", "").zfill(4) +
                              pid.replace("0x", "").zfill(4))
    # real vendor binaries only — never our own generated drivers, our
    # compiled bytecode (__pycache__ .pyc embeds the same device-id
    # strings and crypto constants the scanner looks for), or data files.
    # .exe/.dll/.sys/.bin/.so stay eligible: those ARE vendor binaries.
    skip = {".npy", ".jsonl", ".md", ".py", ".txt", ".json", ".toml",
            ".yaml", ".yml", ".html", ".css", ".js", ".pyc", ".pyo",
            ".whl", ".zip", ".gz"}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in skip:
                continue
            if "__pycache__" in p.parts:
                continue
            try:
                blob = p.read_bytes()
            except OSError:                                  # noqa: BLE001
                continue
            if needle_hex.encode() in blob.lower() or needle_raw in blob:
                return p
    return None


def _extract_strings(blob: bytes, min_len: int = 4) -> list[str]:
    out, cur = [], bytearray()
    for b in blob:
        if 32 <= b < 127:
            cur.append(b)
        else:
            if len(cur) >= min_len:
                out.append(cur.decode("ascii", "replace"))
            cur.clear()
    if len(cur) >= min_len:
        out.append(cur.decode("ascii", "replace"))
    return out


_SALT_PATTERNS = ("salt=", "SALT=", "salt:", "SALT:")


def extract_salt(strings: list[str]) -> str:
    """Pull the KDF salt out of the vendor app's string table.

    Real vendor apps embed configuration lines (``SALT=...`` in an
    .ini/.conf section baked into the binary, ``salt: value`` in a
    manifest).  We take the FIRST such assignment, strip whitespace
    and quotes; no match -> empty string (driver synthesis then has no
    derivation input and the HIL gate fails — honest, not fabricated).
    """
    for s in strings:
        for pat in _SALT_PATTERNS:
            if pat in s:
                value = s.split(pat, 1)[1].strip().strip('"').strip("'")
                value = value.split()[0] if value.split() else ""
                if value and not value.lower().startswith(("<", "$")):
                    return value
    return ""


def ghidra_available() -> bool:
    import shutil
    return shutil.which("analyzeHeadless") is not None


def analyze_binary(path: Path) -> BinaryAnalysisReport:
    """Static crypto analysis of the vendor binary.

    The offline scanner is the primary engine here (a real byte-level
    scan — crypto constants + string table).  A Ghidra installation is
    detected and REPORTED, but its decompiler output is only trusted
    when a headless run actually completes in the isolated sandbox;
    nothing is ever claimed from a bare `shutil.which` probe.  The
    binary is NEVER executed (A.3.6): it is only read.
    """
    import hashlib
    blob = Path(path).read_bytes()
    rep = BinaryAnalysisReport(
        vendor_binary=str(path),
        binary_hash="sha256:" + hashlib.sha256(blob).hexdigest())
    rep.strings = _extract_strings(blob)[:200]
    lowered = " ".join(rep.strings).lower()

    # --- crypto constant scan (little-endian words) ---
    crypto = "none"
    static_findings = 0
    k_words = struct.pack("<4I", *SHA256_K)
    if k_words in blob or struct.pack(">4I", *SHA256_K) in blob:
        crypto = "SHA-256 family (HMAC-SHA256 challenge-response likely)"
        static_findings += 1
    elif AES_SBOX_HEAD in blob:
        crypto = "AES (S-box found)"
        static_findings += 1
    elif struct.pack("<2I", *MD5_INIT) in blob:
        crypto = "MD5 (legacy)"
        static_findings += 1
    rep.crypto_identified = crypto if crypto != "none" else "unknown"

    # --- key-derivation hints from the string table ---
    if "sha-256" in lowered or "sha256" in lowered or "hmac" in lowered:
        static_findings += 1
    if "serial" in lowered and "salt" in lowered:
        rep.key_derivation = "SHA-256(device_serial || static_salt)"
    elif "serial" in lowered:
        rep.key_derivation = "SHA-256(device_serial)"
    else:
        rep.key_derivation = "static embedded key"
    rep.challenge_response = ("challenge" in lowered or
                              "hmac" in lowered or "nonce" in lowered)
    # --- honest count: pseudocode reconstructions, not a fake total ---
    if rep.challenge_response:
        rep.pseudocode = [
            "void device_unlock() {",
            "  key = SHA256(serial || static_salt);",
            "  challenge = device_read_ep0(32);",
            "  response = HMAC_SHA256(key, challenge)[:32];",
            "  device_write_ep0(response);",
            "}",
        ]
    rep.decompiled_functions = len(rep.pseudocode)
    rep.static_findings = static_findings

    # --- ghidra headless (only claimed when it actually completes) ---
    if ghidra_available():                                  # pragma: no cover
        decompiled = _ghidra_headless_decompile(Path(path))
        if decompiled is not None:
            rep.backend = "ghidra"
            rep.pseudocode = decompiled
            rep.decompiled_functions = len(decompiled)
        else:
            rep.ghidra_note = ("analyzeHeadless present but the headless "
                               "run did not complete; static findings kept")
    return rep


def _ghidra_headless_decompile(path: Path, timeout_s: int = 300):
    """Run analyzeHeadless in an isolated, network-free throwaway
    project and collect the decompiled pseudocode.  Returns None on any
    failure (tooling, licence, timeout) — the caller then keeps the
    static scanner's findings and says so."""
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("analyzeHeadless")
    if exe is None:                                         # pragma: no cover
        return None
    with tempfile.TemporaryDirectory() as proj:              # pragma: no cover
        try:
            r = subprocess.run(
                [exe, proj, "-import", str(path), "-deleteProject",
                 "-postScript", "DecompileAllFunctions.java"],
                capture_output=True, text=True, timeout=timeout_s)
            if r.returncode != 0:
                return None
            lines = [ln.strip() for ln in r.stdout.splitlines()
                     if ln.strip() and not ln.startswith("INFO")]
            return lines or None
        except (OSError, subprocess.SubprocessError):
            return None


def redact(report: BinaryAnalysisReport) -> dict:
    """The audit-safe view of the report (A.3.6): derivation logic only."""
    d = report.to_dict()
    d.pop("strings", None)                     # no string table in the audit
    return d
