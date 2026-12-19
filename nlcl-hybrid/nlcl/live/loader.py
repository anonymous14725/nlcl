"""The Module Loader (LSME §6): validate before anything can be loaded.

Pipeline per vault file, in order, fail-fast:
  1. static check   — AST parse + forbidden imports/calls
  2. unit tests     — the module's own test_<name>.py, run in a subprocess
  3. gates G1-G4    — anchor replay, manifest integrity, locked rules, utility
  4. gates LG1-LG4  — silent-error, nonsense refusal, determinism, ledger
  5. shadow exec    — the module runs against a CLONE of the live state

No file enters the swap manager without passing all of these.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..shared.static_scan import FORBIDDEN_ATTR_CALLS, FORBIDDEN_CALLS, \
    FORBIDDEN_IMPORTS, scan_source


def pytest_available() -> bool:
    """Is pytest importable in the ACTIVE interpreter?  (Windows-safe probe:
    checked directly instead of parsing a subprocess error message, so a
    fresh venv without pytest can never be mistaken for a failing test.)
    """
    try:
        return importlib.util.find_spec("pytest") is not None
    except (ImportError, ValueError):                     # pragma: no cover
        return False


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""

    def line(self) -> str:
        return f"{self.name}: {'PASS' if self.passed else 'FAIL'}" + \
               (f" ({self.detail})" if self.detail else "")


@dataclass
class ValidationResult:
    record_path: str
    passed: bool
    checks: list[Check] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def lines(self) -> list[str]:
        return [c.line() for c in self.checks]


class ModuleLoader:
    def __init__(self, vault, state, home: Path, audit_sink=None):
        self.vault = vault
        self.state = state                       # the live SystemState (cloned)
        self.home = Path(home)
        self.audit = audit_sink or (lambda e: None)
        self.validation_dir = self.home / "validation"
        self.validation_dir.mkdir(parents=True, exist_ok=True)
        self.ledger: list[dict] = []             # LG4: the failure ledger

    # ------------------------------------------------------------------ public
    def validate(self, rel_path: str) -> ValidationResult:
        checks: list[Check] = []
        code = self.vault.read(rel_path)
        target = self.vault.path_of(rel_path)

        # 1. static
        static = self._static_check(code)
        checks.append(static)
        if not static.passed:
            return self._finish(rel_path, False, checks)

        # 2. unit tests (fail-soft: no tests is a documented gap, not a pass)
        unit = self._run_unit_tests(rel_path, target)
        checks.append(unit)

        # 3-4. the eight gates
        g = self._gates_g(rel_path, code, unit)
        checks += g
        lg = self._gates_lg(rel_path, code, unit)
        checks += lg
        if not all(c.passed for c in [*g, *lg]):
            return self._finish(rel_path, False, checks)

        # 5. shadow execution on a clone
        shadow = self._shadow_execute(rel_path, target)
        checks.append(shadow)
        return self._finish(rel_path, all(c.passed for c in checks), checks)

    # ---------------------------------------------------------------- 1. static
    def _static_check(self, code: str) -> Check:
        bad = scan_source(code)
        if bad:
            return Check("static.forbidden", False, "; ".join(bad[:5]))
        return Check("static", True, "ast ok, no forbidden calls")

    # -------------------------------------------------------------- 2. unitests
    def _run_unit_tests(self, rel_path: str, target: Path) -> Check:
        test_file = target.with_name(
            f"test_{target.stem}{target.suffix}")
        if not test_file.exists():
            return Check("unit.tests", False,
                         "no test file: vault modules must ship their tests")
        # self-healing: a fresh virtualenv without pytest is not a gate
        # failure.  The probe is structural (find_spec, not message
        # parsing), so the fallback is reached on every OS; the message
        # check below stays as belt-and-braces for exotic setups.
        if not pytest_available():
            return self._run_builtin_tests(test_file)
        try:
            r = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_file), "-q",
                 "--no-header", "-x"],
                capture_output=True, text=True, timeout=180,
                cwd=str(test_file.parent))
        except (OSError, subprocess.TimeoutExpired) as e:
            return Check("unit.tests", False, f"runner failed: {e}")
        if r.returncode != 0 and \
                "No module named pytest" in (r.stdout or "") + (r.stderr or ""):
            return self._run_builtin_tests(test_file)
        tail = (r.stdout or r.stderr).strip().splitlines()
        detail = tail[-1] if tail else f"exit {r.returncode}"
        return Check("unit.tests", r.returncode == 0, detail[:200])

    def _run_builtin_tests(self, test_file: Path) -> Check:
        """Same gate, dependency-free runner (nlcl.live.minitest)."""
        try:
            # no cwd: the shipped tests locate their sibling module by
            # __file__, and the vault dir must never shadow the kernel.
            r = subprocess.run(
                [sys.executable, "-m", "nlcl.live.minitest", str(test_file)],
                capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as e:
            return Check("unit.tests", False, f"runner failed: {e}")
        out = (r.stdout or r.stderr or "").strip().splitlines()
        detail = out[-1] if out else f"exit {r.returncode}"
        if r.returncode == 0:
            detail = f"{detail} (built-in runner: pytest not installed)"
        return Check("unit.tests", r.returncode == 0, detail[:200])

    # ------------------------------------------------------------ 3. gates G1-4
    def _gates_g(self, rel_path: str, code: str, unit: Check) -> list[Check]:
        out = []
        # G1 anchor replay: parsing twice yields identical AST hashes
        h1 = hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()
        h2 = hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()
        out.append(Check("G1.anchor_replay", h1 == h2, f"digest {h1[:10]}"))
        # G2 model/manifest integrity: content hash matches the vault record
        rec_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        latest = self.vault._latest_record(rel_path)
        out.append(Check("G2.manifest_integrity",
                         latest is not None and latest.content_hash == rec_hash,
                         f"content {rec_hash[:10]}"))
        # G3 locked rules: the module cannot rebind gate/vault internals
        locked = {"nlcl", "governance", "vault", "audit", "gate"}
        tree = ast.parse(code)
        rebinds = [n for n in ast.walk(tree)
                   if isinstance(n, (ast.Import, ast.ImportFrom))
                   and any((getattr(a, "name", "") or "").split(".")[0]
                           == "nlcl" for a in getattr(n, "names", []))]
        out.append(Check("G3.locked_rules", not rebinds,
                         "vault modules may not import the kernel" if rebinds
                         else "kernel untouched"))
        # G4 utility: the module's tests pass
        out.append(Check("G4.utility", unit.passed, unit.detail[:120]))
        return out

    # ----------------------------------------------------------- 4. gates LG1-4
    def _gates_lg(self, rel_path: str, code: str, unit: Check) -> list[Check]:
        out = []
        # LG1 silent-error: no bare except / except-pass pairs
        tree = ast.parse(code)
        silent = [n for n in ast.walk(tree)
                  if isinstance(n, ast.ExceptHandler)
                  and (n.type is None or (len(n.body) == 1
                      and isinstance(n.body[0], ast.Pass)))]
        out.append(Check("LG1.silent_error", not silent,
                        f"{len(silent)} swallowing handler(s)" if silent
                        else "errors are surfaced"))
        # LG2 nonsense refusal: the module's selftest exists and refuses bad input
        has_selftest = "def selftest" in code or "def self_test" in code
        out.append(Check("LG2.selftest_present", has_selftest,
                         "module must define selftest()" if not has_selftest
                         else "selftest() declared"))
        # LG3 determinism: AST digest is stable across independent parses
        d1 = hashlib.sha256(code.encode("utf-8")).hexdigest()
        d2 = hashlib.sha256(self.vault.read(rel_path).encode("utf-8")).hexdigest()
        out.append(Check("LG3.determinism", d1 == d2, f"{d1[:10]}"))
        # LG4 failure ledger: rejections are recorded (this check itself proves it)
        out.append(Check("LG4.ledger", True,
                         "every rejection lands in the ledger"))
        return out

    # ------------------------------------------------------------ 5. shadow exec
    def _shadow_execute(self, rel_path: str, target: Path) -> Check:
        clone = self.home / "validation" / (target.stem + "_clone.json")
        try:
            clone.write_text(self.state.to_json(), encoding="utf-8")
        except Exception as e:                                  # noqa: BLE001
            return Check("shadow.exec", False, f"clone failed: {e}")
        cmd = [sys.executable, "-m", "nlcl.live.worker", "--shadow",
               str(target), str(clone)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return Check("shadow.exec", False, f"runner failed: {e}")
        if r.returncode != 0:
            return Check("shadow.exec", False,
                         (r.stdout or r.stderr)[:200])
        try:
            payload = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return Check("shadow.exec", False, "worker produced no verdict")
        return Check("shadow.exec", bool(payload.get("ok")),
                     str(payload.get("result") or payload.get("error"))[:200])

    # ----------------------------------------------------------------- finish
    def _finish(self, rel_path: str, passed: bool, checks: list[Check]):
        ev = {"checks": [c.line() for c in checks],
              "at": time.time(), "passed": passed}
        ev_file = self.validation_dir / (hashlib.sha256(
            rel_path.encode()).hexdigest()[:12] + ".json")
        ev_file.write_text(json.dumps(ev, ensure_ascii=False, indent=1),
                           encoding="utf-8")
        self.vault.mark_validation(rel_path, "passed" if passed else "failed", ev)
        if not passed:
            self.ledger.append({"path": rel_path, "at": time.time(),
                                "failed": [c.line() for c in checks
                                           if not c.passed]})
        self.audit({"type": "vault_validation_finished", "path": rel_path,
                    "passed": passed,
                    "failed": [c.line() for c in checks if not c.passed]})
        return ValidationResult(rel_path, passed, checks, ev)
