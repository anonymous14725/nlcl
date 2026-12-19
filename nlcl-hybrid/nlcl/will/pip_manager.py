"""Autonomous Pip Manager — Layer 6 (v9.0 §3, Layer 6; MEMRES-inspired).

The system does not wait for a human to run `pip install`.  Given an
import its generated code needs, the manager:

  1. RESOLVES  the distribution name from a memory of past resolutions
               (import names differ from package names: cv2 ->
               opencv-python) plus a built-in alias table;
  2. PLANS     the exact pip invocation (target = a sandbox dir, never
               the live environment);
  3. INSTALLS  into the sandbox through an injectable runner (tests use
               a fake; production runs `[sys.executable, -m, pip,
               install, --target, sandbox]`);
  4. VERIFIES  by importing the module FROM the sandbox (isolated);
  5. ADMITS    the package (records the sandbox path on sys.path for
               this session) or ROLLS BACK by deleting the sandbox —
               the live environment is never touched.

Every resolution is written to a memory file so the next resolve is one
dictionary hit, and every install/verify/rollback is audited.
"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ALIASES = {
    "cv2": "opencv-python",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "usb": "pyusb",
    "serial": "pyserial",
    "bs4": "beautifulsoup4",
    "yaml": "pyyaml",
    "Crypto": "pycryptodome",
    " cryptography": "cryptography",
    "matplotlib": "matplotlib",
}


@dataclass
class PipPlan:
    import_name: str
    package: str
    version: str | None = None
    target: str = ""
    argv: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"import_name": self.import_name, "package": self.package,
                "version": self.version, "target": self.target,
                "argv": self.argv}


@dataclass
class PipReport:
    import_name: str
    status: str            # resolved | installed | verified | admitted |
                           # rolled-back | failed | offline
    plan: PipPlan | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"import_name": self.import_name, "status": self.status,
                "plan": self.plan.to_dict() if self.plan else None,
                "notes": self.notes}

    def lines(self) -> list[str]:
        out = [f"pip: {self.import_name} -> {self.status}"]
        if self.plan:
            out.append(f"  package: {self.plan.package}"
                       f"{('@' + self.plan.version) if self.plan.version else ''}"
                       f" -> sandbox {self.plan.target}")
        for n in self.notes:
            out.append(f"  {n}")
        return out


class PipManager:
    """Memory-augmented, sandboxed, autonomous installer."""

    def __init__(self, home: Path, runner=None, audit_sink=None):
        self.home = Path(home)
        self.sandbox_root = self.home / "pip-sandbox"
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.home / "pip-memory.jsonl"
        self.memory: dict[str, dict] = self._load_memory()
        self.runner = runner or self._default_runner
        self.audit_sink = audit_sink or (lambda event: None)

    # --------------------------------------------------------------- memory
    def _load_memory(self) -> dict:
        out: dict[str, dict] = {}
        if self.memory_path.exists():
            for ln in self.memory_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("ok"):
                        out[rec["import_name"]] = rec
        return out

    def _remember(self, import_name: str, package: str, ok: bool) -> None:
        rec = {"import_name": import_name, "package": package, "ok": ok,
               "ts": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}
        with self.memory_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if ok:
            self.memory[import_name] = rec
        elif import_name in self.memory:
            del self.memory[import_name]

    # -------------------------------------------------------------- resolve
    def resolve(self, import_name: str) -> str:
        if import_name in self.memory:
            return self.memory[import_name]["package"]
        return ALIASES.get(import_name, import_name.replace("_", "-"))

    def plan(self, import_name: str, version: str | None = None) -> PipPlan:
        pkg = self.resolve(import_name)
        target = str(self.sandbox_root / pkg.replace("/", "_"))
        argv = [sys.executable, "-m", "pip", "install", "--quiet",
                "--target", target]
        argv.append(f"{pkg}=={version}" if version else pkg)
        return PipPlan(import_name, pkg, version, target, argv)

    # -------------------------------------------------------------- install
    def _default_runner(self, argv: list[str]) -> tuple[int, str]:
        """Production runner: real pip into the sandbox dir."""
        try:
            r = subprocess.run(argv, capture_output=True, text=True,
                                timeout=300)
            return r.returncode, (r.stdout + r.stderr)[-2000:]
        except Exception as e:                              # noqa: BLE001
            return 2, f"pip failed to start: {e}"

    def _sandbox_import(self, import_name: str, target: str):
        """Import the module strictly from the sandbox (isolated verify)."""
        if target in sys.path:
            sys.path.remove(target)
        sys.path.insert(0, target)
        try:
            return importlib.import_module(import_name)
        finally:
            sys.path.remove(target)

    def install(self, import_name: str, version: str | None = None) -> PipReport:
        rep = PipReport(import_name=import_name, status="failed")
        plan = self.plan(import_name, version)
        rep.plan = plan
        # Safety Kernel gate: package installation is a risk-class-B
        # action under the `pip` capability (A.6 'unique path'); the
        # kernel must say ALLOW before pip is even resolved.
        from ..governance import enforcement
        try:
            enforcement.gate().require(
                principal="agent",
                action=f"pip install {plan.package}"
                       f"@{plan.version or 'latest'} (sandboxed)",
                capability="pip", risk_class="B",
                resource={"package": plan.package, "target": plan.target})
        except PermissionError as e:
            rep.status = "refused"
            rep.notes.append(f"kernel refused: {e}")
            self.audit_sink({"type": "pip.refused", "import": import_name,
                             "package": plan.package, "reason": str(e)})
            return rep
        # already available in the live environment?
        try:
            importlib.import_module(import_name)
            rep.status = "resolved"
            rep.notes.append("already importable in the live environment — "
                             "sandbox install skipped")
            self._remember(import_name, plan.package, True)
            self.audit_sink({"type": "pip.resolved", "import": import_name,
                             "package": plan.package})
            return rep
        except ImportError:
            pass
        code, output = self.runner(plan.argv)
        if code != 0:
            rep.status = "rolled-back"
            rep.notes.append("pip exited non-zero (offline or unknown package):")
            rep.notes.append(output.strip().splitlines()[-1] if output.strip()
                             else output)
            self._remember(import_name, plan.package, False)
            self.audit_sink({"type": "pip.rollback", "import": import_name,
                             "package": plan.package, "code": code})
            return rep
        rep.status = "installed"
        try:
            mod = self._sandbox_import(import_name, plan.target)
            rep.status = "admitted"
            rep.notes.append(f"verified: imported {getattr(mod, '__name__', import_name)} "
                             f"from the sandbox; admitting for this session")
            sys.path.insert(0, plan.target)
            self._remember(import_name, plan.package, True)
            self.audit_sink({"type": "pip.admitted", "import": import_name,
                             "package": plan.package})
        except ImportError as e:
            shutil.rmtree(plan.target, ignore_errors=True)   # rollback
            rep.status = "rolled-back"
            rep.notes.append(f"verify failed ({e}) — sandbox deleted")
            self._remember(import_name, plan.package, False)
            self.audit_sink({"type": "pip.rollback", "import": import_name,
                             "package": plan.package, "reason": "verify_failed"})
        return rep
