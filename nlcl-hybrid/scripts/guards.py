"""The CI guards, runnable locally: `make guard` / `python scripts/guards.py`.

Fails (exit 1) when any of the review-era regressions reappear:
  1. a shipped signing-key VALUE in configs or source (the `"42"*32`
     root-of-trust finding);
  2. a committed per-install key file (secrets must never ship);
  3. the `#![forbid(unsafe_code)]` claim going missing from the Rust core.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def guard_shipped_keys() -> list[str]:
    bad: list[str] = []
    pattern = re.compile(
        r'(audit_signing_key_hex|seed_hex)\s*=\s*"4242', re.IGNORECASE)
    for base in (ROOT / "nlcl", ROOT / "crates"):
        for f in base.rglob("*"):
            if f.is_file() and f.suffix in (".toml", ".py"):
                if pattern.search(f.read_text(encoding="utf-8",
                                               errors="replace")):
                    bad.append(str(f.relative_to(ROOT)))
    return bad


def guard_committed_secrets() -> list[str]:
    """Key files under runtime homes are fine (that IS the design); a key
    file that would SHIP (git-tracked) is the failure."""
    hits: list[str] = []
    for p in ROOT.rglob("audit_signing_key.hex"):
        rel = str(p.relative_to(ROOT))
        if any(part in (".git", ".venv", "target", "__pycache__",
                        ".pytest_cache") for part in p.parts):
            continue
        if part_runtime_home(rel):
            continue                     # .nlcl* = runtime state, gitignored
        hits.append(rel)
    return hits


def part_runtime_home(rel: str) -> bool:
    return rel.startswith(".nlcl") or "/.nlcl" in rel


def guard_forbid_unsafe() -> bool:
    lib = ROOT / "crates" / "nlcl-core" / "src" / "lib.rs"
    if not lib.exists():                     # no Rust checkout: nothing to check
        return True
    return "forbid(unsafe_code)" in lib.read_text(encoding="utf-8")


def main() -> int:
    failures = 0

    bad_keys = guard_shipped_keys()
    print("shipped-key guard:      ",
          "FAIL " + ", ".join(bad_keys) if bad_keys else "clean")
    failures += bool(bad_keys)

    secrets = guard_committed_secrets()
    print("committed-secrets guard:",
          "FAIL " + ", ".join(secrets) if secrets else "clean")
    failures += bool(secrets)

    forbid_ok = guard_forbid_unsafe()
    print("forbid(unsafe_code)     :",
          "present" if forbid_ok else "MISSING from nlcl-core/src/lib.rs")
    failures += not forbid_ok

    if failures:
        print(f"{failures} guard(s) failed")
        return 1
    print("all guards clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
