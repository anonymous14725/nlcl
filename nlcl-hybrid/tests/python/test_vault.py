"""test_vault — the only writable place: scoped, gated, recorded, reversible."""
from __future__ import annotations

import pytest

from nlcl.live.vault import CodeVault, VaultError


def _checker(allow=True):
    return lambda author, cap, path: allow


def test_write_is_scoped_and_recorded(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    rec = v.write_file("tools/analyze.py", "def run(s):\n    return 2\n",
                       "evolution/developer", "demo")
    assert rec.content_hash
    assert v.read("tools/analyze.py").startswith("def run")
    assert "tools/analyze.py" in [f["path"] for f in v.list()]


def test_path_escape_refused(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    for bad in ("../escape.py", "parsers/../../x.py", "/etc/evil.py",
                "evil.py", "C:\\\\Windows\\\\evil.py", "parsers/ok/../../x.py"):
        with pytest.raises(VaultError):
            v.write_file(bad, "x = 1", "dev", "test")
    assert v.list() == []                    # nothing was written


def test_only_python_modules(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    with pytest.raises(VaultError):
        v.write_file("tools/evil.sh", "rm -rf /", "dev", "nope")
    with pytest.raises(VaultError):
        v.write_file("tools/evil.exe", "\x00\x01", "dev", "nope")


def test_capability_gate(tmp_path):
    v = CodeVault(tmp_path / "evolved",
                  capability_checker=lambda a, c, p: False)
    with pytest.raises(VaultError):
        v.write_file("tools/x.py", "x = 1", "stranger", "no grant")
    with pytest.raises(VaultError):
        v.create_folder("tools/sub", "stranger", "no grant")


def test_overwrite_keeps_prev_backup(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    v.write_file("rules/r.py", "v = 1\n", "dev", "first")
    v.write_file("rules/r.py", "v = 2\n", "dev", "second")
    assert v.read("rules/r.py") == "v = 2\n"
    prev = v.path_of("rules/r.py").with_suffix(".py.prev")
    assert prev.exists() and prev.read_text() == "v = 1\n"   # reversible


def test_archive_keeps_evidence(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    v.write_file("domains/d.py", "x = 1\n", "dev", "bad module")
    dest = v.archive("domains/d.py", reason="regression")
    assert dest is not None and dest.exists()
    assert "d.py" not in [f["path"].split("/")[-1] for f in v.list()]
    assert "regression" in dest.name or "d.py" in dest.name


def test_validation_and_swap_marks(tmp_path):
    v = CodeVault(tmp_path / "evolved", capability_checker=_checker())
    v.write_file("parsers/p.py", "def run(s):\n    return s\n", "dev", "g")
    v.mark_validation("parsers/p.py", "passed", {"checks": ["static: PASS"]})
    v.mark_swap("parsers/p.py", "canary")
    entry = [f for f in v.list() if f["path"] == "parsers/p.py"][0]
    assert entry["status"] == "passed" and entry["swap"] == "canary"
