"""test_boot_v2 — POST, the login gate, the tool plane, and "run it" FOR REAL.

The embodiment promise from the architecture docs is tested end to end:
  - boot refuses without an installed account (fail-closed)
  - boot succeeds with one and reports the real hardware
  - the pipeline's RUN op dispatches through the tool plane
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nlcl.boot.bootloader import boot
from nlcl.boot.config_loader import write_default_configs
from nlcl.boot.installer import install
from nlcl.security.accounts import UserStore


def _config(tmp_path, profile="mid"):
    paths = {p.stem: p for p in write_default_configs(
        tmp_path / "profiles")}
    cfg = paths[profile]
    text = cfg.read_text(encoding="utf-8").replace(
        'audit_chain_path = ".nlcl/audit.jsonl"',
        f'audit_chain_path = "{(tmp_path / "audit.jsonl").as_posix()}"')
    text = text.replace('home = ".nlcl"', f'home = "{(tmp_path / "home").as_posix()}"')
    text = text.replace('state_dir = ".nlcl/state"',
                        f'state_dir = "{(tmp_path / "state").as_posix()}"')
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_boot_refuses_without_account(tmp_path):
    cfg = _config(tmp_path)
    result = boot(cfg, require_auth=True, username="mahdi", password="whatever",
                  auth_home=tmp_path / "home")
    assert not result.ok
    assert result.safe_mode_reason.value == "auth_required"
    assert result.post_lines                 # the POST still ran and is shown


def test_boot_succeeds_with_login(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    install(tmp_path / "home", interactive=False, username="mahdi",
            password="correct-horse-battery")
    cfg = _config(tmp_path)
    result = boot(cfg, require_auth=True, username="mahdi",
                  password="correct-horse-battery", start_live=False,
                  auth_home=tmp_path / "home")
    assert result.ok, result.safe_mode_reason
    assert result.user == "mahdi"
    assert result.hardware_tier in ("low", "mid", "high", "max")
    assert result.tools is not None
    assert len(result.tools["registry"].tools) > 5
    assert any("cpu" in ln.lower() for ln in result.post_lines)


def test_boot_wrong_password_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    install(tmp_path / "home", interactive=False, username="mahdi",
            password="correct-horse-battery")
    cfg = _config(tmp_path)
    result = boot(cfg, require_auth=True, username="mahdi",
                  password="WRONG", auth_home=tmp_path / "home")
    assert not result.ok
    assert result.safe_mode_reason.value == "auth_required"


def test_run_it_actually_runs(tmp_path, monkeypatch):
    """'create an object game' then 'run it' produces real artefacts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NLCL_HOME", str(tmp_path))
    install(tmp_path / "home", interactive=False, username="mahdi",
            password="correct-horse-battery")
    cfg = _config(tmp_path)
    result = boot(cfg, require_auth=True, username="mahdi",
                  password="correct-horse-battery", start_live=False,
                  auth_home=tmp_path / "home")
    assert result.ok
    p = result.pipeline
    out = []
    for line in ("create an object game",):
        out += p.process(line)
    assert any("created game object" in ln for ln in out)
    out = p.process("run it")
    joined = "\n".join(out)
    assert "domain.run" in joined                       # the tool ran
    assert any("generated" in ln or "artefacts" in ln
               for ln in out), out
    build_dir = Path(tmp_path / "home" / "build" / "game")
    files = list(build_dir.rglob("*")) if build_dir.exists() else []
    assert any(f.name == "preview.html" for f in files), "no preview.html"
    assert any(f.suffix == ".cs" for f in files), "no Unity scripts"


def test_show_the_state_after_tools_attached(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NLCL_HOME", str(tmp_path))
    install(tmp_path / "home", interactive=False, username="mahdi",
            password="correct-horse-battery")
    cfg = _config(tmp_path)
    result = boot(cfg, require_auth=True, username="mahdi",
                  password="correct-horse-battery", start_live=False,
                  auth_home=tmp_path / "home")
    p = result.pipeline
    p.process("create a knight hero")
    out = p.process("show the state")
    assert any("hero" in ln for ln in out)
