"""test_boot — fail-closed boot: bad config, tampered chain, probe failure, recovery."""
from __future__ import annotations

from pathlib import Path

import pytest

from nlcl.boot.config_loader import load_config, write_default_configs
from nlcl.boot.bootloader import boot
from nlcl.boot.audit_replay import replay_audit
from nlcl.boot.state_recovery import recover_state
from nlcl.shared.models import SafeModeReason


def _config(tmp_path, profile="mid"):
    home = tmp_path / "home"
    paths = {p.stem: p for p in write_default_configs(home / "profiles")}
    cfg = paths[profile]
    # isolate the audit chain AND the per-install secret per test (the
    # two backends hash differently: a chain written by one cannot be
    # re-verified by the other, by design)
    text = cfg.read_text(encoding="utf-8").replace(
        'audit_chain_path = ".nlcl/audit.jsonl"',
        f'audit_chain_path = "{(tmp_path / "audit.jsonl").as_posix()}"')
    text = text.replace('home = ".nlcl"',
                        f'home = "{(tmp_path / "home").as_posix()}"')
    text = text.replace('state_dir = ".nlcl/state"',
                        f'state_dir = "{(tmp_path / "state").as_posix()}"')
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_boot_ok(tmp_path):
    result = boot(_config(tmp_path))
    assert result.ok, result.safe_mode_reason
    assert result.pipeline is not None


def test_bad_config_fail_closed(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("not [ valid toml {{{", encoding="utf-8")
    result = boot(bad)
    assert not result.ok
    assert result.safe_mode_reason == SafeModeReason.BAD_CONFIG


def test_audit_chain_tamper_refuses_boot(tmp_path, rust):
    # the per-install key this boot will load (never a shipped one)
    from nlcl.boot.secrets import ensure_audit_signing_key
    key = ensure_audit_signing_key(tmp_path / "home")
    path = str(tmp_path / "audit.jsonl")
    chain = rust.PyAuditChain.open(path, key)
    chain.append({"candidate_digest": "d1", "verdict": "admitted"})
    # tamper: rewrite the leaf body but keep the old (now invalid) signature
    import json as _json
    raw = Path(path).read_text().splitlines()
    rec = _json.loads(raw[0])
    rec["leaf"]["candidate_digest"] = "d2"      # body changed, signature kept
    Path(path).write_text(_json.dumps(rec, separators=(",", ":")) + "\n", encoding="utf-8")
    # a config pointing at the tampered chain, home where the key lives
    # (TOML basic strings treat '\' as an escape start; as_posix() avoids it)
    cfg = tmp_path / "custom.toml"
    cfg.write_text(f'[nlcl]\naudit_chain_path = "{Path(path).as_posix()}"\n'
                   'audit_signing_key_hex = ""\n'
                   f'state_dir = "{(tmp_path / "state").as_posix()}"\n'
                   f'home = "{(tmp_path / "home").as_posix()}"\n'
                   'profile = "mid"\n', encoding="utf-8")
    result = boot(cfg)
    assert not result.ok
    assert result.safe_mode_reason == SafeModeReason.AUDIT_CHAIN_INVALID


def test_shipped_demo_key_refuses_boot(tmp_path):
    """External-review finding #1: the '42'*32 demo key is banned — a
    config carrying it is a hard boot failure (BAD_CONFIG), because
    anyone with the repo could forge audit leaves with it."""
    cfg = tmp_path / "weak.toml"
    cfg.write_text(
        f'[nlcl]\naudit_chain_path = "{(tmp_path / "audit.jsonl").as_posix()}"\n'
        'audit_signing_key_hex = "42424242424242424242424242424242'
        '42424242424242424242424242424242"\n'
        f'home = "{(tmp_path / "home").as_posix()}"\n'
        f'state_dir = "{(tmp_path / "state").as_posix()}"\n'
        'profile = "mid"\n', encoding="utf-8")
    result = boot(cfg)
    assert not result.ok
    assert result.safe_mode_reason == SafeModeReason.BAD_CONFIG


def test_boot_generates_per_install_key(tmp_path):
    """Empty key in config -> boot creates ONE per-install key file and
    reuses it, never a repo-shipped constant."""
    from nlcl.boot.secrets import ensure_audit_signing_key, KNOWN_DEMO_KEY
    assert boot(_config(tmp_path)).ok
    key_file = tmp_path / "home" / "secrets" / "audit_signing_key.hex"
    assert key_file.exists()
    first = key_file.read_text().strip()
    assert len(first) == 64 and first != KNOWN_DEMO_KEY
    # second boot REUSES the same identity (chain stays verifiable)
    assert boot(_config(tmp_path)).ok
    assert key_file.read_text().strip() == first
    assert ensure_audit_signing_key(tmp_path / "home") == first


def test_audit_replay_helper(rust, tmp_path):
    from nlcl.boot.secrets import ensure_audit_signing_key
    path = str(tmp_path / "audit.jsonl")
    ch = rust.PyAuditChain.open(path, ensure_audit_signing_key(tmp_path))
    ch.append({"verdict": "admitted"})
    ok, err = replay_audit(ch)
    assert ok and err is None


def test_state_recovery_roundtrip(tmp_path, rust):
    sm = rust.PySnapshotManager(str(tmp_path / "snaps"))
    sm.save({"agent_id": "00000000-0000-0000-0000-000000000000",
             "seq": 3, "content_hash": "x", "state": {"entities": {}},
             "created_at": "now"})
    state = recover_state(str(tmp_path), snapshot_manager=sm)
    assert state is not None and state.get("seq") == 3


def test_boot_probe_fail_enters_safe_mode(tmp_path, monkeypatch):
    from nlcl.boot import health_probe
    monkeypatch.setattr(health_probe, "probe_language_path", lambda _p: False)
    result = boot(_config(tmp_path))
    assert not result.ok
    assert result.safe_mode_reason == SafeModeReason.HEALTH_PROBE_FAILED


def test_config_profiles(tmp_path):
    for profile in ("default", "low", "mid", "high", "max"):
        cfg = load_config(_config(tmp_path, profile))
        assert cfg.tier in ("low", "mid", "high", "max")
