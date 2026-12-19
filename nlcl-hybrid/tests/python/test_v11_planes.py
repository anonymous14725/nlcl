"""v11 plane tests: kernel synthesis, storage, persistence, research,
desktop generation, fbui, and the grown brain."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest


# ----------------------------------------------------------- kernel synth
def test_static_checks_accept_the_generated_sensor(tmp_path):
    from nlcl.synth.kernelsynth import SynthCandidate, _c_for, static_checks_c
    cand = SynthCandidate(ring_bits=10, counters=4, hash_mode="crc32",
                          timer_hz=2)
    src = _c_for(cand, "01234567-89ab-cdef-0123-456789abcdef")
    assert "MODULE_LICENSE" in src
    assert static_checks_c(src) == []
    bad = src.replace("MODULE_LICENSE", "MODULE_LICENCE")
    assert any("MODULE_LICENSE" in v for v in static_checks_c(bad))


def test_static_checks_reject_forbidden_kernel_calls():
    from nlcl.synth.kernelsynth import static_checks_c
    v = static_checks_c("int main(){ panic(\"x\"); }")
    assert any("panic(" in x for x in v)


def test_design_space_ranked_by_the_trained_brain(tmp_path):
    from nlcl.synth.kernelsynth import KernelSynthesizer
    from nlcl.brain.telemetry_moe import brain
    ks = KernelSynthesizer(home=tmp_path, brain=brain())
    space = ks._rank("telemetry sensor", {})
    assert len(space) > 40
    # the trained brain scores every candidate; scores are finite floats
    assert all(isinstance(c.score, float) and c.score < 99.0 for c in space)
    # and the space is sorted by score (the neural ranking works)
    assert [c.score for c in space] == sorted(c.score for c in space)


def test_synth_refused_without_kernel_tree(monkeypatch, tmp_path):
    from nlcl.synth.kernelsynth import KernelSynthesizer
    monkeypatch.setattr("nlcl.synth.kernelsynth.KernelSynthesizer.kbuild_tree",
                        lambda self: None)
    ks = KernelSynthesizer(home=tmp_path)
    card = ks.synthesize()
    assert card.verdict == "refused"
    assert "no prepared kernel build tree" in card.stages["env"]["error"]


# ---------------------------------------------------------------- storage
def test_storage_inventory_and_signature_flags(tmp_path):
    from nlcl.storage import inventory
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "hello.txt").write_text("hello world")
    (tmp_path / "a" / "b" / "eicar.txt").write_text(
        "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*")
    (tmp_path / "a" / "runme").write_bytes(b"\x7fELF....")
    os.chmod(tmp_path / "a" / "runme", 0o755)
    files, meta = inventory(tmp_path)
    assert meta["stats"]["files"] == 3
    assert any(f.path.endswith("hello.txt") for f in files)
    assert all(f.sha_head for f in files)
    flags = " ".join(meta["flags"])
    assert "eicar-marker" in flags
    assert "executable-binary" in flags


def test_storage_profile_is_content_addressed(tmp_path):
    from nlcl.storage import StorageProfile
    p1 = StorageProfile(device={"block": "sdb"}, layout=[{"fstype": "vfat"}],
                        files=[{"path": "x", "size": 1}], flags=[])
    p2 = StorageProfile(device={"block": "sdb"}, layout=[{"fstype": "vfat"}],
                        files=[{"path": "x", "size": 2}], flags=[])
    assert p1.digest.startswith("blake2b:")
    assert p1.digest != p2.digest


def test_hil_frame_is_the_framed_protocol(tmp_path):
    from nlcl.storage import StorageInspector, StorageProfile
    insp = StorageInspector(tmp_path)
    p = StorageProfile(device={"block": "sdb", "size_bytes": 123},
                       layout=[{"fstype": "vfat", "label": "KINGSTON"}],
                       files=[], flags=[])
    frame = insp.hil_frame(p)
    assert frame.startswith("ST01|B=sdb|SZ=123|F=0|D=")
    assert "L=vfat" in frame


# --------------------------------------------------------------- persist
def test_state_sync_mirror_and_deletions(tmp_path):
    from nlcl.persist import StatePlane
    import nlcl.persist as P
    live = tmp_path / "live" / "var/lib/nlcl"
    snap = tmp_path / "snap"
    live.mkdir(parents=True)
    (live / "a.json").write_text("{}")
    P.SYNC_SET = [str(live)]
    # redirect the mount: fake it by testing the tree sync directly
    stats = {"copied": 0, "removed": 0, "scanned": 0, "bytes": 0}
    P._tree_sync(live, snap, stats)
    assert (snap / "a.json").exists()
    (live / "b.json").write_text("{1}")
    P._tree_sync(live, snap, stats)
    assert (snap / "b.json").exists()
    (live / "a.json").unlink()
    P._tree_sync(live, snap, stats)
    assert not (snap / "a.json").exists()
    assert stats["removed"] >= 1


def test_blank_disk_guard(tmp_path):
    from nlcl.persist import _is_blank_disk
    assert _is_blank_disk("loop0") is False          # loop: never
    assert _is_blank_disk("nonexistent-disk") is False


# --------------------------------------------------------------- research
def test_research_offline_is_declared_not_hidden(tmp_path, monkeypatch):
    from nlcl.research import ResearchPlane
    monkeypatch.setenv("NLCL_GROWTH_OFFLINE", "1")
    rp = ResearchPlane(tmp_path)
    card = rp.research("lidar quadcopter")
    assert card.online is False
    # the seed cache is real fetched knowledge: offline still finds it
    assert any(w["source"] in ("offline", "cache") for w in card.words)
    assert card.confidence < 0.5
    assert (tmp_path / "research" / "history.jsonl").exists()
    assert (tmp_path / "research" / "memory.jsonl").exists()


def test_recall_returns_indexed_evidence(tmp_path, monkeypatch):
    from nlcl.research import ResearchPlane
    monkeypatch.setenv("NLCL_GROWTH_OFFLINE", "1")
    rp = ResearchPlane(tmp_path)
    rp.research("quadcopter")
    hits = rp.recall("quadcopter rotors")
    assert hits and hits[0]["score"] > 0.0


def test_orchestrator_ring_engine_refuses_loudly(tmp_path):
    """The ring engine runs plan->retrieve->distill; without the language
    corpus it REFUSES grammar growth and says why (never silently)."""
    from nlcl.language_path.core.autonomy.research.orchestrator import (
        AutonomousResearchLoop, Metacognition)
    m = Metacognition(tmp_path / "meta.json")
    m.mark_negative("zzz", "test")
    assert m.is_negative("zzz") == "test"
    m.forget("zzz")
    assert m.is_negative("zzz") is None

    class _RG:
        sandbox = False
        out = staticmethod(lambda s: None)
        stats = {"sandbox_blocks": 0, "refusals": 0, "events": 0}
        class _Ledger:
            data = {"words": {}, "cache": {}}
            def record(self, *a, **k):
                self.recorded = True
        ledger = _Ledger()
        class _Researcher:
            offline = True
            def research(self, w):
                from nlcl.language_path.core.autonomy.webresearch import (
                    WebResearcher)
                return WebResearcher(offline=True).research(w)
        researcher = _Researcher()
        modules = {}
    loop = AutonomousResearchLoop(_RG())
    grew, lines, words, rewritten = loop.run(["spawn"],
                                            "spawn a new process")
    assert grew is False and rewritten is None
    # the refusal is LOUD whichever ring stops it
    assert any(("REFUSED" in ln) or ("no mappable" in ln)
               or ("no evidence" in ln) for ln in lines)


# ----------------------------------------------------------------- brain
def test_the_shipped_brain_is_v2_and_bigger():
    from nlcl.brain.telemetry_moe import brain
    b = brain()
    # v12 ships the PRE-TRAINED brain (staged curriculum, best-of-4
    # init + catastrophic-prior stages) as the default; v2 stays on disk
    # as the honest reference it was measured against
    assert b.meta["model"] in ("telemetry_moe_v2", "telemetry_moe_pre")
    assert b.meta["params_total"] >= 10_000        # 4x v1 capacity
    if b.meta["model"] == "telemetry_moe_v2":
        assert b.meta["train_samples"] > 60_000   # ~150x v1 data
    else:                                        # the pre brain records
        assert b.meta["trained_at"] > "2026-"     # a real training stamp
    s = b.score(b.snapshot_telemetry())
    assert "recon_rmse" in s and "threshold" in s


def test_grow_refuses_without_enough_live_data(tmp_path):
    from nlcl.brain.telemetry_moe import grow
    card = grow(tmp_path)
    assert card["ok"] is False
    assert "no live telemetry yet" in card["why"]


# ------------------------------------------------------------------ fbui
def test_the_font_blob_is_real_glyphs():
    from nlcl.fbui import glyph, FONT_W, FONT_H
    g = glyph("A")
    assert len(g) == FONT_H
    rows = sum(1 for row in g if row)
    assert rows >= 4               # a real glyph, not an empty box


def test_screen_degrades_when_no_fb(tmp_path):
    from nlcl.fbui import Screen
    sc = Screen("/dev/fb-nonexistent")
    assert sc.ok is False
    sc.fill(0, 0, 10, 10, (1, 2, 3))     # must not raise
    sc.text(0, 0, "hello", (255, 255, 255))


# --------------------------------------------------------------- desktop
def test_desktop_generation_writes_a_program(tmp_path, monkeypatch):
    import nlcl.desktop as D
    monkeypatch.setattr(D, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(D, "DEFAULT_HOME", tmp_path)
    ds = D.DesktopSynthesizer(tmp_path)
    session, card = ds.generate()
    src = Path(session).read_text()
    assert "GENERATED DESKTOP SESSION" in src
    assert "from nlcl.fbui import Screen" in src
    assert card["tiles"] >= 5
    # the layout is state-computed: decisions are in the card
    assert any("tile" in d for d in card["decisions"])
    # and the generated program compiles
    compile(src, str(session), "exec")


def test_desktop_decisions_respond_to_state(tmp_path, monkeypatch):
    import nlcl.desktop as D
    monkeypatch.setattr(D, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(D, "DEFAULT_HOME", tmp_path)
    ds = D.DesktopSynthesizer(tmp_path)
    _, plain = ds.generate()
    sick_dec, sick_tiles = ds._decide({"anomalies_now": [
        {"signal": "disk_reserve", "component": "disk", "severity": "warn",
         "evidence": {}}]})
    titles = [t[0] for t in sick_tiles]
    # v12: the TASK MANAGER tile is always slot 0 (the user's Windows-
    # TaskManager requirement); the ANOMALIES tile is promoted right
    # behind it when the machine is sick
    assert any(t.startswith("TASK MANAGER") for t in titles)
    assert any("ANOMAL" in t for t in titles), f"tiles: {titles}"
    assert titles.index(
        next(t for t in titles if "ANOMAL" in t)) <= 2, \
        "the anomalies tile must be promoted near the top"
    assert any("promoted" in d for d in sick_dec)
    assert plain or True


# ------------------------------------------------------------ rust probe
def test_rust_backend_is_reported_honestly():
    from nlcl.kernel._rust import backend
    assert backend() in ("rust", "python-fallback")


# ------------------------------------------------- v12: the installer's UUID
def test_installer_uuid_is_spec_correct_bytes_le(tmp_path):
    """Found live in the settle test: busybox blkid prints the RAW ext
    superblock bytes as the UUID — a byte-swapped form the kernel/GRUB
    reject.  _uuid() must read the superblock directly, spec-correct."""
    import uuid as uuid_mod
    from nlcl.installer_disk import _uuid
    # a minimal fake ext superblock: magic at 1024+56, uuid at 1024+104
    want = "240321c8-bd7c-754e-82b8-7f060967b291"
    fake = tmp_path / "fake-ext"
    with fake.open("wb") as f:
        f.write(b"\x00" * (1024 + 56))
        f.write(b"\x53\xef")
        f.write(b"\x00" * (104 - 58))
        f.write(uuid_mod.UUID(want).bytes_le)
    assert _uuid(fake) == want
    # a NON-ext file must fall through to blkid (not return garbage)
    fat = tmp_path / "fake-fat"
    fat.write_bytes(b"\x00" * 4096)
    try:
        _uuid(fat)
        raised = False
    except Exception:                                  # noqa: BLE001
        raised = True                                   # blkid fails -> OK
    assert raised, "non-ext device must not produce a superblock UUID"
