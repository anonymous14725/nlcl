"""Regression (v11.1): the persistence sync plane.

Found live in the phase-1 VM functional test: `StatePlane.sync_now()`
built its destination with `MOUNT / s.strip("/")` where `s` is a
PosixPath — every sync (boot hook, shutdown hook, agentd mirror thread)
died with AttributeError, silently. Nothing ever reached the NLCL_STATE
volume.

This test runs the real sync_now() against a fake mounted volume and
asserts the SYNC_SET trees and the generation marker actually land on it.
"""
from __future__ import annotations

import json
from pathlib import Path


def test_sync_now_copies_trees_into_the_volume(tmp_path, monkeypatch):
    from nlcl import persist

    live = tmp_path / "live"
    (live / "var/lib/nlcl/state").mkdir(parents=True)
    (live / "var/lib/nlcl/state/hello.txt").write_text("state-data")
    (live / "var/log/nlcl").mkdir(parents=True)
    (live / "var/log/nlcl/events.jsonl").write_text(json.dumps({"e": 1}) + "\n")

    monkeypatch.setattr(persist, "SYNC_SET",
                        [str(live / "var/lib/nlcl"),
                         str(live / "var/log/nlcl")])
    mount = tmp_path / "mount"
    mount.mkdir()
    monkeypatch.setattr(persist, "MOUNT", mount)

    plane = persist.StatePlane()
    plane.mounted = True
    card = plane.sync_now()

    assert card.get("ok"), f"sync_now failed: {card}"
    dst = mount / (live / "var/lib/nlcl/state/hello.txt").relative_to("/")
    assert dst.read_text() == "state-data", \
        "the state tree never reached the volume"
    log = mount / (live / "var/log/nlcl/events.jsonl").relative_to("/")
    assert log.exists(), "the log tree never reached the volume"
    assert (mount / "generation.txt").read_text().strip() == \
        persist.GENERATION, "wrong generation marker"
    # incremental re-sync with no changes must stay clean and ok
    card2 = plane.sync_now()
    assert card2["ok"] and card2["copied"] == 0
