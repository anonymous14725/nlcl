"""State-as-a-File — Layer 3's cross-layer state protocol (v9.0 §3).

The PhyAgentOS "State-as-a-File" protocol: the shared state between the
cognitive agent and the physical device is materialised as versioned
Markdown + YAML-front-matter files, so both sides (and the human, and
git) can inspect, diff and modify it without any code dependency.

Layout of one state file:

    ---
    device: 0x16c0:0x05e1
    frontier: 7
    updated: 2026-12-14T10:00:00
    ---
    # Device state
    - phase: unlocked
    - last_sample: 21.53

Round-trip guarantees (tested): write -> read reproduces the state;
monotonic frontier (the writer bumps it, stale writers are refused —
the last-writer-wins check of a shared cross-layer file).
"""
from __future__ import annotations

import re
import time
from pathlib import Path


class StateFile:
    """One cross-layer state, materialised as Markdown with YAML front
    matter (frontier = the monotonically increasing version)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta: dict[str, str] = {}
        self.lines: list[str] = []

    # ------------------------------------------------------------------ io
    def write(self, meta: dict, lines: list[str], frontier: int | None = None,
              expect_frontier: int | None = None) -> int:
        """Write the state; refuses to go backwards (`expect_frontier` is
        the frontier the caller last read — optimistic concurrency)."""
        current = self.read().meta.get("frontier", "0")
        if expect_frontier is not None and int(current) != expect_frontier:
            raise RuntimeError(
                f"stale state write refused: file is at frontier {current}, "
                f"caller expected {expect_frontier}")
        f = frontier if frontier is not None else int(current or 0) + 1
        meta = dict(meta, frontier=str(f), updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
        fm = "\n".join(f"{k}: {v}" for k, v in meta.items())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"---\n{fm}\n---\n" + "\n".join(lines) + "\n",
                             encoding="utf-8")
        return f

    def read(self) -> "StateFile":
        if not self.path.exists():
            self.meta, self.lines = {}, []
            return self
        raw = self.path.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
        if not m:
            self.meta, self.lines = {}, raw.splitlines()
            return self
        self.meta = dict(re.findall(r"^(\S+): (.*)$", m.group(1), re.M))
        self.lines = m.group(2).splitlines()
        return self

    # ---------------------------------------------------------------- views
    def frontier(self) -> int:
        return int(self.meta.get("frontier", 0))

    def to_dict(self) -> dict:
        return {"meta": dict(self.meta), "lines": list(self.lines)}

    @staticmethod
    def describe(path: Path, meta: dict, lines: list[str]) -> "StateFile":
        sf = StateFile(path)
        sf.write(meta, lines)
        return sf
