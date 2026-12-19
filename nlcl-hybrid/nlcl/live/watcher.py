"""The FileWatcher (LSME §5.2): polling watcher, cross-platform by design.

inotify is Linux-only; a short-interval poll of mtimes/sizes works everywhere
(including Windows), needs no privileges, and cannot miss the quiet write
pattern of the vault itself.  Events are debounced per path.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from .vault import FileEvent


class FileWatcher:
    def __init__(self, root: Path | str, on_change, interval: float = 0.4):
        self.root = Path(root)
        self.on_change = on_change
        self.interval = interval
        self._snap: dict[str, tuple[float, int]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._debounce: dict[str, float] = {}
        self._first = True

    # ------------------------------------------------------------- snapshots
    def _scan(self) -> dict[str, tuple[float, int]]:
        snap: dict[str, tuple[float, int]] = {}
        if not self.root.is_dir():
            return snap
        for f in self.root.rglob("*"):
            if not f.is_file() or f.name.endswith((".tmp", ".prev")):
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            snap[str(f.relative_to(self.root).as_posix())] = (st.st_mtime, st.st_size)
        return snap

    def _emit(self, rel: str, kind: str) -> None:
        last = self._debounce.get(rel, 0.0)
        if kind == "modified" and time.time() - last < 0.05:
            return
        self._debounce[rel] = time.time()
        try:
            self.on_change(FileEvent(rel, kind))
        except Exception:                                       # noqa: BLE001
            pass                                             # watcher never dies

    # ---------------------------------------------------------------- loop
    def step(self) -> list[FileEvent]:
        """One scan; used directly by tests and by the workbench tick."""
        events: list[FileEvent] = []
        snap = self._scan()
        if not self._first:
            for rel, meta in snap.items():
                if rel not in self._snap or self._snap[rel] != meta:
                    events.append(FileEvent(rel,
                                  "created" if rel not in self._snap else "modified"))
            for rel in self._snap:
                if rel not in snap:
                    events.append(FileEvent(rel, "deleted"))
        self._snap = snap
        self._first = False
        for e in events:
            self._emit(e.rel_path, e.kind)
        return events

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.step()
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._first = True
        self._snap = self._scan()
        self._first = False
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="nlcl-vault-watcher")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
