"""NLCL structured logging — real JSONL logs written INSIDE the system.

Every subsystem (agentd, hotplug, selfheal, selfbuild, installer, HDS)
writes machine-readable JSONL records to /var/log/nlcl/ (or $NLCL_LOG_DIR
when set, so tests never touch /var).  Records are one-JSON-per-line with:

  { "ts": ISO-8601, "seq": monoton, "subsystem": ..., "event": ...,
    "level": info|warn|error, "data": {...} }

Rotation: each file is rotated at max_bytes (default 2 MiB), keeping
`backups` old copies (.1, .2, ...).  This module is stdlib-only and
crash-safe: a failing log write NEVER crashes the caller (the failure is
reported once to stderr).

This is the fix for the audit finding "no in-system logging": the OS now
records everything it does, in files the user can read, tail and audit.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = os.environ.get("NLCL_LOG_DIR", "/var/log/nlcl")
MAX_BYTES = 2 * 1024 * 1024
BACKUPS = 3

_lock = threading.Lock()
_seq = 0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class JsonlLogger:
    """Append-only JSONL writer with size-based rotation."""

    def __init__(self, path: Path, max_bytes: int = MAX_BYTES,
                 backups: int = BACKUPS, echo: bool = False):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.backups = backups
        self.echo = echo
        self._local = threading.Lock()

    def _rotate_if_needed(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                for i in range(self.backups - 1, 0, -1):
                    src = self.path.with_suffix(f".{i}")
                    if src.exists():
                        src.replace(self.path.with_suffix(f".{i + 1}"))
                self.path.replace(self.path.with_suffix(".1"))
        except OSError:
            pass                                    # rotation is best-effort

    def write(self, record: dict) -> None:
        global _seq
        with _lock:
            _seq += 1
            seq = _seq
        rec = {"ts": _now_iso(), "seq": seq, **record}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        try:
            with self._local:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed()
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
                try:
                    # shared system logs on a single-user OS: the agent
                    # (root) creates them, desktop-user CLIs append to them
                    os.chmod(self.path, 0o666)
                except OSError:
                    pass
        except PermissionError:
            # unprivileged CLI cannot append to the agent's log file —
            # mirror the record to /tmp instead of failing noisily
            # (found in the phase-1 VM run: `nlcl storage` as the user
            # spammed 'Permission denied' for every log line)
            try:
                fb = Path("/tmp/nlcl-logs")
                fb.mkdir(parents=True, exist_ok=True)
                with (fb / self.path.name).open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        except OSError as e:
            print(f"[nlcl-logs] write failed: {e}", file=sys.stderr)
        if self.echo:
            try:
                lvl = rec.get("level", "info")
                print(f"[{rec.get('subsystem', 'sys')}] {rec.get('event', '')} "
                      + (json.dumps(rec.get("data", {}), default=str)[:200]
                         if rec.get("data") else ""), file=sys.stderr)
                _ = lvl
            except Exception:                           # noqa: BLE001
                pass


class SubsystemLogger:
    """A named logger bound to one subsystem; the object every plane uses."""

    def __init__(self, subsystem: str, directory: str | Path = DEFAULT_DIR):
        self.subsystem = subsystem
        self.dir = Path(directory)
        self.events = JsonlLogger(self.dir / "events.jsonl")
        self.cycles = JsonlLogger(self.dir / "cycles.jsonl")
        self.alerts = JsonlLogger(self.dir / "alerts.jsonl")

    def log(self, file_logger: JsonlLogger, level: str, event: str,
            data: dict | None = None) -> None:
        file_logger.write({"subsystem": self.subsystem, "level": level,
                           "event": event, "data": data or {}})

    def info(self, event: str, data: dict | None = None,
             where: str = "events") -> None:
        self.log(self.events if where == "events"
                 else self.cycles if where == "cycles" else self.alerts,
                 "info", event, data)

    def warn(self, event: str, data: dict | None = None,
             where: str = "events") -> None:
        self.log(self.events if where == "events"
                 else self.cycles if where == "cycles" else self.alerts,
                 "warn", event, data)

    def error(self, event: str, data: dict | None = None) -> None:
        self.alerts.write({"subsystem": self.subsystem, "level": "error",
                          "event": event, "data": data or {}})

    def cycle(self, event: str, data: dict | None = None) -> None:
        self.log(self.cycles, "info", event, data)

    # -------------------------------------------------------------- helpers
    def tail(self, n: int = 50, which: str = "events") -> list[dict]:
        p = {"events": self.events.path, "cycles": self.cycles.path,
             "alerts": self.alerts.path}[which]
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for ln in lines[-n:]:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out


_registry: dict[str, SubsystemLogger] = {}


def get_logger(subsystem: str,
               directory: str | Path | None = None) -> SubsystemLogger:
    """Process-wide logger registry (one file handle set per subsystem)."""
    d = str(directory or DEFAULT_DIR)
    key = f"{subsystem}@{d}"
    with _lock:
        if key not in _registry:
            _registry[key] = SubsystemLogger(subsystem, d)
        return _registry[key]


def tail_all(n: int = 200, directory: str | Path | None = None) -> list[dict]:
    """Recent records across all log files, sorted by timestamp (for the
    Workbench 'logs' view)."""
    d = Path(directory or DEFAULT_DIR)
    out: list[dict] = []
    for p in sorted(d.glob("*.jsonl")):
        try:
            for ln in p.read_text(encoding="utf-8").splitlines()[-n:]:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    continue
        except OSError:
            continue
    out.sort(key=lambda r: r.get("ts", ""))
    return out[-n:]


def uptime_seconds() -> float:
    """System uptime from /proc/uptime (0.0 elsewhere)."""
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


def boot_epoch() -> float:
    return time.time() - uptime_seconds()
