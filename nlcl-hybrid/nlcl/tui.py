"""The Glass Box console TUI (fixes the audit finding that the only
console surface was a bare `input("> ")`).

A dependency-free ANSI dashboard over agentd's real state: cycle counter,
brain score, devices, anomalies, repairs, HDS profile digest, recent
events.  `nlcl status` prints one frame; `nlcl top` refreshes live (2s)
until Ctrl-C.  Colours degrade cleanly when the terminal says no.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
FG = {"red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
      "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m"}


def _c(code: str, s: str) -> str:
    if not _colours_ok():
        return s
    return code + s + RESET


def _colours_ok() -> bool:
    return (os.environ.get("TERM", "") != "dumb"
            and sys_isatty())


def sys_isatty() -> bool:
    import sys
    return sys.stdout.isatty()


def frame(daemon_status: dict | None = None, logs: list[dict] | None = None,
          width: int = 78) -> str:
    """One dashboard frame as a string (works on any terminal)."""
    w = width
    out = []
    bar = "=" * w
    out.append(_c(BOLD, "NLCL AgentOS — the Glass Box console"))
    out.append(bar)
    if daemon_status:
        st = daemon_status
        ok = _c(FG["green"], "running") if st.get("running") \
            else _c(FG["red"], "stopped")
        out.append(f"agentd     : {ok}  mode={st.get('mode')} "
                   f"cycle={st.get('cycles')} "
                   f"uptime={st.get('uptime_s')}s "
                   f"interval={st.get('interval_s')}s")
        s = st.get("last_score") or {}
        anom = s.get("anomaly")
        anom_s = _c(FG["red"], "ANOMALY") if anom else \
            _c(FG["green"], "nominal")
        out.append(f"brain      : recon_rmse={s.get('recon_rmse', 'n/a')} "
                   f"threshold={s.get('threshold', 'n/a')} "
                   f"expert={s.get('expert_id', 'n/a')} -> {anom_s}")
        fc = s.get("forecast") or {}
        if fc:
            out.append(f"             forecast: load1={fc.get('loadavg1')} "
                       f"cpu_user={fc.get('cpu_user')} "
                       f"mem_used={fc.get('mem_used_frac')}")
        devs = st.get("devices") or {}
        out.append(f"devices    : {len(devs.get('devices', []))} attached, "
                   f"{len(devs.get('recent_events', []))} recent events, "
                   f"{devs.get('scans', 0)} scans")
        for d in devs.get("devices", [])[:6]:
            out.append(_c(DIM, f"             {d.get('addr', '?')} "
                          f"{d.get('vid')}:{d.get('pid')} "
                          f"[{d.get('class', '?')}] {d.get('product', '')}"
                          .rstrip()))
        sh = st.get("selfheal") or {}
        out.append(f"self-heal  : repairs={st.get('repairs')} "
                   f"signals={sh.get('signals_last_cycle') or 'none'}")
        for r in sh.get("repairs_recent", [])[-4:]:
            mark = _c(FG["green"], "OK") if r.get("validated") else \
                _c(FG["yellow"], "?")
            out.append(_c(DIM, f"             [{mark}] {r.get('signal')}: "
                          f"{r.get('action', '')[:52]}"))
        out.append(f"evolution  : {st.get('evolution_runs')} full "
                   f"governance run(s) | boots={st.get('boot_counter', {}).get('boots')}")
    out.append(bar)
    if logs:
        out.append(_c(BOLD, "recent events"))
        for ev in logs[-10:]:
            lvl = ev.get("level", "info")
            col = FG["red"] if lvl == "error" else \
                FG["yellow"] if lvl == "warn" else FG["cyan"]
            out.append(_c(col, f"{ev.get('ts', '')[11:19]} "
                          f"{(ev.get('subsystem', '?') + ':').ljust(11)}"
                          f"{ev.get('event', '')} "
                          f"{json.dumps(ev.get('data', {}), default=str)[:42]}"))
        out.append(bar)
    out.append("commands   : nlcl status | nlcl top | nlcl workbench | "
               "nlcl install-disk /dev/sda | nlcl rebuild | nlcl repl")
    return "\n".join(out)


def clear() -> str:
    return "\033[H\033[2J" if _colours_ok() else ""


def top(refresh_s: float = 2.0, max_frames: int | None = None) -> None:
    """Live view. Talks to the agentd status file (the daemon is a separate
    process — the TUI is a viewer, like top(1))."""
    import sys
    n = 0
    try:
        while max_frames is None or n < max_frames:
            st = read_daemon_status()
            logs = read_recent_logs()
            sys.stdout.write(clear() + frame(st, logs) + "\n")
            sys.stdout.flush()
            if st is None:
                sys.stdout.write("agentd is not running — waiting"
                                 " (start it: rc-service nlcl-agentd start)\n")
            time.sleep(refresh_s)
            n += 1
    except KeyboardInterrupt:
        print()


STATUS_FILE = Path("/var/lib/nlcl/agentd-status.json")


def read_daemon_status() -> dict | None:
    try:
        return json.loads(STATUS_FILE.read_text())
    except (OSError, ValueError):
        return None


def read_recent_logs(n: int = 10) -> list[dict]:
    from .logs import tail_all
    return tail_all(n)


def print_once() -> None:
    print(frame(read_daemon_status(), read_recent_logs()))


if __name__ == "__main__":                       # pragma: no cover
    top()
