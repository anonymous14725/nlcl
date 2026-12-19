"""The GENERATED DESKTOP (v11 — limitation removal #6a).

v10 shipped "the Workbench + TUI, not a generated desktop". v11 generates
one: at boot (and on `nlcl desktop regenerate`) the desktop synthesizer

  1. reads the LIVE system state (daemon status, brain scores, devices,
     anomalies, synthesized kernel modules, research memories, storage
     profiles, uptime, boot id)
  2. EMITS a real Python program — desktop_session.py — whose layout is
     COMPUTED from that state: tile count, ordering, sizes, colors and
     priority positions are decisions the synthesizer makes from the
     live data, so the desktop it writes today differs from the one it
     will write when the machine is sick, or has new devices, or has
     admitted a new kernel module
  3. RUNS it as a supervised subprocess (python3, real fbui runtime,
     real /dev/fb0 bytes, real /dev/input mouse)
  4. VERIFIES it: process alive + heartbeat file advancing; a session
     that cannot prove itself is stopped and the console falls back to
     getty automatically (the console is never lost)
  5. ADMITS it: the generated source + its decisions land in the build
     history — inspectable, diffable, auditable

This is creative UI synthesis the honest way: the OS writes its own
interface code, runs it, proves it, and logs every decision.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .logs import get_logger

DEFAULT_HOME = Path("/var/lib/nlcl")
BUILD_DIR = DEFAULT_HOME / "builds" / "desktop"
HEARTBEAT = Path("/run/nlcl-desktop.heartbeat")

# The generated program. @@TOKENS@@ are substituted by the synthesizer;
# every other brace in this text is literal Python.
SESSION_TEMPLATE = '''#!/usr/bin/env python3
# NLCL AgentOS v11 - GENERATED DESKTOP SESSION
# generated_at: @@GENERATED_AT@@
# generator: nlcl/desktop.py (spec -> emit -> run -> verify -> admit)
# layout decisions computed from live state:
#   @@DECISIONS@@
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "@@SITE_PATH@@")
from nlcl.fbui import Screen, Input

STATUS_FILE = "@@STATUS_FILE@@"
HEARTBEAT = "@@HEARTBEAT@@"
BG = (12, 14, 20)
FG = (228, 230, 238)
GREY = (120, 124, 138)
GREEN = (74, 178, 106)
RED = (212, 80, 70)
TILES = @@TILES@@
@@TILE_CODE@@


def read_status():
    try:
        return json.loads(Path(STATUS_FILE).read_text())
    except Exception:
        return {}


def top_procs(n=5):
    """The REAL task-manager rows: /proc every frame, cpu ticks + RSS."""
    rows = []
    try:
        names = __import__('os').listdir('/proc')
    except OSError:
        return rows
    for d in names:
        if not d.isdigit():
            continue
        try:
            stat = open(f'/proc/{d}/stat').read()
            tail = stat.rsplit(') ', 1)[1].split()
            utime, stime = int(tail[11]), int(tail[12])
            rss = int(tail[21]) * 4096
            try:
                comm = open(f'/proc/{d}/comm').read().strip()[:10]
            except OSError:
                comm = '?'
            rows.append((utime + stime, d, comm, rss))
        except (OSError, IndexError, ValueError):
            continue
    rows.sort(reverse=True)
    out = []
    for ticks, pid, comm, rss in rows[:n]:
        mb = rss // 1048576
        out.append(f"{comm:10} pid {pid:>6}  cpu {ticks:>6}  mem {mb}M")
    return out


def fmt_up(sec):
    sec = int(sec or 0)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 \\
        else f"{sec // 60}m{sec % 60:02d}s"


def draw(sc, mx, my, btn, n):
    s = read_status()
    sc.fill(0, 0, sc.w, sc.h, BG)
    # title bar
    sc.fill(0, 0, sc.w, 28, (18, 20, 28))
    sc.text(10, 6, "NLCL AgentOS 12.0 - generated desktop", FG)
    boots = (s.get("boot_counter") or {}).get("boots", 1)
    sc.text(sc.w - 560, 6, f"boot #{boots}  up {fmt_up(s.get('uptime_s'))}", GREY)
    # v12: the settle banner — the auto-installer state, always visible
    se = s.get("settle") or {}
    g = s.get("guardian") or {}
    se_state = str(se.get("state", "?"))
    if se_state in ("installed", "already-installed"):
        banner = f"settle: INSTALLED on {se.get('target', 'disk')} - reboot to boot from it"
        col = GREEN
    elif se_state in ("installing", "cooldown"):
        banner = f"settle: INSTALLING onto {se.get('target', '?')}..."
        col = (222, 168, 60)
    elif se_state == "waiting":
        nb = len(se.get("blockers") or [])
        banner = f"settle: waiting for a BLANK disk ({nb} reason(s))"
        col = GREY
    elif se_state == "blocked":
        banner = "settle: blocked - see nlcl settle status"
        col = RED
    else:
        banner = f"settle: {se_state}"
        col = GREY
    gb = f"guardian: {g.get('state', '?')}"
    if g.get("blockers_n"):
        gb += f" ({g.get('blockers_n')} blocked)"
    sc.text(sc.w - 280, 6, gb, GREEN if not g.get("blockers_n") else RED)
    if sc.w > 1200:
        sc.text(sc.w // 2 - 220, 6, banner[:52], col)
    # brain panel (left)
    y = 40
    pw = sc.w // 2 - 20
    sc.panel(12, y, pw, 118, "THE BRAIN (trained MoE)")
    b = s.get("brain") or {}
    ls = s.get("last_score") or {}
    sc.text(24, y + 24, f"model   {b.get('model', '?')}", FG)
    sc.text(24, y + 40, f"params  {b.get('params', '?')}  experts {b.get('experts', '?')}", FG)
    rmse = ls.get("recon_rmse")
    thr = ls.get("threshold") or 1.0
    if isinstance(rmse, (int, float)):
        sc.text(24, y + 56, f"recon RMSE {rmse:.3f}  (p99 threshold {thr:.3f})", FG)
        anomaly = bool(ls.get("anomaly"))
        sc.bar(24, y + 78, pw - 24, min(1.0, rmse / (thr * 2)),
               GREEN if not anomaly else RED)
        sc.badge(12 + pw - 110, y + 5, "ANOMALY" if anomaly else "NOMINAL",
                 not anomaly)
    # autonomy panel (right)
    x2 = sc.w // 2 + 8
    sc.panel(x2, y, pw, 118, "AUTONOMY (agentd)")
    sc.text(x2 + 12, y + 24, f"cycle {s.get('cycles', 0)}  interval {s.get('interval_s', '?')}s", FG)
    sc.text(x2 + 12, y + 40, f"repairs {s.get('repairs', 0)}  evolution runs {s.get('evolution_runs', 0)}", FG)
    an = s.get("anomalies_now") or []
    sc.text(x2 + 12, y + 56, f"live anomalies {len(an)}  events {len(s.get('events_recent', []))}", FG)
    ev = s.get("events_recent") or []
    for i, e in enumerate(ev[-3:]):
        k = (e or {}).get("kind", "?")
        sc.text(x2 + 12, y + 78 + i * 16, f"event: {k}", GREY)
    # state tiles
    y2 = y + 130
    hh = sc.h - y2 - 46
    if TILES > 0:
        tw = (sc.w - 24 - 12 * (TILES - 1)) // TILES
        for i in range(TILES):
            x = 12 + i * (tw + 12)
            title, lines, accent = TILES_LIST[i]
            sc.panel(x, y2, tw, hh, title, accent=accent)
            yy = y2 + 24
            if title.startswith("TASK MANAGER"):
                # the v12 live rows: recomputed from /proc EVERY frame
                live = top_procs(4)
                guard = s.get("guardian") or {}
                se = s.get("settle") or {}
                rows = ([f"guardian {guard.get('state', '?')}"
                         + (f"  blocked {guard.get('blockers_n')}"
                            if guard.get("blockers_n") else ""),
                        f"settle  {str(se.get('state', '?'))[:18]}"]
                        + live)
                for ln in rows:
                    sc.text(x + 10, yy, ln[: max(6, (tw - 20) // 9)], FG)
                    yy += 18
                continue
            for ln in lines:
                sc.text(x + 10, yy, ln[: max(6, (tw - 20) // 9)], FG)
                yy += 18
    # status bar + mouse cursor
    sc.fill(0, sc.h - 34, sc.w, 34, (18, 20, 28))
    sc.text(10, sc.h - 30, f"frame {n}  mouse {mx},{my} btn={btn}  "
            f"{time.strftime('%H:%M:%S')}", GREY)
    sc.text(sc.w - 430, sc.h - 30,
            "consoles: tty2 tty3 | this surface is generated by the OS", GREY)
    cx, cy = min(sc.w - 5, max(0, mx)), min(sc.h - 5, max(0, my))
    sc.fill(cx, cy, 4, 4, (255, 255, 255))
    sc.fill(cx, cy, 2, 2, (0, 0, 0))


def main():
    sc = Screen()
    if not sc.ok:
        sys.stderr.write("no framebuffer available\\n")
        return 3
    inp = Input()
    n = 0
    while True:
        mx, my, btn = inp.poll()
        draw(sc, mx, my, btn, n)
        n += 1
        try:
            Path(HEARTBEAT).write_text(
                json.dumps({"n": n, "ts": round(time.time(), 2)}))
        except OSError:
            pass
        time.sleep(1.0)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _status_dict(home: Path) -> dict:
    try:
        return json.loads((home / "agentd-status.json").read_text())
    except (OSError, ValueError):
        return {}


class DesktopSynthesizer:
    def __init__(self, home: Path | str = DEFAULT_HOME, log_dir=None):
        self.home = Path(home)
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        self.log = get_logger("desktop", log_dir)
        self.proc: subprocess.Popen | None = None

    # ----------------------------------------------------------- generate
    def _decide(self, status: dict) -> tuple[list[str], list[tuple]]:
        """Layout decisions COMPUTED from live state: the state decides
        the shape of its own interface."""
        decisions: list[str] = []
        tiles: list[tuple] = []

        devs = (status.get("devices") or {}).get("devices") or []
        tiles.append(("DEVICES (live hotplug)",
                      [f"{len(devs)} attached"]
                      + [str(d.get("product") or d.get("class") or "?")[:24]
                         for d in devs[:4]],
                      (94, 158, 255)))
        decisions.append(f"devices tile lists {len(devs)} live devices")

        admitted = self._synth_admitted()
        tiles.append(("KERNEL SYNTHESIS",
                      [f"{admitted} admitted module(s)",
                       "spec rank emit build", "insmod verify admit"],
                      (140, 100, 220) if admitted else (90, 90, 100)))
        decisions.append(f"synth tile accent "
                         f"{'violet' if admitted else 'grey'} "
                         f"({admitted} admitted modules)")

        ldc = status.get("ldc") or {}
        q = ldc.get("q") if isinstance(ldc, dict) else None
        tiles.append(("SELF-HEAL + LDC",
                      ["5 signals watched",
                       "bounded repairs, validated",
                       f"learned actions {len(q) if isinstance(q, dict) else '?'}"],
                      (74, 178, 106)))
        decisions.append("heal tile shows live learned-controller state")

        mem = self._research_count()
        online = self._research_online()
        tiles.append(("WEB RESEARCH",
                      [f"{mem} evidence memories",
                       f"ladder: {'online-capable' if online else 'offline'}",
                       "11 keyless sources"],
                      (222, 168, 60) if mem else (90, 90, 100)))
        decisions.append(f"research tile from {mem} indexed memories")

        st = self._storage_count()
        tiles.append(("STORAGE",
                      [f"{st} profile(s) signed",
                       "read-only mount + scan", "sha256 inventory"],
                      (94, 158, 255) if st else (90, 90, 100)))
        decisions.append(f"storage tile from {st} profile(s)")

        pers = self._persistence_state()
        tiles.append(("PERSISTENT STATE",
                      [pers, "boot restore -> live sync",
                       "-> shutdown flush"],
                      (74, 178, 106) if "ACTIVE" in pers else (222, 168, 60)))
        decisions.append(f"persistence tile reports {pers}")

        anomalies = status.get("anomalies_now") or []
        if anomalies:
            tiles.insert(0, ("! ANOMALIES (priority)",
                             [f"{a.get('signal', '?')} sev={a.get('severity', '?')}"
                              for a in anomalies[:4]],
                             (212, 80, 70)))
            decisions.append(f"anomaly tile promoted to first position "
                             f"({len(anomalies)} live)")
        # v12: the TASK MANAGER tile — the TaskManager-in-Windows the user
        # asked for: guardian state, settle state and the live /proc rows
        # (the session computes them EVERY frame, this tile is never stale)
        g = status.get("guardian") or {}
        se = status.get("settle") or {}
        tiles.insert(0, ("TASK MANAGER (live)",
                         [f"guardian {g.get('state', 'unknown')}",
                          f"settle {str(se.get('state', 'unknown'))[:24]}",
                          "top processes (live /proc)"],
                         (74, 178, 106) if not g.get("blockers_n")
                         else (212, 80, 70)))
        decisions.append(
            f"task-manager tile first; guardian={g.get('state', '?')} "
            f"settle={se.get('state', '?')} "
            f"accent={'red: blockers exist' if g.get('blockers_n') else 'green'}")
        tiles = tiles[:8]
        decisions.append(f"tile count {len(tiles)}")
        return decisions, tiles

    def generate(self) -> tuple[Path, dict]:
        status = _status_dict(self.home)
        decisions, tiles = self._decide(status)
        site = str(Path(__file__).resolve().parent.parent)
        tile_lines = ["TILES_LIST = ["]
        for title, lines, accent in tiles:
            tile_lines.append(f"    ({json.dumps(title)},")
            tile_lines.append(f"     {json.dumps(lines)},")
            tile_lines.append(f"     {tuple(accent)!r}),")
        tile_lines.append("]")
        src = SESSION_TEMPLATE
        src = src.replace("@@GENERATED_AT@@",
                          time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        src = src.replace("@@DECISIONS@@",
                          "\n#   ".join(decisions))
        src = src.replace("@@SITE_PATH@@", site)
        src = src.replace("@@STATUS_FILE@@", str(self.home / "agentd-status.json"))
        src = src.replace("@@HEARTBEAT@@", str(HEARTBEAT))
        src = src.replace("@@TILES@@", str(len(tiles)))
        src = src.replace("@@TILE_CODE@@", "\n".join(tile_lines))
        out = BUILD_DIR / "desktop_session.py"
        out.write_text(src, encoding="utf-8")
        card = {"ok": True, "session": str(out), "tiles": len(tiles),
                "decisions": decisions,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime()),
                "source_sha256": _sha256_file(out)}
        self.log.info("generated", card, where="events")
        return out, card

    # ------------------------------------------------------------- state
    def _synth_admitted(self) -> int:
        p = self.home / "builds" / "ksynth" / "admitted.jsonl"
        try:
            return sum(1 for ln in p.read_text().splitlines() if ln.strip())
        except OSError:
            return 0

    def _research_count(self) -> int:
        p = self.home / "research" / "memory.jsonl"
        try:
            return sum(1 for ln in p.read_text().splitlines() if ln.strip())
        except OSError:
            return 0

    def _research_online(self) -> bool:
        h = self.home / "research" / "history.jsonl"
        try:
            last = h.read_text().strip().splitlines()[-1]
            return bool(json.loads(last).get("online"))
        except (OSError, ValueError, IndexError):
            return False

    def _storage_count(self) -> int:
        import glob
        return len(glob.glob(str(self.home / "hardware" / "storage-*.json")))

    def _persistence_state(self) -> str:
        if Path("/run/nlcl-state").is_mount():
            return "state partition ACTIVE"
        return "no state device (RAM only)"

    # -------------------------------------------------------- run+verify
    def run_session(self, session: Path) -> dict:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        env = dict(os.environ)
        env.setdefault("NLCL_HOME", str(self.home))
        try:
            HEARTBEAT.unlink()
        except OSError:
            pass                     # a stale beat from a previous session
        self.proc = subprocess.Popen([sys.executable, str(session)], env=env,
                                      stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE)
        # wait for the FIRST heartbeat with a real deadline: on a loaded
        # slow machine (TCG VMs, cold caches) python can take tens of
        # seconds just to import — the old fixed 3s nap + 4 probes
        # declared sessions dead before the first frame and the service
        # regenerated forever. Found in the QEMU phase-1 run.
        first = None
        t0 = time.time()
        while time.time() - t0 < 90:
            if self.proc.poll() is not None:
                break                # the session died loudly — skip ahead
            try:
                first = float(json.loads(HEARTBEAT.read_text())["ts"])
                break
            except (OSError, ValueError, KeyError):
                time.sleep(1.5)
        beats = [first] if first else []
        for _ in range(4):
            try:
                beats.append(float(json.loads(HEARTBEAT.read_text())["ts"]))
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(1.6)
        alive = self.proc.poll() is None
        advancing = len(beats) >= 2 and beats[-1] > beats[0]
        fb_ok = Path("/dev/fb0").exists()
        ok = alive and advancing
        card = {"ok": ok, "alive": alive, "heartbeat": advancing,
                "framebuffer": fb_ok, "pid": self.proc.pid if alive else None,
                "session": str(session)}
        self.log.info("verified", card, where="events")
        if not ok:
            self.stop_session()
        return card

    def stop_session(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    # -------------------------------------------------------- boot entry
    def boot_desktop(self) -> dict:
        session, gen = self.generate()
        run = self.run_session(session)
        run["generated"] = gen
        hist = BUILD_DIR / "history.jsonl"
        prev = hist.read_text() if hist.exists() else ""
        hist.write_text(json.dumps(run, default=str) + "\n" + prev,
                        encoding="utf-8")
        return run

    def status(self) -> dict:
        return {"running": bool(self.proc and self.proc.poll() is None),
                "session": str(BUILD_DIR / "desktop_session.py"),
                "tiles": "state-computed at generation time"}


def _sha256_file(p: Path) -> str:
    import hashlib
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:32]
    except OSError:
        return ""
