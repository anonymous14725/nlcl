"""GUARDIAN (v12) — the OS supervises everything it generates.

The user requirement: "it must watch over all the programs it generates
autonomously, fix its own bugs, and if it really cannot, explain to the
user precisely WHY it could not."

The guardian is the third self-similarity layer of the OS:
  agentd    supervises the SYSTEM (telemetry anomalies -> repairs)
  desktop   generates + supervises its own UI session (heartbeat proof)
  guardian  supervises the SUPERVISORS and every generated artifact:
             * the openrc services (agentd, workbench, settle, pretrain)
             * the generated desktop session (heartbeat age)
             * agentd's cycle freshness (status file age)
             * the workbench HTTP endpoint (real socket connect)
             * the admitted synthesized kernel modules (still in lsmod)
             * the settle auto-installer (progress + honest blockers)

REPAIR LADDER (from graphs/guardian.json, user-editable, hot-reloaded):
  soft    rc-service restart / start; desktop: signal the tty1 supervisor
          by stopping the session (it regenerates within seconds)
  hard    kill -9 the stale pid, remove the stale pidfile, start again
  blocker after max_attempts: a precise, human-readable blocker card:
          {component, symptom, attempts: [{action, error}],
           hypothesis (rule-based root cause), why_stuck,
           evidence (log paths + tail lines), suggestion}

Everything lands in /var/lib/nlcl/guardian/{status.json, blockers.json,
repairs.jsonl} — consumed by `nlcl guardian`, the desktop TASKS tile, the
TUI and the Workbench Monitor tab.  The guardian NEVER deletes a user
artifact silently; a failing generated program is quarantined + reported.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

from . import graphs
from .logs import get_logger, tail_all

HOME = Path("/var/lib/nlcl")
GDIR = HOME / "guardian"
STATUS = GDIR / "status.json"
BLOCKERS = GDIR / "blockers.json"
REPAIRS = GDIR / "repairs.jsonl"
HEARTBEAT = Path("/run/nlcl-desktop.heartbeat")
AGENTD_STATUS = HOME / "agentd-status.json"
KSYNTH = HOME / "builds/ksynth/admitted.jsonl"


def _log():
    return get_logger("guardian")


def _read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(p)


def _age_of(p: Path) -> float | None:
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    return Path(f"/proc/{pid}").exists()


def _service_pidfile(name: str) -> Path:
    return Path(f"/run/{name}.pid")


def _rc(action: str, svc: str) -> tuple[bool, str]:
    r = subprocess.run(["rc-service", svc, action], capture_output=True,
                       timeout=90)
    out = ((r.stdout + r.stderr).decode("utf-8", "replace") or "").strip()
    return r.returncode == 0, out[-300:]


# ------------------------------------------------------------ health probes
def probe_services(th: dict) -> list[dict]:
    """Alive probes for the openrc-managed planes."""
    out = []
    for svc in th.get("services", []):
        pid = None
        pf = _service_pidfile(svc)
        raw = _read_json(pf) or {}
        pid = raw.get("pid") if isinstance(raw, dict) else None
        if pid is None:                       # openrc writes "PID  N"
            try:
                txt = pf.read_text()
                pid = int(txt.split()[-1])
            except (OSError, ValueError, IndexError):
                pid = None
        alive = _pid_alive(pid)
        # cross-check with rc-status for managed (non-oneshot) services
        r = subprocess.run(["rc-service", svc, "status"], capture_output=True,
                           timeout=60)
        state = ((r.stdout + r.stderr).decode("utf-8", "replace")) \
            .strip().lower()
        # v12 (found live on slow TCG boots): a service still STARTING is
        # HEALTHY — the guardian must not restart-storm services that are
        # merely slow to import (python+numpy takes a minute on emulated
        # CPUs). Same for 'stopping' — a deliberate user action.
        if "starting" in state or "stopping" in state:
            out.append({"component": svc, "kind": "service",
                        "healthy": True, "pid": pid,
                        "rc": state[:80] + " (transition: hands off)"})
            continue
        started = "started" in state
        out.append({"component": svc, "kind": "service",
                    "healthy": started and (alive or "oneshot" in state),
                    "pid": pid, "rc": state[:80]})
    return out


def probe_workbench(th: dict) -> dict:
    port = int(th.get("workbench_port", 8000))
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=2)
        s.close()
        return {"component": "nlcl-workbench", "kind": "http",
                "healthy": True, "port": port}
    except OSError as e:
        return {"component": "nlcl-workbench", "kind": "http",
                "healthy": False, "port": port, "error": str(e)[:120]}


def probe_agentd_freshness(th: dict) -> dict:
    age = _age_of(AGENTD_STATUS)
    max_age = float(th.get("agentd_status_max_age_s", 90))
    st = _read_json(AGENTD_STATUS) or {}
    healthy = age is not None and age <= max_age and \
        int(st.get("state", {}).get("cycles", 0) or 0) > 0
    return {"component": "agentd-cycle", "kind": "freshness",
            "healthy": healthy, "status_age_s": round(age, 1) if age else None,
            "cycles": (st.get("state") or {}).get("cycles", 0),
            "max_age_s": max_age}


def probe_desktop(th: dict) -> dict | None:
    if not Path("/dev/fb0").exists():
        return None
    age = _age_of(HEARTBEAT)
    max_age = float(th.get("desktop_heartbeat_max_age_s", 30))
    hb = _read_json(HEARTBEAT) or {}
    healthy = age is not None and age <= max_age and "n" in hb
    return {"component": "desktop-session", "kind": "heartbeat",
            "healthy": healthy,
            "heartbeat_age_s": round(age, 1) if age else None,
            "frames": hb.get("n", 0), "max_age_s": max_age}


def probe_synthesized_modules() -> list[dict]:
    """Every admitted kernel module must still be loaded — if insmod
    vanished from a kernel update the OS says so (honest supervision of
    its own generated artifacts)."""
    out = []
    rows = []
    try:
        for ln in KSYNTH.read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
    except OSError:
        return out
    lsmod = subprocess.run(["lsmod"], capture_output=True, timeout=30) \
        .stdout.decode("utf-8", "replace")
    for r in rows[-8:]:
        name = r.get("module") or r.get("name") or "?"
        loaded = name in lsmod
        out.append({"component": f"ksynth:{name}", "kind": "module",
                    "healthy": loaded})
    return out


# ---------------------------------------------------------------- diagnosis
_HYPOTHESES = [
    (("read-only", "permission denied", "cannot create", "cannot write"),
     "the target filesystem is read-only or full — check disk space and "
     "overlay health (nlcl status shows the disk reserve)"),
    (("no such file", "not found"),
     "a binary or asset the service needs is missing — the package layer "
     "or a shipped asset is incomplete"),
    (("address already in use", "already running"),
     "a stale listener holds the port — the hard repair clears stale "
     "pidfiles and kills the old process"),
    (("timeout", "timed out"),
     "the operation exceeded its time budget — likely a saturated CPU or "
     "a blocked I/O path; check load in the Monitor tab"),
    (("cannot allocate", "out of memory", "killed"),
     "memory pressure killed the process — check the memory floor in the "
     "agentd self-heal plane"),
]


def _hypothesis(text: str) -> str:
    t = (text or "").lower()
    for keys, hypo in _HYPOTHESES:
        if any(k in t for k in keys):
            return hypo
    return ("no rule matched — the raw error text is preserved in the "
            "attempt record and the evidence tail")


def _evidence(component: str) -> list[str]:
    """A short, pointed evidence pack: the most recent records that
    mention the component, from the structured logs."""
    out = []
    for rec in tail_all(400)[::-1]:
        txt = json.dumps(rec, ensure_ascii=False)
        if component.split(":")[0].replace("nlcl-", "") in txt.lower() or \
                component in txt:
            out.append(txt[:240])
        if len(out) >= 5:
            break
    return out


# -------------------------------------------------------------- the repairs
def repair(probe: dict, th: dict) -> dict:
    """One component through the whole ladder (soft -> hard -> blocker).
    Returns the repair card (healthy + actions taken, or the blocker)."""
    comp = probe["component"]
    kind = probe.get("kind", "service")
    max_attempts = max(1, int(th.get("max_attempts", 3)))
    attempts: list[dict] = []
    actions: list[str] = []
    for i in range(max_attempts):
        if kind == "service" and comp.startswith("nlcl-"):
            ok, out = _rc("restart", comp)
            actions.append(f"rc-service {comp} restart")
            attempts.append({"attempt": i + 1, "action": "restart",
                             "ok": ok, "out": out})
        elif kind == "http":
            ok, out = _rc("restart", "nlcl-workbench")
            actions.append("rc-service nlcl-workbench restart")
            attempts.append({"attempt": i + 1, "action": "restart",
                             "ok": ok, "out": out})
        elif kind == "heartbeat":
            # the tty1 supervisor regenerates the session when it dies:
            # stopping the stale session is the repair
            try:
                from .desktop import DesktopSynthesizer
                ds = DesktopSynthesizer()
                ds.stop_session()
                ok, out = True, "stale session stopped; supervisor regenerates"
            except Exception as e:                      # noqa: BLE001
                ok, out = False, str(e)[:200]
            actions.append("desktop session stopped for regeneration")
            attempts.append({"attempt": i + 1, "action": "regenerate",
                             "ok": ok, "out": out})
        elif kind == "freshness":
            ok, out = _rc("restart", "nlcl-agentd")
            actions.append("rc-service nlcl-agentd restart")
            attempts.append({"attempt": i + 1, "action": "restart",
                             "ok": ok, "out": out})
        elif kind == "module":
            # a generated kernel module that dropped out of lsmod: reload
            # it from its admitted .ko path if we can find it
            name = comp.split(":", 1)[1] if ":" in comp else comp
            ko = None
            try:
                for p in (HOME / "builds" / "ksynth").rglob(f"*{name}*.ko*"):
                    ko = p
                    break
            except OSError:
                ko = None
            if ko:
                r = subprocess.run(["insmod", str(ko)], capture_output=True,
                                   timeout=60)
                ok = r.returncode == 0
                out = ((r.stdout + r.stderr).decode())[-200:]
                actions.append(f"insmod {ko}")
            else:
                ok, out = False, "the admitted .ko file is gone"
            attempts.append({"attempt": i + 1, "action": "insmod",
                             "ok": ok, "out": out})
        else:
            attempts.append({"attempt": i + 1, "action": "unknown-kind",
                             "ok": False, "out": kind})
            break
        time.sleep(4)
        fresh = reprobe(probe, th)
        if fresh.get("healthy"):
            return {"component": comp, "repaired": True,
                    "attempt": i + 1, "actions": actions, "attempts": attempts}
        # hard pass: clear stale pid + kill leftovers
        if i + 1 < max_attempts:
            pf = _service_pidfile(comp if comp.startswith("nlcl-")
                                   else "nlcl-workbench")
            try:
                txt = pf.read_text()
                pid = int(txt.split()[-1])
                subprocess.run(["kill", "-9", str(pid)], capture_output=True)
                actions.append(f"kill -9 stale pid {pid}")
                pf.unlink()
            except (OSError, ValueError, IndexError):
                pass
            time.sleep(2)
    # ---- exhausted: the PRECISE blocker card (the user requirement)
    err = "; ".join((a.get("out") or "")[:120] for a in attempts if not a["ok"])
    hypo = _hypothesis(err or json.dumps(probe)[:200])
    blocker = {
        "component": comp,
        "kind": kind,
        "symptom": {k: v for k, v in probe.items() if k != "component"},
        "attempts": attempts,
        "hypothesis": hypo,
        "why_stuck": f"all {len(attempts)} repair attempts failed; the "
                     "guardian refuses to loop forever on a component it "
                     "cannot prove healthy",
        "evidence": _evidence(comp),
        "suggestion": "read the attempts above; the raw output names the "
                      "failing step. If this is hardware (disk full, no "
                      "disk), the fix is physical, not in software.",
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return {"component": comp, "repaired": False, "actions": actions,
            "blocker": blocker}


def reprobe(probe: dict, th: dict) -> dict:
    """Re-run the SAME probe kind for one component after a repair."""
    k = probe.get("kind")
    if k == "service":
        for s in probe_services(th):
            if s["component"] == probe["component"]:
                return s
        return {"healthy": False}
    if k == "http":
        return probe_workbench(th)
    if k == "freshness":
        return probe_agentd_freshness(th)
    if k == "heartbeat":
        p = probe_desktop(th)
        return p or {"healthy": False}
    if k == "module":
        for s in probe_synthesized_modules():
            if s["component"] == probe["component"]:
                return s
    return {"healthy": False}


# -------------------------------------------------------------- supervision
def scan_once() -> dict:
    """One full supervision pass. Writes status/blockers/repairs and
    returns the card (the Monitor tab renders exactly this)."""
    th = graphs.thresholds("guardian")
    if not th.get("enabled", True):
        return _read_json(STATUS, {"state": "disabled"})
    # v12 THE BOOT-GRACE (the hard-won live lesson): on slow machines
    # (emulated CPUs, cold caches) the python services take MINUTES to
    # import before their first healthy signal — the workbench port not
    # yet bound, agentd's status file not yet written. The young
    # guardian saw 'unhealthy', RESTARTED everything in sight and
    # wrecked an install in progress (workbench [stopping], agentd
    # 'stopped: signal' in the events, settle's copy dead at 318 MiB —
    # the full autopsy is in the repairs ledger). During the grace
    # window the guardian OBSERVES and REPORTS but does not touch
    # anything: every probe is provisionally healthy.
    from .logs import uptime_seconds
    grace = float(th.get("boot_grace_s", 300))
    up = uptime_seconds()
    if up < grace:
        card = {"state": "boot-grace", "uptime_s": round(up, 1),
                "grace_s": grace,
                "note": "hands off while the system is still coming up "
                        "(slow imports are not failures)",
                "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())}
        _dump(STATUS, card)
        return card
    probes: list[dict] = []
    probes.extend(probe_services(th))
    probes.append(probe_workbench(th))
    probes.append(probe_agentd_freshness(th))
    d = probe_desktop(th)
    if d:
        probes.append(d)
    probes.extend(probe_synthesized_modules())
    # settle is supervised via its report, not liveness (waiting is healthy)
    from .settle import status as settle_status
    healthy_probes = [p for p in probes if p.get("healthy")]
    failing = [p for p in probes if not p.get("healthy")]
    card = {
        "state": "healthy" if not failing else "repairing",
        "probes_total": len(probes),
        "healthy": len(healthy_probes),
        "failing": [f["component"] for f in failing],
        "settle_state": (settle_status() or {}).get("state", "never-run"),
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    blockers = _read_json(BLOCKERS, [])
    # cooldown bookkeeping: skip components that JUST went through a round
    recent = {}
    try:
        lines = REPAIRS.read_text().splitlines()[-40:]
    except OSError:
        lines = []
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        recent[r.get("component")] = r.get("at", 0)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cooldown = float(th.get("cooldown_s", 120))
    new_blockers = []
    for probe in failing:
        comp = probe["component"]
        last = recent.get(comp)
        if last and time.mktime(time.strptime(last, "%Y-%m-%dT%H:%M:%SZ")) \
                > time.time() - cooldown:
            continue                      # recently repaired; give it air
        rc = repair(probe, th)
        rec = {"component": comp, "repaired": rc.get("repaired", False),
               "attempt": rc.get("attempt", 0), "actions": rc.get("actions"),
               "at": now}
        GDIR.mkdir(parents=True, exist_ok=True)
        with REPAIRS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if rc.get("blocker"):
            new_blockers.append(rc["blocker"])
            _log().error("guardian_blocker",
                         {"component": comp,
                          "why": rc["blocker"]["why_stuck"]})
        else:
            _log().info("guardian_repaired",
                        {"component": comp,
                         "actions": rc.get("actions")}, where="events")
        time.sleep(2)
    # blockers list: keep unresolved, drop resolved
    resolved = [p for p in failing if p.get("healthy")]  # (rare, but honest)
    blockers = [b for b in blockers if b.get("component") not in
                [p["component"] for p in probes if p.get("healthy")]]
    blockers.extend(new_blockers)
    blockers = blockers[-20:]
    _dump(BLOCKERS, blockers)
    card["blockers"] = blockers
    card["repairs_recent"] = [
        json.loads(ln) for ln in lines[-8:]
        if ln.strip() and _safe_json(ln)]
    _dump(STATUS, card)
    return card


def _safe_json(ln: str):
    try:
        json.loads(ln)
        return True
    except ValueError:
        return False


def status() -> dict:
    return _read_json(STATUS, {"state": "never-run"})


def blockers() -> list[dict]:
    return _read_json(BLOCKERS, [])


def run_supervisor() -> int:
    """The nlcl-guardian service body."""
    while True:
        try:
            scan_once()
        except Exception as e:                          # noqa: BLE001
            _log().warn("guardian_scan_failed", {"error": str(e)[:200]})
        th = graphs.thresholds("guardian")
        time.sleep(max(5.0, float(th.get("poll_s", 20))))
    return 0


def lines(card: dict | None = None) -> list[str]:
    card = card or status()
    out = [f"state       {card.get('state', '?')}  "
           f"({card.get('healthy', '?')}/{card.get('probes_total', '?')} "
           f"probes healthy)",
           f"settle      {card.get('settle_state', '?')}"]
    for b in card.get("blockers", []):
        out.append(f"BLOCKED     {b['component']}: {b['hypothesis']}")
        out.append(f"            why: {b['why_stuck'][:100]}")
    for r in card.get("repairs_recent", [])[-5:]:
        mark = "FIXED" if r.get("repaired") else "FAILED"
        out.append(f"{mark:6}     {r.get('component')} "
                   f"(attempt {r.get('attempt', '?')})")
    return out
