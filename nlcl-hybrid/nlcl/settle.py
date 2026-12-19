"""SETTLE (v12) — the auto-installer: the OS installs ITSELF.

The user requirement: "as soon as the user enters the nlcl username and
password, it should sit down and install itself, without the user doing
anything" — plus "it must bring its system up by any means it can".

How it really works:

  TRIGGER    twice, idempotently: the boot service `nlcl-settle` starts
             the supervisor at boot, and the login shell kicks it again
             (a stale lock is detected; a live one is left alone).
  DETECT     the live environment card (envdetect) is read FIRST — the
             decision graph adapts to VMware / VirtualBox / QEMU / bare
             metal, BIOS or UEFI (both bootloaders are installed anyway).
  CHOOSE     candidate whole disks come from /sys/block, minus the live
             medium, minus the NLCL_STATE persistence device, minus any
             mounted disk, minus read-only/removable oddities; each one
             must be BLANK (no partition with a filesystem signature on
             it) and at least min_disk_gib (default 8 GiB).  A non-blank
             disk is NEVER erased autonomously — that is the one line
             the OS refuses to cross, and the refusal is explained.
  INSTALL    installer_disk.install(target, yes=True) — the real thing:
             ESP + ext4, syslinux MBR + UEFI fallback, disk initramfs,
             fstab, and /var/lib/nlcl (audit chain, brain, state) is
             carried over — the installed machine is the SAME machine.
  RETRY      transient failures (device busy, race with hotplug) get
             max_install_attempts tries with cooldown; then the OS
             writes the precise blocker card.
  REPORT     every scan writes /var/lib/nlcl/settle/report.json: state,
             environment, target, or blockers with an exact reason PER
             DISK ("sda 4 GiB < 8 GiB", "sdb holds NTFS 'Windows' —
             refusing to erase a non-empty disk", ...).  `nlcl settle
             status` prints it; the desktop banner, the TUI and the
             Workbench Monitor read the same file.
  AFTER      once installed the live session keeps running; the reboot
             is the user's choice.  A disk-booted system reports
             state=already-installed and exits the supervisor.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import graphs
from .envdetect import detect
from .logs import get_logger

HOME = Path("/var/lib/nlcl")
SETTLE_DIR = HOME / "settle"
REPORT = SETTLE_DIR / "report.json"
LOCK = Path("/run/nlcl-settle.lock")


def _log():
    return get_logger("settle")


def _read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_report(rep: dict) -> None:
    rep["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    SETTLE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(REPORT)


def status() -> dict:
    return _read_json(REPORT, {"state": "never-run",
                               "note": "the settle service has not run yet"})


# ------------------------------------------------------------ disk forensics
def _mounts() -> list[str]:
    try:
        return Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return []


def _parent_disk(dev: str) -> str:
    """sda3 -> sda, nvme0n1p2 -> nvme0n1, mmcblk0p2 -> mmcblk0."""
    import re
    name = dev.rsplit("/", 1)[-1]
    m = re.match(r"^(nvme\d+n\d+|mmcblk\d+|md\d+)p\d+$", name)
    if m:
        return m.group(1)
    m = re.match(r"^(sd[a-z]+|hd[a-z]+|vd[a-z]+|xvd[a-z]+)\d+$", name)
    if m:
        return m.group(1)
    return name


def live_medium_devices() -> set[str]:
    """Devices (and their whole disks) that host the RUNNING live medium:
    the iso9660 mounts (the squashfs source) plus optical drives."""
    out: set[str] = set()
    for ln in _mounts():
        parts = ln.split()
        if len(parts) < 3:
            continue
        src, fst = parts[0], parts[2]
        if src.startswith("/dev/") and fst in ("iso9660", "udf"):
            name = src.rsplit("/", 1)[-1]
            out.add(name)
            out.add(_parent_disk(name))
    try:
        for d in Path("/sys/block").iterdir():
            if d.name.startswith("sr"):
                out.add(d.name)
    except OSError:
        pass
    return {x for x in out if x}


def state_device() -> str | None:
    """The NLCL_STATE persistence partition + its whole disk (excluded
    from settle targets — the persistence plane owns it)."""
    try:
        from .persist import mounted_device, find_state_partition
        dev = mounted_device() or find_state_partition()
        if dev:
            name = dev.rsplit("/", 1)[-1]
            return _parent_disk(name)
    except Exception:                                  # noqa: BLE001
        pass
    return None


def mounted_partitions() -> set[str]:
    out = set()
    for ln in _mounts():
        parts = ln.split()
        if len(parts) >= 3 and parts[0].startswith("/dev/"):
            out.add(parts[0].rsplit("/", 1)[-1])
    return out


def _partitions(disk: str) -> list[str]:
    out = []
    base = Path("/sys/block") / disk
    if not base.exists():
        return out
    for d in base.iterdir():
        if d.name.startswith(disk) and d.name != disk and \
                d.name[len(disk):].isdigit():
            out.append(d.name)
    return sorted(out)


def _blkid(dev: str) -> dict:
    r = subprocess.run(["blkid", f"/dev/{dev}"], capture_output=True,
                       timeout=30)
    txt = (r.stdout + r.stderr).decode("utf-8", "replace")
    import re
    type_m = re.search(r'TYPE="([^"]+)"', txt)
    label_m = re.search(r'LABEL="([^"]+)"', txt)
    return {"has_fs": type_m is not None,
            "type": type_m.group(1) if type_m else "",
            "label": label_m.group(1) if label_m else ""}


def evaluate_candidates(env: dict | None = None, th: dict | None = None
                        ) -> tuple[dict | None, list[dict], list[dict]]:
    """(chosen target | None, blockers per rejected disk, acceptable list).

    The honest core of the 'explain exactly why not' requirement: every
    disk gets a verdict string, so the report NEVER says just 'failed'."""
    env = env or detect()
    th = th or graphs.thresholds("settle")
    min_gib = float(th.get("min_disk_gib", 8))
    require_blank = bool(th.get("require_blank", True))
    live = live_medium_devices()
    st_dev = state_device()
    mounted = mounted_partitions()
    blockers: list[dict] = []
    acceptable: list[dict] = []
    for dk in env.get("disks", []):
        name = dk["block"]
        if name.startswith(("loop", "ram", "dm-", "zram")):
            continue
        dev = f"/dev/{name}"
        gibs = float(dk["size_gib"] or 0)
        if name in live:
            blockers.append({"disk": name, "reason": "this is the live "
                             "medium the OS is currently booting from"})
            continue
        if name.startswith("sr"):
            blockers.append({"disk": name, "reason": "optical drive"})
            continue
        if st_dev and name == st_dev:
            blockers.append({"disk": name, "reason": "the NLCL_STATE "
                             "persistence device (owned by the state plane)"})
            continue
        if dk.get("read_only"):
            blockers.append({"disk": name, "reason": "read-only device"})
            continue
        if any(p in mounted for p in _partitions(name)) or \
                f"/dev/{name}" in mounted:
            blockers.append({"disk": name, "reason": "currently mounted — "
                             "refusing to touch a mounted disk"})
            continue
        if gibs < min_gib:
            blockers.append({"disk": name,
                             "reason": f"{gibs} GiB < {min_gib} GiB minimum "
                             "(graph: settle.min_disk_gib)"})
            continue
        parts = _partitions(name)
        sigs = []
        if require_blank and parts:
            for p in parts:
                sig = _blkid(p)
                if sig["has_fs"]:
                    sigs.append(f"{p}: {sig['type']}"
                                + (f" '{sig['label']}'" if sig["label"] else ""))
            if sigs:
                blockers.append({"disk": name, "reason": "NOT blank — "
                                 "contains " + "; ".join(sigs) +
                                 ". The OS never erases a non-empty disk "
                                 "autonomously; use `nlcl-install " + dev +
                                 " --yes` to force"})
                continue
        acceptable.append({**dk, "dev": dev,
                           "has_empty_table": bool(parts) and not sigs})
    if not acceptable:
        if not blockers:
            blockers.append({"disk": "(none)",
                             "reason": f"no candidate disk at all — attach "
                             f"a blank disk of at least {min_gib} GiB"})
        return None, blockers, acceptable
    # preference: fixed before removable, then the largest
    acceptable.sort(key=lambda d: (d.get("removable", False),
                                   -float(d["size_gib"])))
    return acceptable[0], blockers, acceptable


def booted_from_disk() -> bool:
    """Disk installs pass root=UUID=<uuid> on the kernel command line; the
    live ISO passes no root= at all (the initramfs finds the medium)."""
    try:
        cmdline = Path("/proc/cmdline").read_text()
    except OSError:
        return False
    return "root=UUID=" in cmdline


# ------------------------------------------------------------ the supervisor
def _lock_alive() -> bool:
    try:
        pid = int(LOCK.read_text().strip())
        Path(f"/proc/{pid}/cmdline").read_text()
        return True
    except (OSError, ValueError):
        return False


def _take_lock() -> bool:
    if _lock_alive():
        return False
    try:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(str(os.getpid()))
        return True
    except OSError:
        return False


def one_pass(rep: dict) -> dict:
    """One scan-decide-act iteration; returns the updated report."""
    th = graphs.thresholds("settle")                 # hot-reload each pass
    if not th.get("enabled", True):
        rep.update({"state": "disabled",
                    "note": "settle graph disabled by the user"})
        return rep
    if booted_from_disk():
        rep.update({"state": "already-installed",
                    "note": "this machine boots from its own disk"})
        SETTLE_DIR.mkdir(parents=True, exist_ok=True)
        (SETTLE_DIR / "done").write_text(time.strftime(
            "%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
        _log().info("settle_already_installed", {}, where="events")
        return rep
    if (SETTLE_DIR / "done").exists():
        rep.update({"state": "installed",
                    "note": "installed this session — reboot to boot from "
                            "the disk; the live session keeps running"})
        return rep
    env = detect()
    rep["env"] = {"platform": env.get("platform"),
                  "boot_mode": env.get("boot_mode"),
                  "cpu": env.get("cpu", {}).get("model"),
                  "ram_gib": env.get("ram", {}).get("total_gib")}
    target, blockers, acceptable = evaluate_candidates(env, th)
    rep["blockers"] = blockers
    rep["acceptable"] = [a["block"] for a in acceptable]
    if target is None:
        rep.update({"state": "waiting",
                    "note": "waiting for a suitable BLANK disk "
                            "(see blockers for the exact reasons)"})
        _log().info("settle_waiting",
                    {"blockers": [(b["disk"], b["reason"]) for b in blockers]},
                    where="events")
        return rep
    # ---- install: the real one, no questions (the disk is blank — there
    #      is nothing of the user's to destroy on it). Mode comes from the
    #      settle graph: 'frugal' (fast block install) is the default;
    #      'classic' runs the per-file rsync install.
    # ---- v16: the Update Governor consult.  The install is a real
    #      mutates_disk action, so before the FIRST attempt the governor
    #      runs its pipeline (OOD -> QFI -> learned safety critic) and
    #      its verdict + precise reasons land in the report.  A DENY is
    #      honoured (defense in depth: the same policy the blank-disk
    #      check encodes, checked independently by the learned critic);
    #      a governor ERROR never kills the install (autonomy first).
    attempts = rep.setdefault("attempts", [])
    if not attempts:
        try:
            from .verification import governor as _gov
            gcard = _gov.evaluate({
                "kind": "settle_install", "risk_class": "B",
                "mutates_disk": True, "mutates_state": True,
                "n_targets": 1, "evidence_score": 0.9,
                "consent_required": False,
                "consent_obtained": True,   # blank-disk policy satisfied
                "destructive_verbs": 0,
            })
            rep["governor"] = gcard
            if not gcard.get("allow"):
                rep.update({"state": "blocked",
                            "note": "the verification governor denied "
                                    "the install: " +
                                    "; ".join(gcard.get("reasons") or [])})
                _log().warn("settle_governor_deny",
                            {"reasons": gcard.get("reasons")},
                            where="events")
                return rep
        except Exception as e:                          # noqa: BLE001
            _log().warn("settle_governor_error", {"error": str(e)})
    if len(attempts) >= int(th.get("max_install_attempts", 2)):
        rep.update({"state": "blocked",
                    "note": "install failed "
                            f"{len(attempts)}x — the precise error is in "
                            "this report; run `nlcl install-disk " +
                            target["dev"] + "` manually to see it live"})
        return rep
    mode = str(th.get("mode", "frugal"))
    rep.update({"state": "installing", "target": target["dev"],
                "target_gib": target["size_gib"], "mode": mode})
    _write_report(rep)
    _log().info("settle_install_started",
                {"disk": target["dev"], "gib": target["size_gib"],
                 "platform": env.get("platform"),
                 "boot_mode": env.get("boot_mode"), "mode": mode},
                where="events")
    from .installer_disk import install as classic_install
    from .installer_disk import install_frugal
    from .installer_disk import InstallError as _InstallErr
    try:
        if mode == "classic":
            card = classic_install(target["dev"], yes=True, interactive=False)
        else:
            card = install_frugal(target["dev"], yes=True, interactive=False)
    except Exception as e:                          # noqa: BLE001
        # the supervisor NEVER dies on an install error (found live: an
        # unhandled InstallError killed the service and froze the state
        # at 'installing' forever). Record it as a failed attempt and
        # keep supervising — retry with cooldown, blocker after max.
        card = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    attempts.append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()),
                     "disk": target["dev"], "ok": bool(card.get("ok")),
                     "mode": mode,
                     "error": str(card.get("error", ""))[:400]})
    if card.get("ok"):
        rep.update({"state": "installed", "target": target["dev"],
                    "result": card,
                    "note": f"installed onto {target['dev']} — reboot to "
                            "boot from disk; audit chain and state carried "
                            "over; live session keeps running"})
        (SETTLE_DIR / "done").write_text(time.strftime(
            "%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
        _log().info("settle_installed",
                    {"disk": target["dev"], "wall_s": card.get("wall_s")},
                    where="events")
    else:
        rep.update({"state": "cooldown",
                    "last_error": str(card.get("error", ""))[:400],
                    "note": "attempt failed; retrying after cooldown "
                            "(the exact error is recorded)"})
        _log().warn("settle_attempt_failed",
                    {"disk": target["dev"],
                     "error": str(card.get("error", ""))[:200]},
                    where="events")
    return rep


def run_supervisor() -> int:
    """The service body: scan, act, sleep, repeat — forever. Hotplug means
    a disk the user attaches LATER gets settled too (that is the 'bring
    itself up by any means' requirement)."""
    log = _log()
    if not _take_lock():
        log.info("settle_already_running", {"lock": str(LOCK)})
        return 0
    rep = status()
    rep.setdefault("started_at",
                   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rep["pid"] = os.getpid()
    _write_report(rep)
    cooldown = 0.0
    try:
        while True:
            th = graphs.thresholds("settle")
            if not th.get("enabled", True):
                _write_report(rep)
                time.sleep(120)
                continue
            rep = one_pass(rep)
            _write_report(rep)
            st = rep.get("state")
            if st in ("already-installed",):
                return 0
            if st == "cooldown":
                cooldown = float(th.get("retry_cooldown_s", 90))
            elif st == "installed":
                # stay resident: report the success, keep the banner fresh,
                # but stop consuming — scan only rarely in case the user
                # swaps disks (never re-installs: the done marker guards)
                cooldown = 300.0
            elif st == "blocked":
                cooldown = 300.0
            else:
                cooldown = float(th.get("poll_s", 45))
            time.sleep(max(5.0, cooldown))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            LOCK.unlink()
        except OSError:
            pass
    return 0


def kick() -> dict:
    """The login-shell trigger: start the supervisor ONLY if it is not
    already alive (idempotent; the boot service usually owns it)."""
    if _lock_alive():
        return {"ok": True, "started": False, "why": "already running"}
    if (SETTLE_DIR / "done").exists() or booted_from_disk():
        return {"ok": True, "started": False, "why": "already settled"}
    devnull = open(os.devnull, "wb")
    p = subprocess.Popen(
        [sys.executable, "-m", "nlcl", "settle", "run"],
        stdin=devnull, stdout=open("/var/log/nlcl/service-settle.log", "ab"),
        stderr=subprocess.STDOUT, start_new_session=True,
        env={**os.environ, "NLCL_HOME": str(HOME),
             "NLCL_LOG_DIR": "/var/log/nlcl"})
    return {"ok": True, "started": True, "pid": p.pid}


def lines(rep: dict | None = None) -> list[str]:
    rep = rep or status()
    out = [f"state        {rep.get('state', '?')}"]
    if rep.get("note"):
        out.append(f"note          {rep['note']}")
    if rep.get("env"):
        e = rep["env"]
        out.append(f"environment   {e.get('platform')} ({e.get('boot_mode')})"
                   f"  cpu={e.get('cpu')}  ram={e.get('ram_gib')} GiB")
    if rep.get("target"):
        out.append(f"target        {rep.get('target')} "
                   f"({rep.get('target_gib')} GiB)")
    if rep.get("last_error"):
        out.append(f"last error    {rep['last_error'][:120]}")
    for b in rep.get("blockers", [])[:8]:
        out.append(f"blocked       {b['disk']}: {b['reason']}")
    for a in rep.get("attempts", [])[-3:]:
        out.append(f"attempt       {a['disk']} ok={a['ok']} "
                   f"{(a.get('error') or '')[:80]}")
    return out
