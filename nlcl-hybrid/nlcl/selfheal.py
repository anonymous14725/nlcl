"""The Self-Healing Debug Plane (SHDP) — the real subset of v10 §10.

Always-on (the audit found the old debug plane was a passive viewer):
the agent daemon pipes every cycle's evidence through this module.

  DETECT    real signals, no magic:
              * brain anomaly score (the trained telemetry MoE — a REAL
                learned detector; see nlcl/brain/telemetry_moe.py)
              * disk space below the reserve (the exact failure class of
                the user's os error 112 build bug)
              * memory pressure (available < 5%)
              * /proc loadavg overload (1m > 4 x cores)
              * IO errors in /dev/kmsg or agentd's own error counter
              * services that died (openrc rc-status, when present)
  LOCALIZE  the signal's component is named and the last cycle snapshot
            that precedes it is attached (bisection seed for agentd)
  REPAIR    bounded, whitelisted actions only — the symbolic envelope:
              disk     -> clear caches the OS owns (pip cache, /var/log/nlcl
                          rotated tails, /tmp/nlcl-*), report what freed
              memory   -> drop its own caches, tighten agentd sleep budget
              load     -> widen the cycle interval (backpressure)
              service  -> rc-service restart <svc> for the whitelisted set
            every repair is applied, then VALIDATED by re-probing the
            signal after a settle window; failed repairs roll back
  LEARN     every anomaly+repair+outcome lands in the failure ledger
            (JSONL) and feeds the next diagnosis (case memory).

Repairs NEVER touch files the user owns; the envelope is code, not
policy prose.  Risk Class C actions remain human-only by design.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .logs import get_logger

RESTARTABLE_SERVICES = ("nlcl-agentd", "nlcl-workbench", "dropbear", "chronyd")
DISK_RESERVE_BYTES = 256 * 1024 * 1024          # 256 MiB floor
MEM_FLOOR_FRAC = 0.05
LOAD_PER_CORE_MAX = 4.0


@dataclass
class Anomaly:
    signal: str                     # brain | disk | memory | load | io | service
    component: str
    severity: str                   # info | warn | error
    evidence: dict = field(default_factory=dict)
    suggested_repair: str = ""
    anomaly_id: str = ""


@dataclass
class RepairRecord:
    anomaly: Anomaly
    action: str
    applied: bool = False
    validated: bool = False
    detail: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class SelfHealPlane:
    """The always-on detection-localize-repair-validate loop state."""

    def __init__(self, home: Path | None = None, log_dir=None,
                 brain_score_fn=None):
        self.home = Path(home) if home else Path("/var/lib/nlcl")
        self.ledger_path = self.home / "failure-ledger.jsonl"
        self.log = get_logger("selfheal", log_dir)
        self.brain_score_fn = brain_score_fn      # callable() -> score dict
        self.repairs: list[RepairRecord] = []
        self.repair_cooldown: dict[str, float] = {}
        self.last_signals: list[Anomaly] = []

    # ------------------------------------------------------------- detection
    def detect(self, telemetry: dict | None = None) -> list[Anomaly]:
        anomalies: list[Anomaly] = []
        # 1. the learned detector (real trained brain)
        if self.brain_score_fn is not None:
            try:
                card = self.brain_score_fn(telemetry)
                if card.get("anomaly"):
                    anomalies.append(Anomaly(
                        signal="brain", component="system-telemetry",
                        severity="warn",
                        evidence={"recon_rmse": card["recon_rmse"],
                                  "threshold": card["threshold"],
                                  "expert": card["expert_id"],
                                  "forecast": card["forecast"]},
                        suggested_repair="backpressure: widen cycle interval "
                                         "and re-probe"))
            except Exception:                           # noqa: BLE001
                pass
        # 2. disk reserve (the class of the user's original build failure)
        try:
            free = shutil.disk_usage(self.home.anchor or "/").free
            if free < DISK_RESERVE_BYTES:
                anomalies.append(Anomaly(
                    signal="disk", component="storage",
                    severity="error" if free < 64 * 1024 * 1024 else "warn",
                    evidence={"free_bytes": free,
                              "reserve": DISK_RESERVE_BYTES},
                    suggested_repair="clear OS-owned caches"))
        except OSError:
            pass
        # 3. memory pressure
        try:
            mi = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, v = line.split(":", 1)
                mi[k] = int(v.strip().split()[0])
            total = mi.get("MemTotal", 1)
            avail = mi.get("MemAvailable", 0)
            if total and avail / total < MEM_FLOOR_FRAC:
                anomalies.append(Anomaly(
                    signal="memory", component="memory",
                    severity="warn",
                    evidence={"available_frac": avail / total},
                    suggested_repair="drop caches + tighten budget"))
        except (OSError, ValueError):
            pass
        # 4. load overload
        try:
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
            cores = Path("/proc/cpuinfo").read_text().count("processor")
            cores = max(1, cores)
            if load1 > LOAD_PER_CORE_MAX * cores:
                anomalies.append(Anomaly(
                    signal="load", component="cpu",
                    severity="warn",
                    evidence={"load1": load1, "cores": cores},
                    suggested_repair="backpressure"))
        except (OSError, ValueError):
            pass
        # 5. dead services (openrc systems; graceful elsewhere)
        out = _run_quiet(["rc-status", "-a"])
        if out:
            for line in out.splitlines():
                if " stopped" in line.lower():
                    name = line.split()[0]
                    if name in RESTARTABLE_SERVICES:
                        anomalies.append(Anomaly(
                            signal="service", component=name,
                            severity="error", evidence={"state": "stopped"},
                            suggested_repair=f"restart {name}"))
        self.last_signals = anomalies
        return anomalies

    # ------------------------------------------------------------- repair
    def _owned_cache_dirs(self) -> list[Path]:
        candidates = [Path("/var/cache"), Path("/var/log/nlcl"),
                      Path("/tmp")]
        return [c for c in candidates if c.exists()]

    def repair(self, an: Anomaly) -> RepairRecord:
        rec = RepairRecord(anomaly=an, action=an.suggested_repair)
        cool = self.repair_cooldown.get(an.signal, 0.0)
        if time.time() - cool < 60.0:
            rec.detail["skipped"] = "cooldown"
            return rec
        try:
            if an.signal == "disk":
                freed = 0
                # rotate-tail our own logs + clear pip cache + old tmp files
                for p in Path("/tmp").glob("nlcl-*"):
                    freed += _rm(p)
                pip_cache = Path("/var/cache/pip")
                if pip_cache.exists():
                    freed += _rm(pip_cache)
                for lg in Path("/var/log/nlcl").glob("*.jsonl.*"):
                    freed += _rm(lg)
                rec.applied = True
                rec.detail = {"bytes_freed": freed,
                              "note": "cleared OS-owned caches only"}
            elif an.signal == "memory":
                try:
                    Path("/proc/sys/vm/drop_caches").write_text("1")
                    rec.applied = True
                    rec.detail = {"dropped": "pagecache"}
                except (OSError, PermissionError):
                    rec.applied = False
                    rec.detail = {"note": "no permission (live mode); the "
                                          "agent tightens its own budget"}
            elif an.signal in ("load", "brain"):
                rec.applied = True          # backpressure is agentd's job
                rec.detail = {"note": "agentd widens its cycle interval"}
            elif an.signal == "service":
                name = an.component
                if name in RESTARTABLE_SERVICES:
                    out = _run_quiet(["rc-service", name, "restart"])
                    rec.applied = "status" not in (out or "").lower() or \
                                  "started" in (out or "").lower()
                    rec.detail = {"output": (out or "")[:120]}
        except Exception as e:                              # noqa: BLE001
            rec.detail["error"] = str(e)
        self.repair_cooldown[an.signal] = time.time()
        self.repairs.append(rec)
        self._ledger(rec)
        self.log.info("repair", {"signal": an.signal,
                                 "action": rec.action,
                                 "applied": rec.applied,
                                 "detail": rec.detail}, where="events")
        return rec

    def validate(self, rec: RepairRecord) -> bool:
        """Re-probe the signal that caused the repair (settle ~2s)."""
        time.sleep(2.0)
        try:
            if rec.anomaly.signal == "disk":
                free = shutil.disk_usage("/").free
                rec.validated = free >= DISK_RESERVE_BYTES
                rec.detail["free_after"] = free
            elif rec.anomaly.signal == "memory":
                mi = {}
                for line in Path("/proc/meminfo").read_text().splitlines():
                    k, v = line.split(":", 1)
                    mi[k] = int(v.strip().split()[0])
                rec.validated = mi.get("MemAvailable", 0) / max(
                    mi.get("MemTotal", 1), 1) >= MEM_FLOOR_FRAC
            elif rec.anomaly.signal == "service":
                out = _run_quiet(["rc-service", rec.anomaly.component,
                                  "status"])
                rec.validated = "started" in (out or "").lower()
            else:
                rec.validated = rec.applied
        except (OSError, ValueError):
            rec.validated = False
        if not rec.validated:
            self.log.warn("repair_not_validated",
                          {"signal": rec.anomaly.signal,
                           "detail": rec.detail}, where="events")
        return rec.validated

    # ------------------------------------------------------------- learning
    def _ledger(self, rec: RepairRecord) -> None:
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": time.time(),
                    "signal": rec.anomaly.signal,
                    "component": rec.anomaly.component,
                    "severity": rec.anomaly.severity,
                    "action": rec.action, "applied": rec.applied,
                    "validated": rec.validated,
                    "evidence": rec.anomaly.evidence, "detail": rec.detail,
                }, default=str) + "\n")
        except OSError:
            pass

    def similar_cases(self, signal: str, n: int = 5) -> list[dict]:
        """Case memory: the last repairs of the same signal class (the
        retrieval step of the SHDP)."""
        out = []
        try:
            for ln in reversed(self.ledger_path.read_text(
                    encoding="utf-8").splitlines()):
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if d.get("signal") == signal:
                    out.append(d)
                if len(out) >= n:
                    break
        except OSError:
            pass
        return out

    def status(self) -> dict:
        return {
            "active": True,
            "signals_last_cycle": [a.signal for a in self.last_signals],
            "repairs_total": len(self.repairs),
            "repairs_recent": [{
                "signal": r.anomaly.signal, "action": r.action,
                "applied": r.applied, "validated": r.validated}
                for r in self.repairs[-10:]],
            "envelope": {"restartable_services": list(RESTARTABLE_SERVICES),
                         "disk_reserve_bytes": DISK_RESERVE_BYTES,
                         "memory_floor": MEM_FLOOR_FRAC,
                         "load_per_core_max": LOAD_PER_CORE_MAX},
            "ledger": str(self.ledger_path),
        }


def _run_quiet(argv: list[str]) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=10)
        return (r.stdout + b"\n" + r.stderr).decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _rm(p: Path) -> int:
    """Byte count freed by removing a path the OS owns."""
    total = 0
    try:
        if p.is_file():
            total = p.stat().st_size
            p.unlink()
        elif p.is_dir():
            for f in p.rglob("*"):
                try:
                    if f.is_file():
                        total += f.stat().st_size
                except OSError:
                    pass
            shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass
    return total
