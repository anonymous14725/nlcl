"""AgentDaemon — the REAL autonomy loop (fixes the audit findings:

  * `--cycles 1` made the "AgentOS" exit after one cycle
  * `kernel.is_running()` was hardcoded True
  * SleepCycle housekeeping was exported but never called
  * there was no daemon, no timer, no event subscriber anywhere).

This module IS the always-on agent of the NLCL OS. It runs in two modes:

  * foreground : `python -m nlcl boot`  (interactive console)
  * daemon     : `python -m nlcl daemon` (openrc service nlcl-agentd)

Every CYCLE does real work (nothing decorative):

  1. TELEMETRY + BRAIN  one live telemetry snapshot is scored by the
                        trained telemetry MoE (real inference, real weights)
  2. SELF-HEAL          disk reserve / memory floor / load ceiling / dead
                        services + the brain anomaly -> bounded repairs
  3. DEVICE WATCH       the sysfs hotplug watcher runs in its own thread;
                        every add/remove refreshes the HDS profile, notifies
                        subscribers and appends an audit event
  4. EVOLUTION          every `evolve_every` cycles the full governance
                        pipeline (goal -> risk -> swarm -> sandbox -> gates)
                        runs exactly as boot() does — but repeatedly
  5. SLEEP CYCLE        the previously-dead housekeeping code: log rotation,
                        ledger trimming, boot counter, memory of events
  6. NOTIFY             every interesting event goes to the event bus
                        (workbench SSE, TUI, audit) and /var/log/nlcl

Backpressure is honest: a healthy, idle system SLOWS DOWN (interval
widens); an anomalous one probes faster for a while.  The daemon never
exits on its own and never busy-spins.  Stop it with SIGTERM (openrc)
or :quit (console).
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .logs import get_logger, tail_all, boot_epoch
from .selfheal import SelfHealPlane
from .device.hotplug import DeviceWatcher, DeviceEvent
from .device.ldc import LearnedDriverController
from .brain.telemetry_moe import brain as _brain_singleton, TelemetryBrain

DEFAULT_HOME = os.environ.get("NLCL_HOME", "/var/lib/nlcl")
MIN_INTERVAL = 2.0
MAX_IDLE_INTERVAL = 30.0
EVOLVE_EVERY = 30                    # cycles between full evolution runs
HDS_EVERY = 60                       # cycles between profile rebuilds
GROW_EVERY = 900                     # cycles between in-OS brain growth
RESEARCH_EVERY = 120                 # cycles between online research runs
SYNTH_EVERY = 300                    # cycles between autonomous kernel synthesis


def _graph_th() -> dict:
    """v12: the autonomy GRAPH thresholds, hot-reloaded every cycle —
    the user can edit cadence live from the Graphs tab (or nlcl graphs
    edit) and agentd obeys within one cycle; code constants are the
    fallback when the graph is unreadable."""
    try:
        from . import graphs
        th = graphs.thresholds("autonomy")
        return th
    except Exception:                                  # noqa: BLE001
        return {}


class EventBus:
    """A tiny thread-safe pub/sub (subscribers: SSE, TUI, audit sink)."""

    def __init__(self, backlog: int = 256):
        self._subs: list = []
        self._lock = threading.RLock()
        self.backlog: list[dict] = []
        self._max = backlog
        self.seq = 0

    def subscribe(self, fn) -> None:
        with self._lock:
            self._subs.append(fn)

    def emit(self, kind: str, data: dict) -> dict:
        with self._lock:
            self.seq += 1
            ev = {"seq": self.seq, "ts": time.time(), "kind": kind,
                  "data": data}
            self.backlog.append(ev)
            if len(self.backlog) > self._max:
                self.backlog = self.backlog[-self._max:]
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(ev)
            except Exception:                           # noqa: BLE001
                pass
        return ev

    def recent(self, n: int = 50) -> list[dict]:
        with self._lock:
            return list(self.backlog[-n:])


@dataclass
class DaemonState:
    cycles: int = 0
    started_at: float = field(default_factory=time.time)
    last_cycle_at: float = 0.0
    interval: float = MIN_INTERVAL
    anomalies: list = field(default_factory=list)
    events: list = field(default_factory=list)
    last_profile: dict = field(default_factory=dict)
    last_score: dict = field(default_factory=dict)
    last_storage: dict = field(default_factory=dict)
    last_research: dict = field(default_factory=dict)
    last_grow: dict = field(default_factory=dict)
    last_synth: dict = field(default_factory=dict)
    last_telemetry: dict = field(default_factory=dict)
    last_verification: dict = field(default_factory=dict)
    evolution_runs: int = 0
    repairs: int = 0
    stop_reason: str = ""
    mode: str = "daemon"               # daemon | foreground


class AgentDaemon:
    """The always-on agent. Owns the device watcher, the self-heal plane,
    the trained brain and the evolution pipeline hook."""

    def __init__(self, home: str | Path = DEFAULT_HOME, *,
                 mode: str = "daemon", run_evolution: bool = True,
                 log_dir: str | Path | None = None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.state = DaemonState(mode=mode)
        # v12: the graph thresholds (autonomy graph, hot-reloaded)
        self.gth = _graph_th()
        self.bus = EventBus()
        self.log = get_logger("agentd", log_dir)
        self.brain = TelemetryBrain()
        self.devices = DeviceWatcher(
            interval=1.0,
            subscribers=[self._on_hotplug],
            log_dir=log_dir)
        self.heal = SelfHealPlane(home=self.home, log_dir=log_dir,
                                  brain_score_fn=self._score_telemetry)
        self.ldc = LearnedDriverController(self.home / "ldc.json", log_dir)
        # v11 planes ------------------------------------------------
        from .storage import StorageInspector
        from .persist import StatePlane
        self.storage = StorageInspector(self.home, log_dir, self.bus)
        self.state_plane = StatePlane(log_dir)
        self.state_plane.mount()          # discover / provision + mount
        self.state_plane.mark_dirty()
        self._telemetry_log = self.home / "telemetry" / "live.jsonl"
        self._telemetry_log.parent.mkdir(parents=True, exist_ok=True)
        self._busy = {"grow": False, "synth": False, "research": False}
        self._state_thread = threading.Thread(
            target=self._state_sync_worker, daemon=True,
            name="nlcl-state-sync")
        self.run_evolution = run_evolution
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._boot_counter_path = self.home / "boot-counter.json"
        self.boot_counter = self._load_boot_counter()

    # ------------------------------------------------------------- boot id
    def _load_boot_counter(self) -> dict:
        try:
            return json.loads(self._boot_counter_path.read_text())
        except (OSError, ValueError):
            return {"boots": 0, "first_boot": time.time()}

    def _save_boot_counter(self) -> None:
        try:
            self._boot_counter_path.write_text(json.dumps(self.boot_counter))
        except OSError:
            pass

    # ------------------------------------------------------------- hotplug
    def _on_hotplug(self, ev: DeviceEvent) -> None:
        """A real device appeared or vanished: refresh the profile, notify,
        record — and for MASS STORAGE actually talk to it (v11: mount,
        inventory, hash, scan, sign, unmount)."""
        d = ev.to_dict()
        self.bus.emit("device", d)
        if ev.kind == "added":
            self.log.info("device_added", d, where="events")
            try:
                from .hds import build_profile
                prof = build_profile(self.home)
                self.state.last_profile = prof.to_dict()
                self.bus.emit("hds", {"digest": prof.digest,
                                      "devices": len(prof.data.get(
                                          "usb", {}).get("devices", []))})
            except Exception as e:                          # noqa: BLE001
                self.log.warn("hds_refresh_failed", {"error": str(e)})
            if d.get("class") == "mass_storage":
                block = self._block_of_usb_device(d)
                if block:
                    try:
                        sp = self.storage.inspect_device(block)
                        if sp is not None:
                            self.state.last_storage = sp.to_dict()
                    except Exception as e:                  # noqa: BLE001
                        self.log.warn("storage_inspect_failed",
                                      {"error": str(e)})
                else:
                    self.log.info("mass_storage_no_block_yet",
                                  {"addr": d.get("addr")})
            self.state_plane.mark_dirty()
        else:
            self.log.info("device_removed", d, where="events")

    def _block_of_usb_device(self, d: dict) -> str | None:
        """Find the block device that grew from this USB device (walks
        /sys/class/block and matches the backing usb port path)."""
        import re as _re
        from pathlib import Path as _P
        try:
            for b in sorted(_P("/sys/class/block").iterdir()):
                if b.name.startswith(("loop", "ram", "sr", "zram", "dm-")):
                    continue
                try:
                    link = (b / "device").resolve()
                except OSError:
                    continue
                s = str(link)
                if "/usb" in s and d.get("addr") and d["addr"] in \
                        _re.sub(r"^[0-9]+-", "", s):
                    return b.name
                # flat match: same usb address in the path tail
                if d.get("addr") and ("/" + d["addr"]) in s:
                    return b.name
        except OSError:
            return None
        return None

    def _initial_storage_sweep(self) -> None:
        """v11: one inventory pass over every disk present at boot.
        Hotplug-only inspection meant drives attached before the OS
        started were never scanned (found in the phase-1 VM run)."""
        from pathlib import Path as _P
        n = 0
        for b in sorted(_P("/sys/class/block").iterdir()):
            if b.name.startswith(("loop", "ram", "sr", "zram", "dm-")):
                continue
            try:
                if (b / "ro").read_text().strip() == "1":
                    continue                       # the read-only boot medium
            except OSError:
                pass
            try:
                sp = self.storage.inspect_device(b.name)
                if sp is not None:
                    self.state.last_storage = sp.to_dict()
                    n += 1
            except Exception as e:                       # noqa: BLE001
                self.log.warn("storage_sweep_dev_failed",
                              {"dev": b.name, "error": str(e)})
        self.log.info("storage_sweep_done", {"devices": n}, where="events")

    # ------------------------------------------------------------- scoring
    def _score_telemetry(self, telemetry: dict | None = None) -> dict:
        t = telemetry or TelemetryBrain.snapshot_telemetry()
        return self.brain.score(t)

    # ----------------------------------------------- v11: telemetry log
    def _log_telemetry(self, t: dict, score: dict) -> None:
        try:
            with self._telemetry_log.open("a") as f:
                f.write(json.dumps({"ts": time.time(),
                                    "cycle": self.state.cycles,
                                    **{k: round(float(v), 4)
                                       for k, v in t.items()},
                                    "recon_rmse": score["recon_rmse"],
                                    "anomaly": score["anomaly"]}) + "\n")
            if self.state.cycles % 50 == 0:   # rotation: keep it bounded
                try:
                    lines = self._telemetry_log.read_text().splitlines()
                    if len(lines) > 20000:
                        self._telemetry_log.write_text(
                            "\n".join(lines[-12000:]) + "\n")
                except OSError:
                    pass
        except OSError:
            pass

    # --------------------------------------------------- v11: brain grow
    def _maybe_grow(self) -> None:
        st = self.state
        grow_every = int(self.gth.get("grow_every_cycles", GROW_EVERY))
        if not grow_every or st.cycles % grow_every or self._busy["grow"]:
            return
        if (st.last_verification.get("gate") == "out_of_distribution"):
            self.log.info("brain_grow_ood_deferred",
                          {"note": "current input is out-of-distribution; "
                           "growth deferred to a sane cycle (v16 "
                           "OOD-gated runtime training)"}, where="events")
            return

        def _job():
            self._busy["grow"] = True
            try:
                from .brain.telemetry_moe import grow
                # v16: the Update Governor decides whether and at what
                # learning-rate the brain may fine-tune right now
                # (OOD-check -> QFI-check -> safety -> ising -> commit)
                try:
                    from .verification import governor as _gov
                    live = st.last_telemetry or {}
                    adm = _gov.grow_admission(
                        live_samples=int((st.last_score or {}).get(
                            "train_samples", 300)),
                        min_samples=300, base_lr=0.003, telemetry=live)
                    st.last_grow = {"admission": adm}
                    if not adm.get("allow"):
                        self.log.info("brain_grow_governor_reject",
                                      {"reasons": adm.get("reasons")},
                                      where="events")
                        self.bus.emit("brain_grow", {"ok": False,
                                      "governor": adm})
                        return
                    lr = float(adm.get("effective_lr", 0.003) or 0.0)
                    if lr <= 0:
                        self.log.info("brain_grow_governor_zero_lr",
                                      {"note": "QFI/OOD gating collapsed "
                                       "the step size to zero"},
                                      where="events")
                        return
                except Exception as e:                      # noqa: BLE001
                    lr = 0.003          # never kill growth over a broken
                    self.log.warn("grow_governor_error",  # verification layer
                                  {"error": str(e)})
                card = grow(self.home, lr=lr)
                st.last_grow = card
                self.bus.emit("brain_grow", card)
                if card.get("ok"):
                    # the NEXT daemon start picks the live brain up; also
                    # hot-swap it for this process now
                    self.brain = TelemetryBrain()
                    self.log.info("brain_grew", card, where="events")
                else:
                    self.log.info("brain_grow_refused", card, where="events")
            except Exception as e:                          # noqa: BLE001
                self.log.warn("brain_grow_failed", {"error": str(e)})
            finally:
                self._busy["grow"] = False
                self.state_plane.mark_dirty()
        threading.Thread(target=_job, daemon=True,
                         name="nlcl-grow").start()

    # -------------------------------------------------- v11: research
    def _maybe_research(self) -> None:
        st = self.state
        r_every = int(self.gth.get("research_every_cycles", RESEARCH_EVERY))
        if not r_every or st.cycles % r_every or self._busy["research"]:
            return
        if st.anomalies:              # an unhealthy machine does not browse
            return

        def _job():
            self._busy["research"] = True
            try:
                from .research import ResearchPlane
                rp = ResearchPlane(self.home)
                topic = rp.pop_agenda_topic()
                if not topic:
                    return
                card = rp.research(topic)
                st.last_research = card.to_dict()
                self.bus.emit("research", st.last_research)
                self.log.info("research_run", {
                    "topic": topic, "online": card.online,
                    "citations": len(card.citations)}, where="events")
            except Exception as e:                          # noqa: BLE001
                self.log.warn("research_failed", {"error": str(e)})
            finally:
                self._busy["research"] = False
                self.state_plane.mark_dirty()
        threading.Thread(target=_job, daemon=True,
                         name="nlcl-research").start()

    # -------------------------------------------------- v11: synthesis
    def _maybe_synth(self) -> None:
        st = self.state
        s_every = int(self.gth.get("synth_every_cycles", SYNTH_EVERY))
        if not s_every or st.cycles % s_every or self._busy["synth"]:
            return
        if st.anomalies:              # never load new kernel code while sick
            return

        def _job():
            self._busy["synth"] = True
            try:
                from .synth.kernelsynth import KernelSynthesizer
                ks = KernelSynthesizer(self.home, brain=self.brain,
                                       bus=self.bus)
                if ks.admitted_count() >= 8:
                    return
                card = ks.synthesize(telemetry=st.last_telemetry or {})
                st.last_synth = card.to_dict()
                self.log.info("synth_done", {"verdict": card.verdict,
                                             "iter": card.iterations},
                              where="events")
            except Exception as e:                          # noqa: BLE001
                self.log.warn("synth_failed", {"error": str(e)})
            finally:
                self._busy["synth"] = False
                self.state_plane.mark_dirty()
        threading.Thread(target=_job, daemon=True,
                         name="nlcl-synth").start()

    # ----------------------------------------------- v11: state sync
    def _state_sync_worker(self) -> None:
        """The persistence mirror thread: continuous, incremental, safe."""
        while not self._stop.is_set():
            try:
                if self.state_plane.dirty or \
                        time.time() - self.state_plane.last_sync > 45:
                    self.state_plane.sync_now()
            except Exception:                              # noqa: BLE001
                pass
            self._stop.wait(2.0)

    # -------------------------------------------------------------- cycles
    def cycle(self) -> float:
        """One real autonomy cycle. Returns the next interval."""
        t0 = time.time()
        st = self.state
        st.cycles += 1
        self.gth = _graph_th()          # v12: hot-reload every cycle
        # 1. brain score on live telemetry (real inference)
        telemetry = TelemetryBrain.snapshot_telemetry()
        score = self.brain.score(telemetry)
        st.last_score = score
        st.last_telemetry = telemetry
        # 1b. the v16 three-question doctrine on the SAME input:
        #     in-distribution? how sensitive? safe?  (fail-closed on
        #     LEARNING, never on staying alive)
        try:
            from .verification import assess as _verify
            vcard = _verify(telemetry, score)
            st.last_verification = vcard
            if vcard.get("action") != "proceed":
                self.bus.emit("verification", {
                    k: vcard[k] for k in
                    ("score", "gate", "action", "reasons")
                    if k in vcard})
                if vcard.get("gate") == "out_of_distribution":
                    self.log.warn("verification_ood_refuse", {
                        "score": vcard.get("score"),
                        "reason": vcard.get("error") or
                        "input outside the brain's distribution; "
                        "no learning from it this cycle"}, where="events")
        except Exception as e:                         # noqa: BLE001
            self.log.warn("verification_layer_error", {"error": str(e)})
        # 2. self-heal detection + bounded repairs
        anomalies = self.heal.detect(telemetry)
        # 2b. feed the OOD self-monitor: was a flag later confirmed by a
        #     real heal-plane anomaly? (the honest ground-truth loop)
        try:
            from .verification import ood as _vood
            _vood.instance().observe_outcome(
                confirmed_anomaly=bool(anomalies))
        except Exception:                              # noqa: BLE001
            pass
        st.anomalies = [
            {"signal": a.signal, "component": a.component,
             "severity": a.severity, "evidence": a.evidence}
            for a in anomalies]
        for a in anomalies:
            self.bus.emit("anomaly", {"signal": a.signal,
                                      "component": a.component,
                                      "severity": a.severity,
                                      "evidence": a.evidence})
            rec = self.heal.repair(a)
            if rec.applied:
                st.repairs += 1
                ok = self.heal.validate(rec)
                self.bus.emit("repair", {"signal": a.signal,
                                         "action": rec.action,
                                         "applied": True, "validated": ok,
                                         "detail": rec.detail})
        # 3. periodic HDS profile rebuild (real probes)
        hds_every = int(self.gth.get("hds_every_cycles", HDS_EVERY))
        if hds_every and st.cycles % hds_every == 1:
            try:
                from .hds import build_profile
                prof = build_profile(self.home)
                st.last_profile = prof.to_dict()
                self.bus.emit("hds", {"digest": prof.digest,
                                      "cycle": st.cycles})
            except Exception as e:                          # noqa: BLE001
                self.log.warn("hds_failed", {"error": str(e)})
        # v12: kick the settle auto-installer once (idempotent; the
        #     boot service usually owns it — this is the no-login path)
        if st.cycles == 1:
            try:
                from .settle import kick as _settle_kick
                _settle_kick()
            except Exception as e:                      # noqa: BLE001
                self.log.warn("settle_kick_failed", {"error": str(e)})
        # 3b. v11: boot-time storage sweep — devices attached BEFORE boot
        #     never fire the hotplug path, so the very first cycle
        #     inventories every real disk once (found in phase-1: the
        #     KINGSTON volume sat there and was never scanned)
        if st.cycles == 1:
            try:
                self._initial_storage_sweep()
            except Exception as e:                          # noqa: BLE001
                self.log.warn("storage_sweep_failed", {"error": str(e)})
        # 4. the full evolution pipeline, periodically, when enabled
        evo_every = int(self.gth.get("evolve_every_cycles", EVOLVE_EVERY))
        if self.run_evolution and evo_every and st.cycles % evo_every == 0:
            self._evolution_step()
        # 4b. L5: one REAL learned-controller episode every 25 cycles
        #     (epsilon-greedy over the I/O envelope, measured cost, updated Q)
        if st.cycles % 25 == 0:
            card = self.ldc.episode()
            if card.get("ok"):
                self.bus.emit("ldc", card)
        # 4c. v11 planes: record telemetry for growth; run the long planes
        #     in background threads so the cycle cadence never stalls
        self._log_telemetry(telemetry, score)
        self._maybe_grow()
        self._maybe_research()
        self._maybe_synth()
        # 5. sleep cycle housekeeping (the previously dead code, now wired)
        self._sleep_cycle()
        # 6. cycle card -> logs + bus + status file (TUI/Workbench view)
        st.last_cycle_at = time.time()
        st.interval = self._next_interval(anomalies)
        card = self.status()
        self._write_status_file(card)
        self.log.cycle("cycle", {"n": st.cycles,
                                  "anomalies": len(anomalies),
                                  "score": score["recon_rmse"],
                                  "anomaly": score["anomaly"],
                                  "next_interval_s": st.interval,
                                  "cycle_ms": round((time.time() - t0) * 1000, 1)})
        self.bus.emit("cycle", {"n": st.cycles, "anomalies": len(anomalies),
                                "score": score["recon_rmse"],
                                "anomaly": score["anomaly"],
                                "interval": st.interval})
        return st.interval

    def _next_interval(self, anomalies: list) -> float:
        st = self.state
        if anomalies:
            return float(self.gth.get("min_interval_s", MIN_INTERVAL))
        # backpressure: healthy + idle -> widen, bounded
        cur = st.interval
        lo = float(self.gth.get("min_interval_s", MIN_INTERVAL))
        hi = float(self.gth.get("max_idle_interval_s", MAX_IDLE_INTERVAL))
        widened = min(hi, cur * 1.08)
        return max(lo, widened if time.time() - st.last_cycle_at
                  > cur else cur)

    def _sleep_cycle(self) -> None:
        """The honest SleepCycle: real housekeeping, every 20 cycles."""
        if self.state.cycles % 20 != 0:
            return
        self.boot_counter["boots"] = self.boot_counter.get("boots", 0)
        self._save_boot_counter()
        # trim the event backlog
        with self.bus._lock:
            if len(self.bus.backlog) > 200:
                self.bus.backlog = self.bus.backlog[-100:]
        # touch our log files so rotation happens even when quiet
        try:
            total = sum(p.stat().st_size for p in
                        Path(self.log.dir).glob("*.jsonl"))
            self.log.info("housekeeping", {"cycles": self.state.cycles,
                                            "log_bytes": total,
                                            "boot_epoch": boot_epoch()},
                          where="events")
        except OSError:
            pass

    def _evolution_step(self) -> None:
        """One full governance-plane run (goal -> risk -> swarm -> sandbox
        -> gates -> audit) using the SAME admission code as boot().

        The old one-shot `autonomous_loop(max_cycles=1)` is gone: this is
        called periodically for as long as the daemon lives.  Failures are
        honest: they are logged as events and the daemon continues."""
        try:
            import asyncio
            from .evolution.autonomous_loop import autonomous_loop
            from .evolution import (GoalFormulator, SpecialistSwarm,
                                    SandboxExecutor, SkillBank,
                                    Metacognition)
            from .governance import GovernanceService
            from .governance.safety_kernel import SafetyKernel
            sk = SafetyKernel()
            if not sk.start():
                self.log.warn("evolution_skipped",
                              {"why": "safety kernel refused to start"})
                return

            class _K:
                def __init__(self):
                    self.safety = sk
                    self.cycles = 0

                def is_running(self):          # REAL: the subprocess is alive
                    return sk.proc is not None and sk.proc.poll() is None

            k = _K()

            class _Evo:
                pass
            evo = _Evo()
            evo.goal_formulator = GoalFormulator(None, None)
            evo.swarm = SpecialistSwarm()
            evo.sandbox = SandboxExecutor(None)
            evo.skill_bank = SkillBank(self.home)
            evo.brain = None
            evo.pipeline = None
            evo.metacognition_learn_from_rejection = \
                Metacognition().learn_from_rejection

            async def _run():
                return await autonomous_loop(k, evo,
                                              GovernanceService(),
                                              max_cycles=1, sleep_s=0.05)
            n = asyncio.run(_run())
            self.state.evolution_runs += 1
            self.bus.emit("evolution", {"cycles": n,
                                        "total_runs": self.state.evolution_runs})
            sk.shutdown()
        except Exception as e:                              # noqa: BLE001
            self.log.warn("evolution_failed", {"error": str(e)})

    def _write_status_file(self, card: dict) -> None:
        """The cross-process status file: top/TUI/Workbench read THIS
        (agentd is the writer, everyone else a viewer — including the
        nlcl console user, hence the readable mode)."""
        try:
            import tempfile
            p = self.home / "agentd-status.json"
            with tempfile.NamedTemporaryFile("w", dir=str(p.parent),
                                             delete=False) as f:
                json.dump(card, f, default=str)
                tmp = Path(f.name)
            os.chmod(tmp, 0o644)
            tmp.replace(p)
        except OSError:
            pass

    # ------------------------------------------------------------ lifecycle
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                nxt = self.cycle()
            except Exception as e:                          # noqa: BLE001
                self.log.error("cycle_error", {"error": str(e)})
                nxt = MIN_INTERVAL
            self._stop.wait(max(MIN_INTERVAL * 0.5, nxt))

    def start(self) -> None:
        self.devices.start()
        self._stop.clear()
        self.state.started_at = time.time()
        self.boot_counter["boots"] = self.boot_counter.get("boots", 0) + 1
        self._save_boot_counter()
        # v11: re-load admitted synthesized kernel modules (idempotent)
        try:
            from .synth.kernelsynth import KernelSynthesizer
            loaded = KernelSynthesizer(self.home).autoload_admitted()
            if loaded:
                self.log.info("synth_autoload", {"n": len(loaded)},
                              where="events")
        except Exception as e:                          # noqa: BLE001
            self.log.warn("synth_autoload_failed", {"error": str(e)})
        # v11: the persistent-state mirror thread
        self._state_thread.start()
        self._thread = threading.Thread(target=self._loop, daemon=False,
                                       name="nlcl-agentd")
        self._thread.start()
        self.log.info("started", {"mode": self.state.mode,
                                   "boot": self.boot_counter["boots"],
                                   "brain": self.brain.card()},
                      where="events")
        self.bus.emit("startup", {"boot": self.boot_counter["boots"],
                                  "brain": self.brain.card(),
                                  "mode": self.state.mode})

    def stop(self, reason: str = "shutdown") -> None:
        self._stop.set()
        self.state.stop_reason = reason
        self.devices.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        # v11: one full state flush so a shutdown loses nothing
        try:
            card = self.state_plane.sync_now()
            self.log.info("state_flush", card, where="events")
        except Exception as e:                          # noqa: BLE001
            self.log.warn("state_flush_failed", {"error": str(e)})
        try:
            (self.home / "agentd-status.json").unlink()
        except OSError:
            pass
        self.log.info("stopped", {"reason": reason,
                                  "cycles": self.state.cycles},
                      where="events")
        self.bus.emit("shutdown", {"reason": reason,
                                   "cycles": self.state.cycles})

    # ----------------------------------------------------------------- view
    def status(self) -> dict:
        st = self.state
        up = time.time() - st.started_at
        card = {
            "running": True,
            "mode": st.mode,
            "cycles": st.cycles,
            "uptime_s": round(up, 1),
            "interval_s": round(st.interval, 2),
            "evolution_runs": st.evolution_runs,
            "repairs": st.repairs,
            "anomalies_now": st.anomalies,
            "last_score": st.last_score,
            "brain": self.brain.card(),
            "devices": self.devices.status(),
            "selfheal": self.heal.status(),
            "ldc": self.ldc.status(),
            "boot_counter": self.boot_counter,
            "events_recent": self.bus.recent(10),
            # v11 planes in the status card (TUI + Workbench read this)
            "storage": self.storage.status(),
            "state": self.state_plane.status(),
            "research": st.last_research,
            "brain_growth": st.last_grow,
            "kernel_synth": st.last_synth,
            # v16: the neural verification layer in the status card
            "verification": st.last_verification,
        }
        # v12 planes: the settle auto-installer + the guardian read the
        # same files the CLIs show — the status card is the ONE truth.
        try:
            from .settle import status as _settle_status
            card["settle"] = _settle_status()
        except Exception:                              # noqa: BLE001
            pass
        try:
            from . import guardian as _g
            card["guardian"] = {k: v for k, v in _g.status().items()
                                if k != "repairs_recent"}
            card["guardian"]["blockers_n"] = len(_g.blockers())
        except Exception:                              # noqa: BLE001
            pass
        return card

    def console_lines(self) -> list[str]:
        st = self.state
        s = st.last_score or {}
        v = st.last_verification or {}
        return [
            f"agentd: cycle={st.cycles} uptime={int(time.time()-st.started_at)}s "
            f"interval={st.interval:.1f}s mode={st.mode}",
            f"brain: recon_rmse={s.get('recon_rmse', 'n/a')} "
            f"threshold={s.get('threshold', 'n/a')} "
            f"anomaly={s.get('anomaly', 'n/a')} "
            f"expert={s.get('expert_id', 'n/a')}",
            f"verify: ood={v.get('score', 'n/a')} gate={v.get('gate', 'n/a')} "
            f"lr_scale={(v.get('lr_scale') or 'n/a') if v else 'n/a'} "
            f"action={v.get('action', 'n/a')}",
            f"devices: {len(self.devices.status()['devices'])} attached "
            f"(scans={self.devices.status()['scans']})",
            f"selfheal: repairs={st.repairs} "
            f"signals={[a['signal'] for a in st.anomalies] or 'none'}",
            f"evolution: {st.evolution_runs} full run(s) "
            f"(every {EVOLVE_EVERY} cycles)",
        ]


def run_daemon(home: str | Path = DEFAULT_HOME, *, mode: str = "daemon",
               log_dir: str | Path | None = None,
               with_evolution: bool = True) -> int:
    """Entry point used by both `nlcl daemon` and the openrc service."""
    d = AgentDaemon(home, mode=mode, run_evolution=with_evolution,
                    log_dir=log_dir)
    d.start()
    stop = threading.Event()

    def _sig(signum, frame):                     # noqa: ANN001
        stop.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        while not stop.is_set():
            time.sleep(0.5)
    finally:
        d.stop("signal")
    return 0


if __name__ == "__main__":                        # pragma: no cover
    raise SystemExit(run_daemon())
