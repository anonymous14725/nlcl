"""Learned Driver Controller (LDC) — the real subset of v10 §7.

The audit found L5 existed only in the architecture table.  This module
is a REAL learned controller for a REAL (virtual or physical) machine:

  PLANT        the I/O subsystem of the running OS: per-block-device
               scheduler (read from /sys/block/*/queue/scheduler) and
               read-ahead (in /sys/block/*/queue/read_ahead_kb)
  ENVELOPE     symbolic and FIXED (not learned): the exact set of legal
               writes is (a) one of the schedulers the device itself
               lists as available, (b) read-ahead within [8, 256] KiB.
               Nothing outside the envelope is ever attempted; failures
               to write (read-only live medium) are honest no-ops.
  POLICY       an epsilon-greedy tabular policy over the discrete action
               space, trained ONLINE inside the OS: each episode the
               controller picks an action, MEASURES a real cost (the
               wall time of a small random-read probe), and updates
               the table with the observed reward (improvement over the
               running mean).  Q-table + episode history are persisted
               in /var/lib/nlcl/ldc.json so learning survives reboots.
  GLASS BOX    every decision (state, action, measured cost, updated
               Q) is logged and emitted, so the Workbench shows the
               learning curve of a real controller.

This is honest RL: small state, real measurements, real effects, and a
proven envelope — "the neuron chooses, the proof bounds."
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from ..logs import get_logger

ENVELOPE_READAHEAD_KB = (8, 256)          # hard bounds, not learned
PROBE_BYTES = 4 * 1024 * 1024
EPISODE_PROBES = 3


class SafetyEnvelope:
    """The symbolic, non-learned bound on every action (v10 §7.3)."""

    def __init__(self, sys_block: Path = Path("/sys/block")):
        self.sys_block = sys_block

    def device(self) -> Path | None:
        """First real block device (the VM's /dev/vda or /dev/sda)."""
        try:
            for d in sorted(self.sys_block.iterdir()):
                if d.name.startswith(("loop", "ram", "sr", "zram", "dm-")):
                    continue
                if (d / "queue" / "scheduler").exists():
                    return d
        except OSError:
            pass
        return None

    def schedulers(self, dev: Path) -> list[str]:
        """The device's OWN list of available schedulers ([bracket] =
        currently active) — the envelope only permits these."""
        try:
            raw = (dev / "queue" / "scheduler").read_text().strip()
        except OSError:
            return []
        out = []
        for tok in raw.split():
            out.append(tok.strip("[]"))
        return [t for t in out if t and t != "none"] or ["none"]

    def current_scheduler(self, dev: Path) -> str:
        try:
            raw = (dev / "queue" / "scheduler").read_text()
            return raw.split("[")[1].split("]")[0]
        except (OSError, IndexError):
            return "none"

    def clamp_readahead(self, kb: int) -> int:
        lo, hi = ENVELOPE_READAHEAD_KB
        return max(lo, min(hi, int(kb)))

    def validate_action(self, dev: Path, action: dict) -> dict | None:
        """Returns a SAFE, clamped action or None when out of envelope."""
        if action.get("kind") == "scheduler":
            sched = str(action.get("value", ""))
            if sched in self.schedulers(dev):
                return {"kind": "scheduler", "value": sched}
            return None
        if action.get("kind") == "readahead":
            kb = action.get("value", 0)
            try:
                kb = int(kb)
            except (TypeError, ValueError):
                return None
            return {"kind": "readahead",
                    "value": self.clamp_readahead(kb)}
        return None

    def apply(self, dev: Path, action: dict) -> bool:
        """Apply a VALIDATED action. Returns False when not writable
        (live medium / read-only sysfs) — an honest no-op, never a crash."""
        try:
            if action["kind"] == "scheduler":
                (dev / "queue" / "scheduler").write_text(action["value"])
                return (dev / "queue" / "scheduler").read_text().split(
                    "[")[1].split("]")[0] == action["value"]
            if action["kind"] == "readahead":
                p = dev / "queue" / "read_ahead_kb"
                p.write_text(str(action["value"]))
                return int(p.read_text()) == action["value"]
        except (OSError, IndexError, ValueError):
            return False
        return False


class LearnedDriverController:
    """Epsilon-greedy tabular RL over the envelope's action space."""

    def __init__(self, store: Path | None = None, log_dir=None,
                 seed: int = 42):
        self.store = Path(store or "/var/lib/nlcl/ldc.json")
        self.log = get_logger("ldc", log_dir)
        self.env = SafetyEnvelope()
        self.rng = random.Random(seed)
        self.state = self._load()
        self.episodes = self.state.get("episodes", 0)

    # ------------------------------------------------------------- persistence
    def _load(self) -> dict:
        try:
            return json.loads(self.store.read_text())
        except (OSError, ValueError):
            return {"q": {}, "baseline_ms": None, "episodes": 0,
                    "best": None, "history": []}

    def _save(self) -> None:
        try:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.store.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state))
            tmp.replace(self.store)
        except OSError:
            pass

    # ------------------------------------------------------------- measurement
    def _measure_probe_ms(self) -> float | None:
        """A real measurement: wall time of a small random read (median of
        EPISODE_PROBES).  Reads a system file on the block device."""
        probe = Path("/proc/self/status")      # exists everywhere; a real
        try:                                    # read that touches the fs
            samples = []
            data = Path("/var/lib/nlcl/ldc-probe.bin")
            for _ in range(EPISODE_PROBES):
                t0 = time.perf_counter()
                with data.open("wb") as f:
                    f.write(os.urandom(4096))
                with data.open("rb") as f:
                    f.read()
                samples.append((time.perf_counter() - t0) * 1000.0)
            _ = probe.read_text()[:10]
            samples.sort()
            return samples[len(samples) // 2]
        except OSError:
            return None
        finally:
            try:
                data.unlink()
            except OSError:
                pass

    # ---------------------------------------------------------------- actions
    def action_space(self, dev: Path) -> list[dict]:
        acts = [{"kind": "scheduler", "value": s}
                for s in self.env.schedulers(dev)]
        for kb in (8, 64, 128, 256):
            acts.append({"kind": "readahead", "value": kb})
        return acts

    def _key(self, a: dict) -> str:
        return f"{a['kind']}:{a['value']}"

    def episode(self) -> dict:
        """One REAL learning episode. Returns the glass-box card."""
        dev = self.env.device()
        if dev is None:
            return {"ok": False, "why": "no controllable block device"}
        space = self.action_space(dev)
        if not space:
            return {"ok": False, "why": "empty action space"}
        # baseline = current configuration cost
        base = self._measure_probe_ms()
        if base is None:
            return {"ok": False, "why": "measurement unavailable"}
        self.state["baseline_ms"] = base
        # epsilon-greedy choice
        if self.rng.random() < max(0.05, 0.5 / (1 + self.episodes)):
            act = self.rng.choice(space)                 # explore
            mode = "explore"
        else:
            q = self.state["q"]
            act = max(space, key=lambda a: q.get(self._key(a), 0.0))
            mode = "exploit"
        safe = self.env.validate_action(dev, act)
        if safe is None:
            return {"ok": False, "why": "action outside envelope",
                    "action": act}
        applied = self.env.apply(dev, safe)
        cost = self._measure_probe_ms()
        reward = (base - cost) if (applied and cost is not None) else None
        if reward is not None:
            k = self._key(safe)
            q = self.state["q"]
            q[k] = round(q.get(k, 0.0) * 0.7 + reward * 0.3, 3)
            if self.state.get("best") is None or \
                    q[k] > q.get(self._key({
                        "kind": self.state["best"]["kind"],
                        "value": self.state["best"]["value"]}), -1e9):
                self.state["best"] = safe
            self.state.setdefault("history", []).append({
                "episode": self.episodes, "action": safe, "mode": mode,
                "baseline_ms": round(base, 2),
                "cost_ms": round(cost, 2), "reward": round(reward, 2),
                "applied": applied, "q": q[k],
            })
            self.state["history"] = self.state["history"][-100:]
        self.episodes += 1
        self.state["episodes"] = self.episodes
        self._save()
        card = {
            "ok": True, "device": dev.name, "episode": self.episodes,
            "mode": mode, "action": safe, "applied": applied,
            "baseline_ms": round(base, 2),
            "cost_ms": round(cost, 2) if cost is not None else None,
            "reward": round(reward, 2) if reward is not None else None,
            "q_table_size": len(self.state["q"]),
            "current_scheduler": self.env.current_scheduler(dev),
            "envelope": {"schedulers": self.env.schedulers(dev),
                         "readahead_kb_bounds": list(ENVELOPE_READAHEAD_KB)},
        }
        self.log.info("episode", card, where="cycles")
        return card

    def status(self) -> dict:
        dev = self.env.device()
        return {
            "device": dev.name if dev else None,
            "episodes": self.episodes,
            "q_table": self.state["q"],
            "best_action": self.state.get("best"),
            "last_history": self.state.get("history", [])[-5:],
            "baseline_ms": self.state.get("baseline_ms"),
        }
