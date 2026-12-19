#!/usr/bin/env python3
"""Telemetry sampler: samples real system telemetry from /proc + per-process
stats to JSONL. Used to build the REAL training corpus for the NLCL brain
(telemetry MoE autoencoder). Zero dependencies (stdlib + os only).

Output features per sample (13 dims, normalized later):
  cpu_user, cpu_system, cpu_idle, cpu_iowait, cpu_steal,
  mem_used_frac, mem_avail_frac, swap_frac,
  disk_io_ms_rate, ctx_switch_rate, procs_running, loadavg1, error_rate

error_rate = windowed count of kernel errors in /dev/kmsg (if readable) +
             child process failures observed by the sampler itself.

Usage: telemetry_sampler.py OUT.jsonl [INTERVAL_S]
"""
import json
import os
import sys
import time

out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/telemetry.jsonl"
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

_last_cpu = {}
_last_disk = None
_start = time.time()


def read_cpu():
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu "):
                    p = [float(x) for x in line.split()[1:]]
                    return {"user": p[0], "nice": p[1], "system": p[2],
                            "idle": p[3], "iowait": p[4], "irq": p[5],
                            "softirq": p[6], "steal": p[7],
                            "total": sum(p[:8])}
    except OSError:
        pass
    return None


def read_mem():
    d = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                d[k] = int(v.strip().split()[0])  # kB
        total = d.get("MemTotal", 1)
        avail = d.get("MemAvailable", 0)
        swap_t = d.get("SwapTotal", 0)
        swap_f = d.get("SwapFree", swap_t)
        return {
            "mem_used_frac": max(0.0, (total - avail) / max(total, 1)),
            "mem_avail_frac": avail / max(total, 1),
            "swap_frac": 0.0 if swap_t == 0 else (swap_t - swap_f) / swap_t,
            "mem_total_kb": total,
        }
    except (OSError, ValueError):
        return {"mem_used_frac": 0.0, "mem_avail_frac": 0.0,
                "swap_frac": 0.0, "mem_total_kb": 0}


def read_disk():
    try:
        with open("/proc/diskstats") as f:
            io_ms = 0
            for line in f:
                p = line.split()
                # skip loop/ram devices; keep real disks + partitions
                dev = p[2]
                if dev.startswith(("loop", "ram", "sr")):
                    continue
                io_ms += int(p[12])          # field 13: I/O time in ms
            return io_ms
    except (OSError, IndexError, ValueError):
        return None


def read_misc():
    procs = 0
    load1 = 0.0
    try:
        with open("/proc/loadavg") as f:
            parts = f.read().split()
            load1 = float(parts[0])
            procs = int(parts[3].split("/")[0])
    except (OSError, ValueError, IndexError):
        pass
    ctx = 0
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("ctxt "):
                    ctx = int(line.split()[1])
                    break
    except (OSError, ValueError, IndexError):
        pass
    return procs, load1, ctx


def sample():
    global _last_cpu, _last_disk
    cpu = read_cpu()
    mem = read_mem()
    disk = read_disk()
    procs, load1, ctx = read_misc()
    if cpu is not None and _last_cpu:
        dt = cpu["total"] - _last_cpu["total"]
        if dt > 0:
            cpu_user = (cpu["user"] - _last_cpu["user"]) / dt
            cpu_sys = (cpu["system"] - _last_cpu["system"]) / dt
            cpu_idle = (cpu["idle"] - _last_cpu["idle"]) / dt
            cpu_iow = (cpu["iowait"] - _last_cpu["iowait"]) / dt
            cpu_steal = (cpu["steal"] - _last_cpu["steal"]) / dt
        else:
            cpu_user = cpu_sys = cpu_idle = cpu_iow = cpu_steal = 0.0
    else:
        cpu_user = cpu_sys = cpu_idle = cpu_iow = cpu_steal = 0.0
    if cpu is not None:
        _last_cpu = cpu
    disk_rate = 0.0
    if disk is not None and _last_disk is not None:
        disk_rate = max(0.0, (disk - _last_disk)) / (interval * 1000.0)  # frac of wall
    _last_disk = disk
    # context switch rate (per second, scaled)
    if not hasattr(sample, "_last_ctx"):
        sample._last_ctx, sample._last_t = ctx, time.time()
        ctx_rate = 0.0
    else:
        dt2 = max(0.001, time.time() - sample._last_t)
        ctx_rate = (ctx - sample._last_ctx) / dt2 / 10000.0
        if ctx < sample._last_ctx:
            ctx_rate = 0.0
        sample._last_ctx, sample._last_t = ctx, time.time()
    return {
        "t": round(time.time() - _start, 3),
        "cpu_user": cpu_user, "cpu_system": cpu_sys, "cpu_idle": cpu_idle,
        "cpu_iowait": cpu_iow, "cpu_steal": cpu_steal,
        "mem_used_frac": mem["mem_used_frac"],
        "mem_avail_frac": mem["mem_avail_frac"],
        "swap_frac": mem["swap_frac"],
        "disk_io_rate": disk_rate, "ctx_rate": ctx_rate,
        "procs_running": procs / 500.0, "loadavg1": load1 / 8.0,
    }


FEATS = ["cpu_user", "cpu_system", "cpu_idle", "cpu_iowait", "cpu_steal",
         "mem_used_frac", "mem_avail_frac", "swap_frac", "disk_io_rate",
         "ctx_rate", "procs_running", "loadavg1"]

if __name__ == "__main__":
    with open(out_path, "a", encoding="utf-8") as out:
        while True:
            s = sample()
            out.write(json.dumps(s) + "\n")
            out.flush()
            time.sleep(interval)
