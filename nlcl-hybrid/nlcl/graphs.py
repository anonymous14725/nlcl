"""The GRAPH PLANE (v12) — the autonomy graphs as USER-EDITABLE data.

The user requirement: "the user must be able to edit the graphs designed
in this system, or use the core environment for autonomous management —
something like Task Manager in Windows or Monitor in macOS."

So the four control graphs of the OS are now DATA, not code:

  autonomy   the agentd cycle graph: node thresholds decide cadence and
             which periodic planes run (evolution, grow, research, synth)
  settle     the auto-installer decision graph: which disks are legal
             targets, the blank-disk policy, sizes and cooldowns
  guardian   the supervision ladder: which components are watched, how
             many repair attempts, which escalation at exhaustion
  pretrain   the brain curriculum: stages, epochs, learning rates and
             the anomaly-prior upweighting of the pre-training

Every consumer calls load()/thresholds() on EVERY cycle or poll, so an
edit in /var/lib/nlcl/graphs/<name>.json takes effect within one cycle —
no reboot, no service restart.  Every save is validated (edges must
reference existing nodes), versioned (history jsonl) and audited (the
event lands in events.jsonl and shows up in the Workbench feed).

CLI: nlcl graphs [list|show NAME|path]   Web: the Graphs tab.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from .logs import get_logger

HOME = Path("/var/lib/nlcl")
GRAPH_DIR = HOME / "graphs"

# ---------------------------------------------------------------- defaults
# The code-defined shape. A user file with the same name deep-merges over
# this; unknown threshold keys pass through untouched (forward-compat).
DEFAULTS: dict[str, dict] = {
    "autonomy": {
        "name": "autonomy", "version": 1,
        "description": "agentd cycle cadence + periodic plane schedule",
        "nodes": [
            {"id": "perceive", "label": "perceive telemetry",
             "params": {"features": 12}},
            {"id": "decide", "label": "score with the brain",
             "params": {}},
            {"id": "act", "label": "self-heal + act",
             "params": {}},
            {"id": "learn", "label": "log + grow",
             "params": {}},
        ],
        "edges": [
            {"from": "perceive", "to": "decide", "enabled": True,
             "weight": 1.0},
            {"from": "decide", "to": "act", "enabled": True, "weight": 1.0},
            {"from": "act", "to": "learn", "enabled": True, "weight": 1.0},
            {"from": "learn", "to": "perceive", "enabled": True,
             "weight": 1.0},
            {"from": "decide", "to": "learn", "enabled": True,
             "weight": 0.4, "note": "fast path: anomaly memory"},
        ],
        "thresholds": {
            "min_interval_s": 2.0,
            "max_idle_interval_s": 30.0,
            "evolve_every_cycles": 30,
            "hds_every_cycles": 60,
            "grow_every_cycles": 900,
            "research_every_cycles": 120,
            "synth_every_cycles": 300,
        },
    },
    "settle": {
        "name": "settle", "version": 1,
        "description": "the auto-installer decision graph (login-triggered)",
        "nodes": [
            {"id": "env", "label": "detect environment",
             "params": {"dmi": True}},
            {"id": "scan", "label": "scan candidate disks",
             "params": {"whole_disks_only": True}},
            {"id": "verify", "label": "blank + size + safety checks",
             "params": {}},
            {"id": "install", "label": "install to the target",
             "params": {}},
            {"id": "report", "label": "report / blockers",
             "params": {}},
        ],
        "edges": [
            {"from": "env", "to": "scan", "enabled": True, "weight": 1.0},
            {"from": "scan", "to": "verify", "enabled": True, "weight": 1.0},
            {"from": "verify", "to": "install", "enabled": True,
             "weight": 1.0},
            {"from": "install", "to": "report", "enabled": True,
             "weight": 1.0},
            {"from": "verify", "to": "report", "enabled": True,
             "weight": 0.6, "note": "blocked -> precise why-not card"},
        ],
        "thresholds": {
            "enabled": True,
            "min_disk_gib": 8,
            "require_blank": True,       # NEVER erase a non-empty disk
            "poll_s": 45,                # hotplug: re-scan for new disks
            "max_install_attempts": 2,
            "retry_cooldown_s": 90,
            "trigger_on_boot": True,
            "trigger_on_login": True,
        },
    },
    "guardian": {
        "name": "guardian", "version": 1,
        "description": "supervision of every generated program + service",
        "nodes": [
            {"id": "watch", "label": "scan services + artifacts",
             "params": {}},
            {"id": "soft", "label": "soft repair (restart)",
             "params": {}},
            {"id": "hard", "label": "hard repair (kill, clean, start)",
             "params": {}},
            {"id": "blocker", "label": "precise blocker report",
             "params": {}},
        ],
        "edges": [
            {"from": "watch", "to": "soft", "enabled": True, "weight": 1.0},
            {"from": "soft", "to": "hard", "enabled": True, "weight": 1.0},
            {"from": "hard", "to": "blocker", "enabled": True,
             "weight": 1.0},
            {"from": "watch", "to": "blocker", "enabled": True,
             "weight": 0.2, "note": "unrepairable -> explain precisely"},
        ],
        "thresholds": {
            "enabled": True,
            "poll_s": 20,
            "max_attempts": 3,
            "cooldown_s": 120,
            "boot_grace_s": 300,
            "agentd_status_max_age_s": 90,
            "desktop_heartbeat_max_age_s": 30,
            "workbench_port": 8000,
            "services": ["nlcl-agentd", "nlcl-workbench", "nlcl-settle",
                        "nlcl-pretrain"],
        },
    },
    "pretrain": {
        "name": "pretrain", "version": 1,
        "description": "the brain pre-training curriculum (architecture stage 0)",
        "nodes": [
            {"id": "corpus", "label": "shipped corpus + live telemetry",
             "params": {"shipped_samples": 0}},
            {"id": "stage_a", "label": "broad reconstruction",
             "params": {"upweight_anomalies": 0.0}},
            {"id": "stage_b", "label": "anomaly-prior curriculum",
             "params": {"upweight_anomalies": 4.0}},
            {"id": "stage_c", "label": "expert specialization",
             "params": {"freeze_gate": True}},
            {"id": "calibrate", "label": "p99 threshold + admission",
             "params": {}},
        ],
        "edges": [
            {"from": "corpus", "to": "stage_a", "enabled": True,
             "weight": 1.0},
            {"from": "stage_a", "to": "stage_b", "enabled": True,
             "weight": 1.0},
            {"from": "stage_b", "to": "stage_c", "enabled": True,
             "weight": 1.0},
            {"from": "stage_c", "to": "calibrate", "enabled": True,
             "weight": 1.0},
        ],
        "thresholds": {
            "enabled": True,
            "stages": [
                {"stage": "reconstruction", "epochs": 120, "lr": 0.012,
                 "batch": 256, "lr_decay": 0.995, "restarts": 4,
                 "upweight_anomalies": 0.0},
                {"stage": "anomaly-prior", "epochs": 10, "lr": 0.0002,
                 "batch": 256, "lr_decay": 0.95,
                 "upweight_anomalies": 1.5},
                {"stage": "specialization", "epochs": 8, "lr": 0.00015,
                 "batch": 256, "lr_decay": 0.95, "freeze_gate": True},
            ],
            "min_samples": 2000,
            "val_fraction": 0.15,
            "live_fine_tune": True,
        },
    },
    "verification": {
        "name": "verification", "version": 1,
        "description": "the neural verification layer (v16 doctrine in "
                       "the core): the three-question gates of every "
                       "decision + the Update Governor pipeline",
        "nodes": [
            {"id": "perceive", "label": "live telemetry snapshot",
             "params": {"features": 12}},
            {"id": "q1_ood", "label": "is the input in-distribution? "
             "(5-method ensemble + QFI)",
             "params": {"methods": ["energy", "mahalanobis",
                                    "conformal", "tt_ood", "critics",
                                    "qfi"]}},
            {"id": "q2_qfi", "label": "how sensitive is the brain? "
             "(exact Fisher trace)",
             "params": {}},
            {"id": "q3_safety", "label": "is the decision safe? "
             "(learned critic, fail-closed)",
             "params": {}},
            {"id": "formal", "label": "Ising-style certificate (risk C)",
             "params": {"epsilon": 0.05}},
            {"id": "act", "label": "proceed / escalate / refuse + "
             "provenance anchor",
             "params": {}},
        ],
        "edges": [
            {"from": "perceive", "to": "q1_ood", "enabled": True,
             "weight": 1.0},
            {"from": "q1_ood", "to": "q2_qfi", "enabled": True,
             "weight": 1.0},
            {"from": "q2_qfi", "to": "q3_safety", "enabled": True,
             "weight": 1.0},
            {"from": "q3_safety", "to": "formal", "enabled": True,
             "weight": 0.3, "note": "only risk class C needs the "
             "formal certificate"},
            {"from": "q3_safety", "to": "act", "enabled": True,
             "weight": 1.0},
            {"from": "formal", "to": "act", "enabled": True,
             "weight": 0.3},
        ],
        "thresholds": {
            "enabled": True,
            "uncertain_threshold": 0.30,
            "refuse_threshold": 0.70,
            "epsilon_default": 0.05,
            "epsilon_max": 0.50,
            "growth_lr_min_scale": 0.25,
            "selfmon_ece_limit": 0.15,
            "provenance_tail": 512,
            "ood_gate_on_cycle": True,
            "ising_required_for_risk": "C",
        },
    },
}


class GraphError(Exception):
    pass


def _log():
    return get_logger("graphs")


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _user_path(name: str) -> Path:
    return GRAPH_DIR / f"{name}.json"


def list_graphs() -> list[dict]:
    out = []
    for name in DEFAULTS:
        g = load(name)
        out.append({"name": name,
                    "description": DEFAULTS[name]["description"],
                    "overridden": _user_path(name).exists(),
                    "nodes": len(g.get("nodes", [])),
                    "edges": len(g.get("edges", [])),
                    "threshold_keys": sorted(
                        (g.get("thresholds") or {}).keys())})
    return out


def load(name: str) -> dict:
    """The merged graph (user file over code defaults), validated."""
    if name not in DEFAULTS:
        raise GraphError(f"unknown graph: {name} "
                         f"(known: {', '.join(DEFAULTS)})")
    base = copy.deepcopy(DEFAULTS[name])
    p = _user_path(name)
    if p.exists():
        try:
            user = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise GraphError(f"user graph {name} unreadable: {e}") from None
        merged = _deep_merge(base, user)
    else:
        merged = base
    validate(name, merged)
    return merged


def thresholds(name: str) -> dict:
    """The hot-reload consumption entry point: one dict of thresholds.

    Consumers (agentd, settle, guardian, pretrain) call this EVERY cycle
    or poll so a saved edit applies within one iteration.  A broken user
    file is reported and the code defaults apply — autonomy never dies
    because of a bad edit."""
    try:
        return dict(load(name).get("thresholds") or {})
    except GraphError as e:
        _log().warn("graph_fallback", {"graph": name, "error": str(e)})
        return dict(copy.deepcopy(DEFAULTS[name].get("thresholds") or {}))


def validate(name: str, graph: dict) -> None:
    if not isinstance(graph, dict):
        raise GraphError("graph must be a JSON object")
    for key in ("nodes", "edges"):
        if key in graph and not isinstance(graph[key], list):
            raise GraphError(f"'{key}' must be a list")
    ids = set()
    for n in graph.get("nodes") or []:
        if not isinstance(n, dict) or "id" not in n:
            raise GraphError(f"every node needs an id: {n!r}")
        if n["id"] in ids:
            raise GraphError(f"duplicate node id {n['id']!r}")
        ids.add(n["id"])
    for e in graph.get("edges") or []:
        if not isinstance(e, dict) or "from" not in e or "to" not in e:
            raise GraphError(f"every edge needs from+to: {e!r}")
        if e["from"] not in ids or e["to"] not in ids:
            raise GraphError(f"edge {e['from']}->{e['to']} references "
                             "a node that does not exist")
    th = graph.get("thresholds")
    if th is not None and not isinstance(th, dict):
        raise GraphError("'thresholds' must be an object")


def save(name: str, graph: dict, *, actor: str = "user") -> dict:
    """Validate + persist + version + audit. The merge base is the code
    default, so the user's file only needs the keys they want to change."""
    if name not in DEFAULTS:
        raise GraphError(f"unknown graph: {name}")
    merged = _deep_merge(copy.deepcopy(DEFAULTS[name]), dict(graph))
    merged["name"] = name
    validate(name, merged)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    p = _user_path(name)
    prev = None
    if p.exists():
        try:
            prev = p.read_text(encoding="utf-8")
        except OSError:
            prev = None
    hist = GRAPH_DIR / f"{name}.history.jsonl"
    stamp = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "actor": actor, "overridden": prev is not None}
    try:
        with hist.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**stamp, "graph": merged}) + "\n")
    except OSError:
        pass
    p.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    _log().info("graph_saved", {"graph": name, "actor": actor,
                                "nodes": len(merged.get("nodes", [])),
                                "edges": len(merged.get("edges", [])),
                                "history": str(hist)},
                where="events")
    return {"ok": True, "graph": name, "path": str(p),
            "history": str(hist), "effective": merged}


def reset(name: str, *, actor: str = "user") -> dict:
    """Remove the user override — the code default graph applies again."""
    if name not in DEFAULTS:
        raise GraphError(f"unknown graph: {name}")
    p = _user_path(name)
    had = p.exists()
    if had:
        p.unlink()
    _log().info("graph_reset", {"graph": name, "actor": actor,
                                "had_override": had}, where="events")
    return {"ok": True, "graph": name, "removed_override": had}


def path_of(name: str) -> str:
    return str(_user_path(name))
