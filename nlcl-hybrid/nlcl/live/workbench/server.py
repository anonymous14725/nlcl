"""The Workbench server (LSME §20, Glass Box §27): HTTP + SSE, stdlib only.

Endpoints (all JSON, login-gated where they mutate):
  GET  /                       static workbench page
  GET  /api/hw                 hardware profile + registered tools
  GET  /api/state              semantic state snapshot
  GET  /api/vault              vault listing + agents + routes + pending swaps
  GET  /api/trace?replay=N     SSE stream (live trace, ordered by seq)
  GET  /api/forge/blueprints   the forge's blueprint hints + tools built so far
  GET  /api/agent/status       the Blueprint Agent: current run + memory
  POST /api/login              {username,password} -> {token}
  POST /api/command            {token,text} -> level-1 answer + trace grew
  POST /api/forge              {token,sentence,now?|window_s?} -> gate report
  POST /api/forge/call         {token,tool,text} -> run a forged tool
  POST /api/agent/run          {token,goal?|now?} -> the agent works on its own
  POST /api/agent/approve      {token,verdict:like|dislike,feedback?}
  POST /api/promote             {token,proposal_id} -> promote now (human button)
  POST /api/rollback           {token,agent,reason} -> rollback (human button)
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).parent / "static"

# ----------------------------------------------------------------- agentd
# The workbench and the agentd daemon are separate OS processes; they
# talk through the status file and the structured JSONL logs.
AGENTD_STATUS = Path("/var/lib/nlcl/agentd-status.json")
NLCL_LOG_DIR = Path("/var/log/nlcl")


class _WB:
    """A tiny adapter so background jobs can emit onto the SSE hub."""
    def __init__(self):
        # set by the handler at request time
        self.hub = None

    def emit(self, kind, data):
        if self.hub is not None:
            try:
                self.hub.emit("synth", kind, data)
            except Exception:                          # noqa: BLE001
                pass


def _read_agentd_status() -> dict:
    try:
        return json.loads(AGENTD_STATUS.read_text())
    except (OSError, ValueError):
        return {"running": False, "mode": "daemon",
                "note": "agentd is not running on this machine "
                        "(rc-service nlcl-agentd start)"}


def _read_selfbuild_history(n: int = 10) -> list[dict]:
    p = Path("/var/lib/nlcl/builds/history.jsonl")
    out = []
    try:
        for ln in p.read_text(encoding="utf-8").splitlines()[-n:][::-1]:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def _read_jsonl(path: str | Path, n: int = 10) -> list[dict]:
    out = []
    try:
        for ln in Path(path).read_text(encoding="utf-8").splitlines()[-n:][::-1]:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
    except OSError:
        pass
    return out


# ------------------------------------------------------------ v12 Monitor
def _proc_snapshot() -> tuple[dict, list[dict]]:
    """Two /proc samples 0.35s apart -> REAL cpu% per process (the honest
    task-manager math, not a static dump). Returns (first-sample, rows)."""
    def _snap():
        rows = {}
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                stat = (d / "stat").read_text()
                tail = stat.rsplit(") ", 1)[1].split()
                rows[d.name] = {
                    "pid": int(d.name),
                    "ticks": int(tail[11]) + int(tail[12]),
                    "rss_kb": int(tail[21]) * 4,
                    "state": tail[0][0] if tail else "?",
                }
                try:
                    rows[d.name]["comm"] = (d / "comm").read_text().strip()
                except OSError:
                    rows[d.name]["comm"] = "?"
            except (OSError, IndexError, ValueError):
                continue
        return rows

    import os as _os
    hz = _os.sysconf("SC_CLK_TCK") if hasattr(_os, "sysconf") else 100
    try:
        cpu_total = sum(int(x) for x in
                        Path("/proc/stat").read_text().splitlines()[0]
                        .split()[1:9] if x.isdigit())
    except (OSError, IndexError, ValueError):
        cpu_total = 0
    a = _snap()
    time.sleep(0.35)
    b = _snap()
    try:
        cpu_total2 = sum(int(x) for x in
                         Path("/proc/stat").read_text().splitlines()[0]
                         .split()[1:9] if x.isdigit())
    except (OSError, IndexError, ValueError):
        cpu_total2 = cpu_total
    dtick_total = max(1, cpu_total2 - cpu_total)
    procs = []
    for pid, p2 in b.items():
        p1 = a.get(pid)
        d = (p2["ticks"] - p1["ticks"]) if p1 else 0
        procs.append({"pid": p2["pid"], "comm": p2["comm"][:16],
                      "cpu": round(100.0 * d / dtick_total * 2, 1),
                      "mem_mb": round(p2["rss_kb"] / 1024, 1),
                      "state": p2["state"]})
    procs.sort(key=lambda p: (-p["cpu"], -p["mem_mb"]))
    load = {}
    try:
        load = {"loadavg": Path("/proc/loadavg").read_text().split()[:3],
                "procs_total": len(procs)}
    except OSError:
        pass
    return load, procs[:24]


def _monitor_snapshot() -> dict:
    """The /api/monitor payload — the Monitor tab is the OS Task Manager:
    processes + services + the guardian + settle + the env card."""
    out: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        from ...envdetect import detect
        env = detect()
        out["env"] = {"platform": env.get("platform"),
                      "boot_mode": env.get("boot_mode"),
                      "cpu": env.get("cpu"),
                      "ram": env.get("ram"),
                      "gpu": env.get("gpu"),
                      "disks": env.get("disks")}
    except Exception as e:                              # noqa: BLE001
        out["env"] = {"error": str(e)}
    try:
        out["load"], out["processes"] = _proc_snapshot()
    except Exception as e:                              # noqa: BLE001
        out["processes"], out["load"] = [], {"error": str(e)}
    try:
        from ... import guardian as _g
        th = _g.graphs.thresholds("guardian")
        out["services"] = _g.probe_services(th)
        out["guardian"] = _g.status()
        out["guardian_blockers"] = _g.blockers()
        out["repairs"] = _read_jsonl("/var/lib/nlcl/guardian/repairs.jsonl", 8)
    except Exception as e:                              # noqa: BLE001
        out["guardian"] = {"error": str(e)}
    try:
        from ...settle import status as _ss
        out["settle"] = _ss()
    except Exception as e:                              # noqa: BLE001
        out["settle"] = {"error": str(e)}
    try:
        # v16: the neural verification layer card (three-question
        # doctrine + self-monitor) — the Monitor tab renders it beside
        # the guardian/settle cards
        from ... import verification as _ver
        st = _read_agentd_status()
        out["verification"] = st.get("verification") or {
            "note": "agentd has not completed a cycle yet"}
        out["verification_layer"] = _ver.ood.instance().status()
    except Exception as e:                              # noqa: BLE001
        out["verification"] = {"error": str(e)}
    try:
        out["agentd"] = _read_agentd_status().get("cycles")
    except Exception:                                   # noqa: BLE001
        out["agentd"] = None
    return out


# background jobs (self-build / install): started by POST, polled by GET
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def _start_job(job_id: str, fn) -> dict:
    with _JOBS_LOCK:
        if job_id in _JOBS and _JOBS[job_id].get("state") == "running":
            return _JOBS[job_id]
        _JOBS[job_id] = {"job": job_id, "state": "running",
                         "started": time.time(), "log": [], "card": None}
        job = _JOBS[job_id]

    def _run():
        def log_capture(line: str) -> None:
            job["log"] = (job.get("log") or [])[-500:] + [line]
        try:
            card = fn(log_capture)
            job["card"] = card
            job["state"] = "done"
        except Exception as e:                          # noqa: BLE001
            job["card"] = {"ok": False, "error": str(e)}
            job["state"] = "failed"
        job["finished"] = time.time()
    threading.Thread(target=_run, daemon=True,
                     name=f"nlcl-job-{job_id}").start()
    time.sleep(0.05)
    return job


def _job_status(job_id: str) -> dict:
    with _JOBS_LOCK:
        j = _JOBS.get(job_id)
    if not j:
        return {"job": job_id, "state": "unknown"}
    out = dict(j)
    out["log"] = (j.get("log") or [])[-80:]
    return out


def _bridge_agentd_logs(hub, interval: float = 2.0) -> threading.Thread:
    """Tail /var/log/nlcl/events.jsonl and republish daemon events on the
    SSE stream (kind: cycle/device/anomaly/repair/...) so the UI feed is
    live even though agentd runs in its own process."""
    state = {"offset": 0}

    def _t():
        while True:
            try:
                p = NLCL_LOG_DIR / "events.jsonl"
                if p.exists():
                    data = p.read_text(encoding="utf-8", errors="replace")
                    new = data[state["offset"]:]
                    state["offset"] = len(data)
                    for ln in new.splitlines():
                        try:
                            rec = json.loads(ln)
                        except ValueError:
                            continue
                        hub.emit("agentd", rec.get("event", "event"), {
                            "ts": rec.get("ts"), "seq": rec.get("seq"),
                            "kind": rec.get("event"),
                            "level": rec.get("level"),
                            "subsystem": rec.get("subsystem"),
                            "data": rec.get("data", {}),
                            "recon": (rec.get("data") or {}).get(
                                "score", ""),
                        })
            except Exception:                           # noqa: BLE001
                pass
            time.sleep(interval)
    t = threading.Thread(target=_t, daemon=True, name="nlcl-agentd-bridge")
    t.start()
    return t


class WorkbenchState:
    """Everything the server shows; built by nlcl.boot.web_boot."""

    def __init__(self, pipeline, env, tool_plane, hub, user_store, sessions,
                 hardware, profile_name="mid", username="admin", v9=None):
        self.pipeline = pipeline
        self.env = env                      # LiveEnvironment
        self.tools = tool_plane              # build_tool_plane() result
        self.hub = hub                      # TraceHub
        self.users = user_store
        self.sessions = sessions
        self.hardware = hardware
        self.profile = profile_name
        self.username = username
        self.v9 = v9                          # the architecture-v9.0 facade
        self.lock = threading.Lock()
        self.forge_lock = threading.RLock()  # serialises forging; chat stays live
        self._forge = None
        self._agent = None

    def get_forge(self):
        """Lazily build the ToolForge wired to THIS session's planes.

        Call grants for forged tools go to the ADMIN accounts of this node
        (the humans who installed it), per tool — never a blanket grant.
        Regular users may be granted later by an admin, as with any
        capability.
        """
        with self.forge_lock:
            if self._forge is None:
                from ...governance import GovernanceService
                from ..forge import ToolForge
                admins = tuple(f"user:{u.username}"
                               for u in self.users.users.values()
                               if u.role == "admin")
                if not admins:            # nobody admin: nobody calls
                    admins = (f"user:{self.username}",)
                self._forge = ToolForge.from_environment(
                    self.env,
                    registry=self.tools["registry"],
                    capabilities=self.tools["capabilities"],
                    governance=GovernanceService(),
                    extra_grants=admins)
            return self._forge

    def get_agent(self):
        """Lazily build the Blueprint Agent on THIS session's forge and state.

        It shares the forge (same gates, same registry, same grants), sees
        the same live state, and its like/dislike memory persists next to
        the vault.  Every step it takes is emitted to the trace hub live.
        """
        with self.forge_lock:
            if self._agent is None:
                from ..agent import BlueprintAgent
                self._agent = BlueprintAgent(
                    self.get_forge(), state=self.pipeline.state,
                    live=self.env, home=self.env.home,
                    audit_sink=lambda e: self.hub.emit(
                        "agent", e.get("type", "event"), e))
            return self._agent

    def dispatch(self, text: str, token: str) -> dict:
        session = self.sessions.lookup(token)
        principal = f"user:{session.username}" if session else "kernel"
        with self.lock:
            self.hub.emit("language", "input", {"text": text,
                                                "user": principal})
            lines = self.pipeline.process(text)
            for ln in lines:
                self.hub.emit("language", "output", {"line": ln})
            self.hub.emit("swap", "tick", {"events": self.env.tick()})
            return {"lines": lines, "user": principal}

    def agent_run(self, body: dict, token: str) -> dict:
        """The agent chooses a goal and does the work itself; the human only
        answers afterwards (like / dislike).  Serialized behind the same
        lock as the forge it drives, so gates never interleave."""
        session = self.sessions.lookup(token)
        principal = f"user:{session.username}" if session else "kernel"
        goal = str(body.get("goal") or "").strip() or None
        window = 0.3 if body.get("now", True) else None
        agent = self.get_agent()
        self.hub.emit("agent", "run", {"goal": goal, "user": principal})
        with self.forge_lock:
            report = agent.run(goal, window_s=window)
        self.hub.emit("agent", "report", {"report_id": report.report_id,
                                           "state": report.state,
                                           "user": principal})
        payload = report.to_dict()
        payload["user"] = principal
        return payload

    def agent_approve(self, body: dict, token: str) -> dict:
        """The ninth gate: like | dislike (+ feedback), recorded forever."""
        session = self.sessions.lookup(token)
        principal = f"user:{session.username}" if session else "kernel"
        verdict = str(body.get("verdict") or "").strip().lower()
        feedback = str(body.get("feedback") or "").strip()
        agent = self.get_agent()
        out = agent.approve(verdict, feedback)
        out["user"] = principal
        out["report"] = agent.current.to_dict() if agent.current else None
        self.hub.emit("agent", "verdict",
                      {"verdict": verdict, "ok": out.get("ok", False),
                       "rolled_back": out.get("rolled_back", []),
                       "user": principal})
        return out

    def forge_sentence(self, body: dict, token: str) -> dict:
        """Run the forge on one English sentence (login required).

        Mirrors the REPL: an explicit ``now`` (or a trailing ' now') closes
        the canary window immediately; otherwise window_s / the 24h default
        stand.  Returns the full gate report for the UI.
        """
        session = self.sessions.lookup(token)
        principal = f"user:{session.username}" if session else "kernel"
        sentence = str(body.get("sentence", "")).strip()
        if not sentence:
            return {"error": "empty sentence"}
        window = None
        if body.get("now") or sentence.lower().endswith(" now"):
            if sentence.lower().endswith(" now"):
                sentence = sentence[:-4].strip()
            window = 0.3
        elif body.get("window_s") is not None:
            try:
                window = float(body.get("window_s"))
            except (TypeError, ValueError):
                window = None
        forge = self.get_forge()
        self.hub.emit("forge", "sentence", {"text": sentence,
                                              "user": principal})
        with self.forge_lock:               # one forge at a time, honestly
            report = forge.forge(sentence, window_s=window)
        self.hub.emit("forge", "outcome",
                      {"sentence": report.sentence,
                       "outcome": report.outcome,
                       "tool": report.intent.get("tool"),
                       "user": principal})
        payload = report.to_dict()
        payload["lines"] = report.lines()
        payload["user"] = principal
        return payload

    def call_forged(self, body: dict, token: str) -> tuple[dict, int]:
        """Call a promoted tool by name; capability is checked per call."""
        session = self.sessions.lookup(token)
        principal = f"user:{session.username}" if session else "kernel"
        name = str(body.get("tool", "")).strip()
        if name.startswith("forge."):
            name = name[len("forge."):]
        text = str(body.get("text", ""))
        forge = self.get_forge()
        try:
            out = forge.call_tool(name, text, principal=principal)
        except PermissionError as e:
            return {"ok": False, "error": str(e)}, 403
        except (KeyError, RuntimeError) as e:
            return {"ok": False, "error": str(e)}, 200
        self.hub.emit("forge", "call", {"tool": name, "input": text,
                                          "user": principal})
        return {"ok": True, "result": out}, 200


    def v9_snapshot(self) -> dict:
        """The /api/v9 payload: the Glass Box view of the seven layers."""
        if self.v9 is None:
            return {"error": "v9.0 facade not attached to this boot"}
        return self.v9.glass.snapshot()

    def v9_run(self, layer: str) -> dict:
        """Run one v9.0 layer live (login-gated like every mutation)."""
        if self.v9 is None:
            return {"error": "v9.0 facade not attached to this boot"}
        with self.forge_lock:
            if layer == "brain":
                rep = self.v9.brain(tokens=200)
                return {"lines": rep.lines(), "card": rep.to_dict()}
            if layer == "device":
                cards = self.v9.device()
                return {"lines": [l for c in cards for l in c.lines()],
                        "cards": [c.to_dict() for c in cards]}
            if layer == "tensor":
                rep = self.v9.tensor()
                return {"lines": rep.lines(), "card": rep.coordination}
            if layer == "sim":
                thermal, vib, res = self.v9.sim()
                return {"lines": thermal.lines() + vib.lines() + res.lines()}
            if layer == "will":
                pip_rep, ov = self.v9.will()
                return {"lines": pip_rep.lines() + ov.lines(),
                        "oversight": ov.to_dict()}
            if layer == "kernel":
                k, mc = self.v9.kernel()
                return {"card": k.card(), "model_check": mc}
            return {"error": f"unknown layer {layer!r}"}


def _json_bytes(payload) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class WorkbenchHandler(BaseHTTPRequestHandler):
    server: "WorkbenchServer"

    # ------------------------------------------------------------- conveniences
    def _send(self, code: int, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def _send_json(self, payload, code=200):
        self._send(code, _json_bytes(payload))

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    def log_message(self, fmt, *args):            # quiet by default
        pass

    # -------------------------------------------------------------------- GET
    def do_GET(self):
        st = self.server.state
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            body = (STATIC / "index.html").read_bytes()
            self._send(200, body, "text/html")
        elif path.startswith("/static/"):
            f = STATIC / path[len("/static/"):]
            if f.is_file():
                ctype = ("text/css" if f.suffix == ".css"
                         else "application/javascript")
                self._send(200, f.read_bytes(), ctype)
            else:
                self._send(404, b"not found", "text/plain")
        elif path == "/api/hw":
            self._send_json({
                "hardware": st.hardware.to_dict(),
                "profile": st.profile,
                "tools": st.tools["registry"].list(),
                "registered": len(st.tools["registry"].tools)})
        elif path == "/api/state":
            s = st.pipeline.state
            self._send_json({
                "entities": [{"id": e.id, "name": e.name, "domain": e.domain,
                              "kind": e.kind} for e in s.entities.values()],
                "links": len(s.links), "history": s.history[-8:],
                "focus": s.focus})
        elif path == "/api/vault":
            self._send_json(st.env.status())
        elif path == "/api/forge/blueprints":
            from ..forge import BLUEPRINTS
            forge = st._forge
            self._send_json({
                "blueprints": [{"kind": bp.kind, "hint": bp.hint}
                               for bp in BLUEPRINTS],
                "built": dict(forge.built) if forge else {},
            })
        elif path == "/api/agent/status":
            self._send_json(st.get_agent().status())
        elif path == "/api/trace":
            n = 50
            if "replay=" in self.path:
                try:
                    n = int(self.path.split("replay=")[1].split("&")[0])
                except ValueError:
                    pass
            self._serve_sse(n)
        elif path == "/api/trace/snapshot":
            self._send_json({"events": st.hub.snapshot(50)})
        elif path == "/api/v9":
            self._send_json(st.v9_snapshot())
        elif path == "/api/agentd/status":
            self._send_json(_read_agentd_status())
        elif path == "/api/devices":
            from ...device import scan_report
            try:
                self._send_json(scan_report())
            except Exception as e:                       # noqa: BLE001
                self._send_json({"error": str(e), "count": 0,
                                 "devices": [], "backend": "none"})
        elif path == "/api/logs":
            n = 200
            if "n=" in self.path:
                try:
                    n = int(self.path.split("n=")[1].split("&")[0])
                except ValueError:
                    pass
            from ...logs import tail_all
            self._send_json({"records": tail_all(min(n, 1000)),
                             "dir": str(NLCL_LOG_DIR)})
        elif path == "/api/hds":
            try:
                p = Path("/var/lib/nlcl/hardware/profile-latest.json")
                self._send_json(json.loads(p.read_text()))
            except (OSError, ValueError):
                self._send_json({"error": "no hardware profile yet — the "
                                          "daemon builds one each minute"})
        elif path == "/api/selfbuild":
            self._send_json(_job_status("selfbuild"))
        elif path == "/api/selfbuild/history":
            self._send_json({"builds": _read_selfbuild_history()})
        elif path == "/api/install":
            self._send_json(_job_status("install"))
        # ---- v11 planes ------------------------------------------------
        elif path == "/api/synth":
            from ...synth.kernelsynth import KernelSynthesizer
            ks = KernelSynthesizer()
            self._send_json({**ks.status(),
                            "job": _job_status("synth"),
                            "history": _read_jsonl(
                                "/var/lib/nlcl/builds/ksynth/admitted.jsonl", 10)})
        elif path == "/api/storage":
            try:
                p = Path("/var/lib/nlcl/hardware/storage-latest.json")
                self._send_json(json.loads(p.read_text()))
            except (OSError, ValueError):
                self._send_json({"error": "no storage profile yet — attach "
                                          "or plug a device and the OS "
                                          "inspects it automatically"})
        elif path == "/api/state":
            from ...persist import StatePlane
            sp = StatePlane()
            try:
                sp.mount()
            except Exception:                              # noqa: BLE001
                pass
            self._send_json(sp.status())
        elif path == "/api/research":
            from ...research import ResearchPlane
            rp = ResearchPlane()
            self._send_json({**rp.status(),
                            "last": _read_jsonl(
                                "/var/lib/nlcl/research/history.jsonl", 3)})
        elif path == "/api/desktop":
            from ...desktop import DesktopSynthesizer, BUILD_DIR
            ds = DesktopSynthesizer()
            self._send_json({**ds.status(),
                            "history": _read_jsonl(
                                str(BUILD_DIR / "history.jsonl"), 5)})
        elif path == "/api/auth/status":
            users = [u.username for u in st.users.users.values()]
            os_users = []
            try:
                os_users = [ln.split(":")[0] for ln in
                            Path("/etc/passwd").read_text().splitlines()
                            if int(ln.split(":")[2] or 0) < 1100
                            and ln.split(":")[0] in ("root", "nlcl")]
            except (OSError, ValueError, IndexError):
                pass
            self._send_json({"installed": st.users.installed,
                             "users": users, "os_users": os_users,
                             "note": "OS login uses the same account (PAM "
                                     "is not involved; shadow is synced)"})
        # ---- v12: Monitor (the Task-Manager tab) + the Graphs tab --------
        elif path == "/api/monitor":
            self._send_json(_monitor_snapshot())
        elif path == "/api/graphs":
            from ... import graphs as _graphs
            self._send_json({"graphs": _graphs.list_graphs()})
        elif path.startswith("/api/graphs/"):
            from ... import graphs as _graphs
            name = path[len("/api/graphs/"):].strip("/")
            try:
                self._send_json(_graphs.load(name))
            except _graphs.GraphError as e:
                self._send_json({"error": str(e)}, 404)
        else:
            self._send(404, _json_bytes({"error": "not found"}))

    # ------------------------------------------------------------------- POST
    def do_POST(self):
        st = self.server.state
        path = self.path.split("?")[0]
        body = self._body()
        if path == "/api/login":
            try:
                sess = st.sessions.login(st.users, body.get("username", ""),
                                         body.get("password", ""))
                self._send_json({"token": sess.token,
                                 "username": sess.username,
                                 "role": sess.role})
            except Exception as e:                               # noqa: BLE001
                self._send_json({"error": str(e)}, 403)
            return
        token = body.get("token", "")
        if st.sessions.lookup(token) is None:
            self._send_json({"error": "login required"}, 403)
            return
        if path == "/api/command":
            out = st.dispatch(body.get("text", ""), token)
            self._send_json(out)
        elif path == "/api/forge":
            out = st.forge_sentence(body, token)
            self._send_json(out)
        elif path == "/api/forge/call":
            out, code = st.call_forged(body, token)
            self._send_json(out, code)
        elif path == "/api/agent/run":
            self._send_json(st.agent_run(body, token))
        elif path == "/api/agent/approve":
            self._send_json(st.agent_approve(body, token))
        elif path == "/api/promote":
            ok = st.env.swap.promote_now(body.get("proposal_id", ""))
            st.hub.emit("swap", "promote_now",
                        {"proposal": body.get("proposal_id"), "ok": ok})
            self._send_json({"ok": ok})
        elif path == "/api/rollback":
            try:
                ok = st.env.rollback_ctl.rollback(body.get("agent", ""),
                                                  body.get("reason", "user"))
                st.hub.emit("swap", "rollback", {"agent": body.get("agent"),
                                                  "ok": ok})
                self._send_json({"ok": ok})
            except Exception as e:                               # noqa: BLE001
                self._send_json({"ok": False, "error": str(e)}, 200)
        elif path == "/api/v9/run":
            layer = str(body.get("layer", "")).strip().lower()
            self._send_json(st.v9_run(layer))
        elif path == "/api/devices/scan":
            from ...device import scan_report
            rep = scan_report()
            st.hub.emit("devices", "scan", rep)
            self._send_json(rep)
        elif path == "/api/selfbuild":
            def _sb(capture):
                from ...selfbuild import rebuild
                notify = lambda card: st.hub.emit(
                    "selfbuild", "notification", card)
                card = rebuild(notify=notify)
                st.hub.emit("selfbuild", "done", card)
                return card
            self._send_json(_start_job("selfbuild", _sb))
        elif path == "/api/install":
            disk = str(body.get("disk", "")).strip() or "/dev/sda"
            confirmed = str(body.get("confirm", "")).strip() == "ERASE"
            if not confirmed:
                self._send_json({"ok": False,
                                 "error": "confirmation required: send "
                                          "confirm='ERASE'"}, 400)
                return

            def _inst(capture):
                from ...installer_disk import install as _disk_install
                card = _disk_install(disk, yes=True, interactive=False)
                st.hub.emit("installer", "done", card)
                return card
            self._send_json(_start_job("install", _inst))
        elif path == "/api/monitor/service":
            svc = str(body.get("name", "")).strip()
            action = str(body.get("action", "")).strip()
            if action not in ("start", "stop", "restart"):
                self._send_json({"ok": False,
                                 "error": "action must be "
                                          "start|stop|restart"}, 400)
                return
            import subprocess as _sp
            r = _sp.run(["rc-service", svc, action], capture_output=True,
                        timeout=120)
            out = ((r.stdout + r.stderr).decode("utf-8", "replace"))[-300:]
            sess = st.sessions.lookup(token)
            st.hub.emit("monitor", "service_" + action,
                        {"service": svc, "rc": r.returncode,
                         "actor": sess.username if sess else "?"})
            self._send_json({"ok": r.returncode == 0, "service": svc,
                             "action": action, "rc": r.returncode,
                             "out": out})
        elif path == "/api/monitor/kill":
            try:
                pid = int(body.get("pid", 0))
            except (TypeError, ValueError):
                pid = 0
            if pid <= 1 or pid == os.getpid():
                self._send_json({"ok": False,
                                 "error": "refusing to kill pid "
                                          f"{pid}"}, 400)
                return
            import signal as _sig
            import subprocess as _sp
            r = _sp.run(["kill", "-15", str(pid)], capture_output=True,
                        timeout=30)
            sess = st.sessions.lookup(token)
            st.hub.emit("monitor", "kill",
                        {"pid": pid, "rc": r.returncode,
                         "actor": sess.username if sess else "?"})
            self._send_json({"ok": r.returncode == 0, "pid": pid,
                             "rc": r.returncode,
                             "note": "SIGTERM sent; the guardian notices if "
                                     "the component was supervised"})
        elif path.startswith("/api/graphs/") and path.endswith("/save"):
            from ... import graphs as _graphs
            name = path[len("/api/graphs/"):-len("/save")].strip("/")
            try:
                sess = st.sessions.lookup(token)
                card = _graphs.save(name, body.get("graph") or {},
                                    actor=sess.username if sess else "web")
                st.hub.emit("graphs", "saved",
                            {"graph": name, "actor": card and "web"})
                self._send_json(card)
            except _graphs.GraphError as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
        elif path.startswith("/api/graphs/") and path.endswith("/reset"):
            from ... import graphs as _graphs
            name = path[len("/api/graphs/"):-len("/reset")].strip("/")
            try:
                sess = st.sessions.lookup(token)
                self._send_json(_graphs.reset(name,
                                 actor=sess.username if sess else "web"))
            except _graphs.GraphError as e:
                self._send_json({"ok": False, "error": str(e)}, 400)
        elif path == "/api/synth":
            def _synth(capture):
                from ...brain.telemetry_moe import brain
                from ...synth.kernelsynth import KernelSynthesizer
                b = brain()
                ks = KernelSynthesizer(brain=b, bus=_WB())
                card = ks.synthesize(force=True,
                                     telemetry=b.snapshot_telemetry())
                st.hub.emit("synth", "done", card.to_dict())
                return card.to_dict()
            self._send_json(_start_job("synth", _synth))
        elif path == "/api/research":
            def _research(capture):
                from ...research import ResearchPlane
                rp = ResearchPlane()
                topic = str(body.get("topic", "")).strip() \
                    or rp.pop_agenda_topic() or "operating system design"
                card = rp.research(topic)
                st.hub.emit("research", "done", card.to_dict())
                return card.to_dict()
            self._send_json(_start_job("research", _research))
        elif path == "/api/grow":
            def _grow(capture):
                from ...brain.telemetry_moe import grow
                card = grow()
                st.hub.emit("brain", "grow", card)
                return card
            self._send_json(_start_job("grow", _grow))
        elif path == "/api/auth/passwd":
            sess = st.sessions.lookup(token)
            if sess is None:
                self._send_json({"ok": False, "error": "login required"}, 403)
                return
            old = str(body.get("old", ""))
            new1 = str(body.get("new1", ""))
            new2 = str(body.get("new2", ""))
            try:
                if new1 != new2:
                    raise ValueError("the two new passwords differ")
                if len(new1) < 8:
                    raise ValueError("password must be at least 8 characters")
                st.users.change_password(sess.username, old, new1)
                # OS shadow sync (works when the server runs as root in the OS)
                synced = False
                try:
                    subprocess.run(
                        ["chpasswd"], input=f"{sess.username}:{new1}".encode(),
                        capture_output=True, timeout=10, check=True)
                    synced = True
                except (OSError, subprocess.SubprocessError):
                    pass
                st.hub.emit("security", "passwd_changed",
                            {"user": sess.username, "shadow_synced": synced})
                self._send_json({"ok": True, "shadow_synced": synced})
            except Exception as e:                       # noqa: BLE001
                self._send_json({"ok": False, "error": str(e)}, 200)
        else:
            self._send(404, _json_bytes({"error": "not found"}))

    # -------------------------------------------------------------------- SSE
    def _serve_sse(self, replay: int):
        st = self.server.state
        q = st.hub.subscribe(replay=replay)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            import time
            last_beat = time.time()
            while True:
                try:
                    ev = q.get(timeout=1.0)
                    # the UI contract: {seq, ts, kind, data}
                    wire = {"seq": ev.seq, "ts": ev.at, "kind": ev.kind,
                            "data": ev.payload, "layer": ev.layer}
                    self.wfile.write(
                        f"data: {json.dumps(wire, ensure_ascii=False, default=str)}\n\n"
                        .encode("utf-8"))
                    self.wfile.flush()
                    last_beat = time.time()
                except Exception:                               # noqa: BLE001
                    if time.time() - last_beat > 20:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_beat = time.time()
        except (BrokenPipeError, ConnectionError, OSError):
            pass
        finally:
            st.hub.unsubscribe(q)


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, state: WorkbenchState):
        super().__init__(addr, WorkbenchHandler)
        self.state = state


def serve(state: WorkbenchState, host="127.0.0.1", port=8765):
    srv = WorkbenchServer((host, port), state)
    # the daemon bridge: agentd runs as its own service; its events reach
    # the SSE stream through the structured log tail
    try:
        _bridge_agentd_logs(state.hub)
    except Exception:                                   # noqa: BLE001
        pass
    return srv
