"""Live thinking transparency (v4.1) — `live_think.py`.

The user's requirement: the PARALLEL REASONING process must be watchable
live, in the terminal AND in a browser — the system's decisions stop being
a black box:

    ThinkEventBus     a thread-safe publish/subscribe bus; the PRO emits
                      structured events as the parallel branches actually
                      spawn, retrieve, land evidence, get pruned, win and
                      commit through the gates
    LiveThinkPrinter  a bus subscriber that renders the events into the
                      running session's terminal as they happen
    ThinkWebViewer    a zero-dependency web view: a stdlib HTTP server
                      serving one self-contained HTML page and an SSE
                      (/events) endpoint — the browser shows the branch
                      cards appearing, pruning and committing IN REAL
                      TIME while :think runs in the session

Everything is offline and stdlib-only (http.server + json + threading);
there is no external dependency, no build step, and the viewer never starts
unless the user asks for it (`:thinkweb`).
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------- events
@dataclass
class ThinkEvent:
    """One observable step of a parallel thinking pass."""
    ts: float
    kind: str            # think_start|spawn|evidence|prune|select|gate|done
    word: str
    payload: dict = field(default_factory=dict)


class ThinkEventBus:
    """Thread-safe event bus (the PRO publishes, any number subscribe)."""

    def __init__(self, history: int = 256):
        self._subs: list = []
        self._lock = threading.Lock()
        self.events: list[ThinkEvent] = []
        self._history = history

    def subscribe(self, fn) -> callable:
        """fn(event: ThinkEvent); returns an unsubscribe callable."""
        with self._lock:
            self._subs.append(fn)

        def _off():
            with self._lock:
                if fn in self._subs:
                    self._subs.remove(fn)
        return _off

    def emit(self, kind: str, word: str, **payload) -> None:
        ev = ThinkEvent(ts=time.time(), kind=kind, word=word, payload=payload)
        with self._lock:
            self.events.append(ev)
            if len(self.events) > self._history:
                self.events = self.events[-self._history:]
            subs = list(self._subs)
        for fn in subs:                     # never let a viewer break thinking
            try:
                fn(ev)
            except Exception:
                pass

    def snapshot(self) -> list[ThinkEvent]:
        with self._lock:
            return list(self.events)

    def clear(self) -> None:
        with self._lock:
            self.events.clear()


# ---------------------------------------------------------------- CLI view
class LiveThinkPrinter:
    """Renders the bus events into the terminal as they happen."""

    def __init__(self, out=print):
        self.out = out
        self._pr = threading.RLock()

    def __call__(self, ev: ThinkEvent) -> None:
        p = ev.payload
        with self._pr:
            if ev.kind == "think_start":
                mode = p.get("mode", "")
                self.out(f"  [think-live] '{ev.word}': {len(p.get('hypotheses', []))}"
                          f" branch(es) spawning ({', '.join(p.get('hypotheses', []))})"
                          + (f" [{mode}]" if mode else ""))
            elif ev.kind == "spawn":
                qs = ", ".join(p.get("queries", [])[:2]) or "-"
                self.out(f"  [think-live]   -> branch {p.get('hypothesis','?').upper()}"
                         f" fired  (queries: {qs})")
            elif ev.kind == "evidence":
                src = ", ".join(p.get("sources", [])[:2]) or "-"
                self.out(f"  [think-live]   <- {p.get('hypothesis','?').upper()} landed:"
                         f" grade {p.get('grade') or '-'}"
                         f" conf {p.get('confidence', 0):.2f} [{src}]"
                         f" in {p.get('seconds', 0):.2f}s"
                         + (f" — {p.get('note')}" if p.get("note") else ""))
            elif ev.kind == "prune":
                self.out(f"  [think-live]   x  {p.get('hypothesis','?').upper()} pruned"
                         f" — {p.get('reason', 'lost the ranking')}")
            elif ev.kind == "select":
                self.out(f"  [think-live]   *  {p.get('hypothesis','?').upper()} SELECTED"
                         f" (conf {p.get('confidence', 0):.2f}) -> the gates")
            elif ev.kind == "gate":
                if p.get("committed"):
                    self.out(f"  [think-live] gate: G1-G4 PASSED — '{ev.word}'"
                             " COMMITTED to the live rules")
                else:
                    self.out("  [think-live] gate: refused — nothing committed"
                             + (f" ({p.get('note')})" if p.get("note") else ""))
            elif ev.kind == "done":
                self.out(f"  [think-live] done in {p.get('wall', 0):.2f}s — "
                         f"{p.get('kept', 0)}/{p.get('branches', 0)} branch(es) usable,"
                         f" speedup ~{p.get('speedup', 0):.1f}x")


# ---------------------------------------------------------------- web view
# The page is a single self-contained file (no CDN, no external fonts) so
# the viewer works on a fully offline machine.
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>NLCL v4.1 — Live Parallel Thinking</title>
<style>
:root{--bg:#0b0f17;--panel:#111827;--line:#1f2937;--fg:#e5e7eb;--dim:#9ca3af;
--noun:#60a5fa;--verb:#34d399;--adj:#fbbf24;--sel:#f472b6;--err:#f87171}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 "SF Mono",Menlo,Consolas,monospace}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;
justify-content:space-between;align-items:baseline;background:var(--panel)}
header h1{font-size:15px;margin:0;color:#fff;font-weight:600}
header .st{color:var(--dim)}
#wrap{max-width:920px;margin:0 auto;padding:18px 20px}
#hint{color:var(--dim);padding:10px 12px;border:1px dashed var(--line);
border-radius:8px}
.branch{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:10px 12px;margin:8px 0;display:flex;gap:10px;align-items:baseline}
.branch .tag{font-weight:700;min-width:86px}
.tag.noun{color:var(--noun)} .tag.verb{color:var(--verb)}
.tag.adjective{color:var(--adj)} .tag.winner{color:var(--sel)}
.branch.pruned{opacity:.45;text-decoration:line-through}
.branch.win{border-color:var(--sel)}
.branch .meta{color:var(--dim);font-size:12px}
.ev{color:var(--dim);font-size:12px;margin:2px 0;padding-left:12px}
.ev .k{color:var(--fg)}
.gate{border-color:#34d399}
footer{color:var(--dim);font-size:11px;margin-top:22px}
</style></head><body>
<header><h1>NLCL v4.1 — Live Parallel Thinking</h1>
<div class="st" id="conn">connecting…</div></header>
<div id="wrap"><div id="hint">waiting for events — run
<b>:think &lt;word&gt;</b> or <b>:thinklive &lt;word&gt;</b> in the NLCL
session and the parallel branches will appear here live.</div>
<div id="feed"></div>
<footer>ThinkEventBus over Server-Sent Events · stdlib only · offline</footer>
</div>
<script>
const feed=document.getElementById("feed");
const branches={};
const hint=document.getElementById("hint");
function tag(t,w){return '<span class="tag '+t+(w?" winner":"")+'">'+t.toUpperCase()+"</span>"}
function note(txt){const d=document.createElement("div");d.className="ev";
d.innerHTML=txt;feed.appendChild(d);}
function branch(h){let d=branches[h];
if(!d){d=document.createElement("div");d.className="branch";branches[h]=d;
feed.appendChild(d);}
return d;}
function on(ev){
 if(hint.style.display!=="none")hint.style.display="none";
 const p=ev.payload||{};
 if(ev.kind==="think_start"){
  note('<span class="k">think</span> word "'+ev.word+'" — '
   +(p.hypotheses||[]).length+" branch(es): "
   +(p.hypotheses||[]).join(", "));
 }else if(ev.kind==="spawn"){
  const d=branch(p.hypothesis);
  d.innerHTML=tag(p.hypothesis,false)
   +' <span class="meta">spawned · queries: '
   +((p.queries||[]).slice(0,3).join(" ")||"-")+"</span>";
 }else if(ev.kind==="evidence"){
  const d=branch(p.hypothesis);
  d.innerHTML=tag(p.hypothesis,false)
   +' <span class="meta">grade '+(p.grade||"-")+" · conf "
   +(p.confidence!=null?p.confidence.toFixed(2):"-")+" · ["
   +((p.sources||[]).slice(0,2).join(", ")||"-")+"] · "
   +(p.seconds!=null?p.seconds.toFixed(2)+"s":"")+"</span>"
   +(p.note?' <span class="meta">— '+p.note+"</span>":"");
 }else if(ev.kind==="prune"){
  const d=branch(p.hypothesis); if(d){d.classList.add("pruned");
   d.insertAdjacentHTML("beforeend",
    ' <span class="meta">pruned: '+(p.reason||"lost the ranking")+"</span>");}
 }else if(ev.kind==="select"){
  const d=branch(p.hypothesis); if(d){d.classList.add("win");
   d.insertAdjacentHTML("beforeend",
    ' <span class="meta">SELECTED · conf '
    +(p.confidence!=null?p.confidence.toFixed(2):"-")+" · &rarr; gates</span>");}
 }else if(ev.kind==="gate"){
  const d=document.createElement("div");d.className="branch gate";
  d.innerHTML='<span class="tag">GATE</span> <span class="meta">'
   +(p.committed?"G1–G4 passed — committed to the live rules"
    :"refused — nothing committed")+"</span>";
  feed.appendChild(d);
 }else if(ev.kind==="done"){
  note('<span class="k">done</span> '
   +(p.wall!=null?p.wall.toFixed(2):"?")+"s · speedup ~"
   +(p.speedup!=null?p.speedup.toFixed(1):"?")+"x");
 }
}
const es=new EventSource("/events");
es.onopen=()=>{document.getElementById("conn").textContent="live";}
es.onerror=()=>{document.getElementById("conn").textContent="reconnecting…";};
es.addEventListener("think",e=>{try{on(JSON.parse(e.data))}catch(x){}});
</script></body></html>
"""


class ThinkWebViewer:
    """Serves the live-thinking page + SSE event stream on localhost."""

    def __init__(self, bus: ThinkEventBus, host: str = "127.0.0.1",
                 port: int = 8765, out=print):
        self.bus = bus
        self.host = host
        self.port = int(port)
        self.out = out
        self._srv = None
        self._thread = None

    # ------------------------------------------------------------- control
    @property
    def running(self) -> bool:
        return self._srv is not None

    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> bool:
        """Bind and serve (daemon thread).  False when already running."""
        if self.running:
            return False
        viewer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/" or self.path.startswith("/index"):
                    body = _PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/events"):
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    q: queue.Queue = queue.Queue(maxsize=512)
                    off = viewer.bus.subscribe(q.put)
                    try:                       # replay the recent past first
                        for ev in viewer.bus.snapshot()[-40:]:
                            q.put(ev)
                    except Exception:
                        pass
                    try:
                        while True:
                            try:
                                ev = q.get(timeout=20.0)
                            except queue.Empty:
                                self.wfile.write(b": keep-alive\n\n")
                                self.wfile.flush()
                                continue
                            data = json.dumps({"ts": ev.ts, "kind": ev.kind,
                                               "word": ev.word,
                                               "payload": ev.payload})
                            self.wfile.write(f"event: think\ndata: {data}\n\n"
                                             .encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        off()
                elif self.path.startswith("/api/events"):
                    body = json.dumps(
                        [{"ts": e.ts, "kind": e.kind, "word": e.word,
                          "payload": e.payload} for e in viewer.bus.snapshot()]
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *_a):
                pass                       # quiet: it is a background viewer

        try:
            self._srv = ThreadingHTTPServer((self.host, self.port), _Handler)
        except OSError as e:
            self.out(f"   [thinkweb] could not bind {self.host}:{self.port}"
                     f" ({e}) — try another port")
            self._srv = None
            return False
        if self.port == 0:              # ephemeral: report the bound port
            self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever,
                                         name="thinkweb", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> bool:
        if not self.running:
            return False
        self._srv.shutdown()
        self._srv.server_close()
        self._srv = None
        self._thread = None
        return True
