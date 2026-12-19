"use strict";
/* NLCL AgentOS 10.0 — Glass Box Workbench front-end.
   Pure ES2017: no frameworks, no build step, no external requests, no console spam.

   Data flow:
     - GET  /api/agentd/status  polled every 3 s (the ONLY poll) — chips, brain,
       sparkline, device table all render from it
     - GET  /api/trace          SSE: {seq, ts, kind, data} — live feed + tail
     - everything else          on demand (panel action or tab open)

   Auth: GET is open; every POST carries the session token. A 403
   {"error":"login required"} opens the login modal and re-attempts the
   failed call exactly once after a successful sign-in.
*/

/* ================================================================= helpers */
function $(id){ return document.getElementById(id); }

function esc(s){
  return String(s).replace(/[&<>"']/g, function(c){
    return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];
  });
}

function toNum(v, d){ var n = Number(v); return isNaN(n) ? d : n; }
function toInt(v, d){ var n = parseInt(v, 10); return isNaN(n) ? d : n; }

function hhmmss(t){
  var d = new Date(toNum(t, Date.now() / 1000) * 1000);
  return d.toTimeString().slice(0, 8);
}

function fmtDur(sec){
  sec = Math.max(0, Math.round(toNum(sec, 0)));
  var d = Math.floor(sec / 86400),
      h = Math.floor((sec % 86400) / 3600),
      m = Math.floor((sec % 3600) / 60),
      s = sec % 60;
  if (d) return d + "d " + h + "h";
  if (h) return h + "h " + m + "m";
  if (m) return m + "m " + s + "s";
  return s + "s";
}

function fmtBytes(n){
  n = toNum(n, 0);
  var units = ["B", "KiB", "MiB", "GiB", "TiB"], i = 0;
  while (n >= 1024 && i < units.length - 1){ n /= 1024; i++; }
  return (i ? n.toFixed(1) : String(Math.round(n))) + " " + units[i];
}

/* cpu/mem forecast values are fractions; show % when the value is 0..1 */
function pctFrac(v){
  var n = toNum(v, null);
  if (n === null) return "n/a";
  if (n >= 0 && n <= 1) return (n * 100).toFixed(1) + "%";
  return String(v);
}

function numFmt(v){
  var n = toNum(v, null);
  if (n === null) return "n/a";
  if (Math.abs(n) >= 100) return n.toFixed(1);
  if (Math.abs(n) >= 1) return n.toFixed(2);
  return n.toFixed(4);
}

function unavailable(el, reason){
  el.innerHTML = '<p class="unavail">unavailable: ' + esc(reason) + "</p>";
}

/* ================================================================= state */
var App = {
  token: "", user: "", role: "",
  sse: null, sseState: "connecting", lastSeq: 0,
  agentd: null, agentdOk: false, agentdErr: "",
  devicesLoaded: false,
  hist: [],                       /* last 60 recon_rmse samples */
  lastSampleCycle: -1,
  deviceEvents: [],               /* newest first, capped at 60 */
  deviceEventIds: {},             /* dedupe map */
  logs: [], logSub: "all", logLevel: "all", liveTail: true, logsLoadedAt: 0,
  tab: "overview",
  feedCount: 0
};

var SESSION_KEY = "nlcl.workbench.session";

var KINDS = ["language", "input", "output", "tools", "vault", "agent", "forge",
             "swap", "cycle", "device", "anomaly", "repair", "evolution",
             "notification", "startup", "shutdown", "hds"];

/* SSE kinds that also tail into the Logs panel, mapped to a subsystem */
var TAIL_MAP = { cycle: "agentd", device: "hotplug", anomaly: "selfheal",
                 repair: "selfheal", evolution: "agentd",
                 notification: "workbench" };

var LOG_SUBS = ["all", "agentd", "hotplug", "selfheal", "selfbuild",
                "installer", "device", "workbench"];
var LOG_LEVELS = ["all", "info", "warn", "error"];

/* ================================================================= http */
async function getJson(path){
  var res = await fetch(path, { headers: { "Accept": "application/json" } });
  var data = null;
  try { data = await res.json(); } catch (e){ data = null; }
  if (!res.ok){
    var msg = (data && data.error) ? data.error : ("HTTP " + res.status);
    throw new Error(msg);
  }
  return data;
}

/* POST with token injection. On 403 {"error":"login required"} the login
   modal opens; after a successful sign-in the SAME call is re-attempted
   once, transparently to the caller. `needLogin` in the result then means
   "the user cancelled the sign-in (or the re-attempt was refused again)". */
var LoginBus = {
  waiters: [],
  flush: function(ok){
    var w = this.waiters.slice();
    this.waiters = [];
    for (var i = 0; i < w.length; i++) w[i](ok);
  }
};

async function postJson(path, body, what, retried){
  var payload = {};
  if (body){ for (var k in body){ if (Object.prototype.hasOwnProperty.call(body, k)) payload[k] = body[k]; } }
  if (App.token) payload.token = App.token;
  var res;
  try {
    res = await fetch(path, { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) });
  } catch (err){
    return { ok: false, status: 0, data: { error: "network error: " + err.message } };
  }
  var data = null;
  try { data = await res.json(); } catch (e){ data = null; }
  data = data || {};
  if (res.status === 403 && data.error === "login required"){
    if (!retried){
      openLogin("login required" + (what ? " — " + what : "") +
                " — the call re-attempts once you sign in.");
      var ok = await new Promise(function(resolve){ LoginBus.waiters.push(resolve); });
      if (ok && App.token) return postJson(path, body, what, true);
    }
    return { needLogin: true, ok: false, status: 403, data: data };
  }
  return { ok: res.ok, status: res.status, data: data };
}

/* ================================================================= auth */
function saveSession(){
  try {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(
      { token: App.token, user: App.user, role: App.role }));
  } catch (e){ /* private mode: keep the in-memory token only */ }
}

function restoreSession(){
  try {
    var raw = sessionStorage.getItem(SESSION_KEY);
    if (!raw) return;
    var j = JSON.parse(raw);
    if (j && j.token){ App.token = j.token; App.user = j.user || ""; App.role = j.role || ""; }
  } catch (e){ /* corrupt session entry: start fresh */ }
}

function renderAuth(){
  var logged = !!App.token;
  $("btn-login").hidden = logged;
  $("btn-logout").hidden = !logged;
  $("who").hidden = !logged;
  if (logged){
    $("who-name").textContent = App.user || "signed in";
    $("role-badge").textContent = App.role || "user";
  }
}

function logout(){
  App.token = ""; App.user = ""; App.role = "";
  LoginBus.flush(false);
  try { sessionStorage.removeItem(SESSION_KEY); } catch (e){}
  renderAuth();
}

function openLogin(msg){
  $("li-msg").textContent = msg || "";
  $("li-msg").className = "small muted";
  $("login-overlay").hidden = false;
  setTimeout(function(){ $("li-user").focus(); }, 0);
}

function closeLogin(){
  $("login-overlay").hidden = true;
  LoginBus.flush(false);            /* a cancelled sign-in also unblocks waiters */
}

async function doLogin(e){
  if (e) e.preventDefault();
  var u = $("li-user").value.trim(), p = $("li-pass").value;
  if (!u){
    $("li-msg").textContent = "enter a username";
    $("li-msg").className = "small bad";
    return;
  }
  $("li-btn").disabled = true;
  $("li-msg").textContent = "checking credentials…";
  $("li-msg").className = "small muted";
  var out = await postJson("/api/login", { username: u, password: p }, "sign in");
  $("li-btn").disabled = false;
  if (out.needLogin){                       /* /api/login itself answered 403 */
    $("li-msg").textContent = out.data && out.data.error
      ? out.data.error : "wrong username or password";
    $("li-msg").className = "small bad";
    return;
  }
  var j = out.data || {};
  if (!out.ok || !j.token){
    $("li-msg").textContent = j.error || ("login failed (HTTP " + out.status + ")");
    $("li-msg").className = "small bad";
    return;
  }
  App.token = j.token; App.user = j.username || u; App.role = j.role || "user";
  saveSession(); renderAuth();
  LoginBus.flush(true);             /* resume every blocked call — once each */
  closeLogin();
  $("li-pass").value = "";
}

/* ================================================================= tabs */
function setTab(name){
  App.tab = name;
  var btns = document.querySelectorAll(".tab-btn");
  for (var i = 0; i < btns.length; i++){
    btns[i].classList.toggle("active", btns[i].getAttribute("data-tab") === name);
  }
  var panels = document.querySelectorAll(".panel");
  for (var p = 0; p < panels.length; p++){
    panels[p].classList.toggle("active", panels[p].id === "tab-" + name);
  }
  if (name === "brain") drawSpark();
  if (name === "layers") loadGlass();
  if (name === "logs") loadLogs(true);
  if (name === "system"){ loadSelfbuildHistory(); loadAuthStatus(); }
  if (name === "monitor") monStart(); else monStop();
  if (name === "graphs") graphsLoadList();
}

/* ================================================================= SSE */
function setConn(state){
  var dot = $("conn-dot"), txt = $("conn-text");
  dot.className = "dot " + (state === "live" ? "live" : state === "reconn" ? "reconn" : "down");
  txt.textContent = "SSE " + (state === "live" ? "live"
    : state === "reconn" ? "reconnecting…" : "offline");
}

function openTrace(){
  var es;
  try { es = new EventSource("/api/trace"); }
  catch (e){ setConn("down"); return; }
  App.sse = es;
  es.onopen = function(){ setConn("live"); };
  es.onerror = function(){
    /* EventSource reconnects on its own; report which state we are in */
    setConn(es.readyState === 2 ? "down" : "reconn");
  };
  es.onmessage = function(m){ handleWire(m.data); };
  /* also accept named events, in case the server sets an `event:` field */
  KINDS.forEach(function(k){
    es.addEventListener(k, function(m){ handleWire(m.data); });
  });
}

function handleWire(raw){
  var ev;
  try { ev = JSON.parse(raw); } catch (e){ return; }
  if (!ev || typeof ev !== "object") return;
  var kind = ev.kind || ev.layer || "event";          /* tolerate the old shape */
  var data = (ev.data !== undefined) ? ev.data : (ev.payload || {});
  var seq = toInt(ev.seq, 0);
  if (seq && seq === App.lastSeq) return;              /* exact duplicate */
  if (seq) App.lastSeq = seq;
  var ts = (typeof ev.ts === "number") ? ev.ts : toNum(ev.at, Date.now() / 1000);
  routeEvent({ seq: seq, ts: ts, kind: kind, data: data });
}

function routeEvent(ev){
  feedAdd(ev);
  if (App.liveTail && TAIL_MAP[ev.kind]) logsPrepend(ev);
  if (ev.kind === "cycle"){
    var d = ev.data || {};
    if (d.n != null && toInt(d.n, -1) !== App.lastSampleCycle){
      App.lastSampleCycle = toInt(d.n, -1);
      pushSample(toNum(d.score, null));
    }
  }
  if (ev.kind === "device") deviceEventAdd(ev.data || {});
}

/* the live feed on Overview — every SSE kind lands here */
function feedAdd(ev){
  var box = $("feed");
  var first = box.firstElementChild;
  if (first && first.tagName === "P") box.removeChild(first);   /* placeholder */
  var row = document.createElement("div");
  row.className = "ev k-" + String(ev.kind).replace(/[^a-z0-9_-]/g, "");
  var t = document.createElement("span"); t.className = "t"; t.textContent = hhmmss(ev.ts);
  var k = document.createElement("span"); k.className = "k"; k.textContent = ev.kind;
  var s = document.createElement("span"); s.className = "s";
  var txt;
  try { txt = JSON.stringify(ev.data); } catch (e){ txt = "[unserializable]"; }
  s.textContent = txt.length > 220 ? txt.slice(0, 220) + "…" : txt;
  row.appendChild(t); row.appendChild(k); row.appendChild(s);
  box.insertBefore(row, box.firstChild);
  App.feedCount++;
  while (box.children.length > 250) box.removeChild(box.lastChild);
  $("feed-count").textContent = App.feedCount + " events";
}

/* ================================================================= poll */
async function pollAgentd(){
  var st;
  try {
    st = await getJson("/api/agentd/status");
    if (st && st.error) throw new Error(st.error);
  } catch (err){
    App.agentdOk = false;
    App.agentdErr = err && err.message ? err.message : String(err);
    renderChips(null);
    renderOverviewBrain(null);
    renderBrainPanel(null);
    renderDevicesPanel(null);
    return;
  }
  App.agentdOk = true; App.agentd = st; App.agentdErr = "";
  renderChips(st);
  renderOverviewBrain(st);
  renderBrainPanel(st);
  renderDevicesPanel(st);
  var s = st.last_score || {};
  if (st.cycles !== App.lastSampleCycle && s.recon_rmse != null){
    App.lastSampleCycle = st.cycles;
    pushSample(toNum(s.recon_rmse, null));
  }
}

function chip(cls, k, v){
  return '<span class="chip ' + (cls || "") + '"><span class="k">' + esc(k) +
         '</span><span class="v">' + esc(v) + "</span></span>";
}

function renderChips(st){
  var box = $("ov-chips");
  if (!st){
    box.innerHTML =
      chip("off", "agentd", "OFFLINE") +
      chip("off", "status", App.agentdErr ? "unavailable: " + App.agentdErr : "endpoint unreachable");
    return;
  }
  var s = st.last_score || {};
  var devs = (st.devices && st.devices.devices) || [];
  var anomalyChip;
  if (s.recon_rmse == null){
    anomalyChip = chip("off", "anomaly", "no score yet");
  } else {
    anomalyChip = s.anomaly
      ? chip("bad", "anomaly", "ANOMALY")
      : chip("good", "anomaly", "nominal");
  }
  box.innerHTML =
    chip("", "agentd", "cycle " + (st.cycles != null ? st.cycles : "—") +
         " · every " + (st.interval_s != null ? st.interval_s : "—") + "s · " +
         (st.mode || "?")) +
    chip("", "uptime", fmtDur(st.uptime_s)) +
    anomalyChip +
    chip("", "devices", devs.length + " attached") +
    chip("", "repairs", String(st.repairs != null ? st.repairs : 0)) +
    chip("", "evolution", (st.evolution_runs != null ? st.evolution_runs : 0) + " runs") +
    chip("", "boots", String((st.boot_counter && st.boot_counter.boots) || 0));
}

/* brain mini-card on Overview */
function renderOverviewBrain(st){
  var el = $("ov-brain");
  if (!st){
    if (!App.agentd) unavailable(el, "agentd offline (" + (App.agentdErr || "no status") + ")");
    return;
  }
  var s = st.last_score;
  if (!s || s.recon_rmse == null){
    el.innerHTML = '<p class="muted">no score yet — the first autonomy cycle has not completed.</p>';
    return;
  }
  var rmse = toNum(s.recon_rmse, 0);
  var thr = toNum(s.threshold, 0);
  var over = !!s.anomaly;
  var max = thr > 0 ? thr * 2 : Math.max(rmse * 2, 1);
  var fc = s.forecast || {};
  var html = '<div class="score-grid">' +
    '<div class="bar-wrap' + (thr > 0 ? " mark" : "") + '">' +
    '<progress class="rmse' + (over ? " over" : "") + '" max="' + max +
    '" value="' + Math.min(rmse, max) + '"></progress></div>' +
    '<div class="score-nums">' +
      '<span class="muted">recon_rmse</span>' +
      '<b class="' + (over ? "bad" : "good") + '">' + esc(s.recon_rmse) + "</b>" +
      '<span class="muted">threshold</span><b>' + esc(s.threshold) + "</b>" +
      '<span class="muted">expert</span><b>#' + (s.expert_id != null ? s.expert_id : "—") + "</b>" +
    "</div></div>" +
    '<div class="forecast">' +
      '<span class="fc"><span class="k">forecast loadavg1</span><span class="v">' + esc(numFmt(fc.loadavg1)) + "</span></span>" +
      '<span class="fc"><span class="k">cpu_user</span><span class="v">' + esc(pctFrac(fc.cpu_user)) + "</span></span>" +
      '<span class="fc"><span class="k">mem_used</span><span class="v">' + esc(pctFrac(fc.mem_used_frac)) + "</span></span>" +
    "</div>";
  var anom = st.anomalies_now || [];
  if (anom.length){
    var names = [];
    for (var i = 0; i < anom.length; i++){
      names.push(anom[i] && anom[i].signal ? anom[i].signal : String(anom[i]));
    }
    html += '<div class="anom-list">active anomalies: ' + esc(names.join(", ")) + "</div>";
  }
  el.innerHTML = html;
}

/* ================================================================= brain panel */
function kvRow(label, value){
  return '<div class="kv"><span>' + esc(label) + "</span><b>" + value + "</b></div>";
}

function renderBrainPanel(st){
  var dl = $("brain-model"), head = $("brain-score");
  if (!st){
    if (!App.agentd) unavailable(dl, "agentd offline (" + (App.agentdErr || "no status") + ")");
    return;
  }
  var b = st.brain || {};
  if (b.model || b.params != null){
    dl.innerHTML =
      kvRow("model", esc(b.model || "—")) +
      kvRow("params", esc(b.params != null ? Number(b.params).toLocaleString("en-US") : "—")) +
      kvRow("experts", esc(b.experts != null ? b.experts : "—")) +
      kvRow("trained at", esc(b.trained_at || "—")) +
      kvRow("train samples", esc(b.train_samples != null ? b.train_samples : "—")) +
      kvRow("threshold", esc(b.threshold != null ? b.threshold :
                             ((st.last_score || {}).threshold != null ? st.last_score.threshold : "—"))) +
      (b.weights ? kvRow("weights", '<span class="merkle">' + esc(b.weights) + "</span>") : "");
  } else {
    dl.innerHTML = '<p class="muted">the brain card is not in the agentd status yet.</p>';
  }
  var s = st.last_score || {};
  head.textContent = s.recon_rmse != null
    ? ("rmse " + s.recon_rmse + " · thr " + (s.threshold != null ? s.threshold : "?") +
       " · expert #" + (s.expert_id != null ? s.expert_id : "?") +
       (s.anomaly ? " · ANOMALOUS" : " · nominal"))
    : "";
  renderExpertBar(st);
  drawSpark();
}

function renderExpertBar(st){
  var wrap = $("expert-bar"), note = $("expert-note");
  if (!st){ wrap.innerHTML = ""; note.textContent = ""; return; }
  var b = st.brain || {}, s = st.last_score || {};
  var n = Math.max(1, toInt(b.experts, 4));            /* the MoE has 4 experts */
  var active = s.expert_id != null ? toInt(s.expert_id, -1) : -1;
  var html = "";
  for (var i = 0; i < n && i < 12; i++){
    html += '<div class="exp-seg' + (i === active ? " active" : "") + '">E' + i + "</div>";
  }
  wrap.innerHTML = html;
  note.textContent = active >= 0
    ? "expert #" + active + " is routing this snapshot"
    : "no expert has routed a snapshot yet";
}

/* sparkline — canvas, no libraries; keeps the last 60 samples in JS */
function pushSample(v){
  if (v == null || isNaN(v)) return;
  App.hist.push({ v: Number(v) });
  if (App.hist.length > 60) App.hist.shift();
  drawSpark();
}

function sparkFmt(v){
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

function drawSpark(){
  var c = $("spark");
  if (!c || !c.getContext) return;
  var w = Math.max(160, toNum(c.clientWidth, 480));
  var h = Math.max(90, toNum(c.clientHeight, 180));
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  var g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  var st = App.agentd || {};
  var s = st.last_score || {};
  var thr = toNum(s.threshold, toNum((st.brain || {}).threshold, 0));
  var hist = App.hist;
  var MONO = '11px ui-monospace, Menlo, Consolas, monospace';
  var PADL = 8, PADR = 62, PADT = 12, PADB = 22;
  var iw = w - PADL - PADR, ih = h - PADT - PADB;
  g.strokeStyle = "#232b38";
  g.strokeRect(0.5, 0.5, w - 1, h - 1);
  if (!hist.length){
    g.fillStyle = "#8b98ab";
    g.font = MONO;
    g.fillText("waiting for cycle samples…", 12, h / 2);
    return;
  }
  var vmax = thr > 0 ? thr * 1.6 : 0.05;
  for (var i = 0; i < hist.length; i++){ if (hist[i].v > vmax) vmax = hist[i].v; }
  vmax *= 1.12;
  function X(i){
    return PADL + (hist.length === 1 ? iw / 2 : i * (iw / (hist.length - 1)));
  }
  function Y(v){
    return PADT + ih * (1 - Math.min(v, vmax) / vmax);
  }
  /* horizontal grid + y labels */
  for (var gi = 0; gi <= 4; gi++){
    var yy = PADT + ih * gi / 4;
    g.strokeStyle = "rgba(139,152,171,.13)";
    g.beginPath(); g.moveTo(PADL, yy); g.lineTo(PADL + iw, yy); g.stroke();
    g.fillStyle = "#55627a"; g.font = "10px " + MONO.slice(4);
    g.fillText(sparkFmt(vmax * (1 - gi / 4)), PADL + iw + 6, yy + 3);
  }
  /* threshold line */
  if (thr > 0){
    g.strokeStyle = "#f85149";
    g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(PADL, Y(thr)); g.lineTo(PADL + iw, Y(thr)); g.stroke();
    g.setLineDash([]);
    g.fillStyle = "#f85149"; g.font = "10px " + MONO.slice(4);
    g.fillText("thr " + sparkFmt(thr), PADL + iw + 6, Y(thr) + 3);
  }
  /* area + line */
  g.beginPath();
  for (var p = 0; p < hist.length; p++){
    if (p === 0) g.moveTo(X(p), Y(hist[p].v)); else g.lineTo(X(p), Y(hist[p].v));
  }
  g.strokeStyle = "#39c5cf";
  g.lineWidth = 1.6;
  g.stroke();
  g.lineTo(X(hist.length - 1), PADT + ih);
  g.lineTo(X(0), PADT + ih);
  g.closePath();
  g.fillStyle = "rgba(57,197,207,.09)";
  g.fill();
  g.lineWidth = 1;
  /* last value dot + current value label */
  var last = hist[hist.length - 1];
  g.fillStyle = "#39c5cf";
  g.beginPath();
  g.arc(X(hist.length - 1), Y(last.v), 2.6, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = "#d5dde8"; g.font = MONO;
  g.fillText("now " + sparkFmt(last.v), PADL + iw + 6, Math.max(PADT + 9, Y(last.v) - 6));
  g.fillStyle = "#8b98ab";
  g.fillText("recon_rmse — last " + hist.length + " sample(s) (max 60)", PADL, h - 6);
}

/* ================================================================= devices */
function devBadge(cls){
  var safe = String(cls || "unknown").replace(/[^a-z0-9_-]/g, "");
  return '<span class="badge b-' + safe + '">' + esc(cls || "unknown") + "</span>";
}

function pyusbFlag(st){
  if (!st) return null;
  var dv = st.devices || {};
  if (typeof dv.pyusb === "boolean") return dv.pyusb;
  if (typeof dv.pyusb_available === "boolean") return dv.pyusb_available;
  if (dv.backend && typeof dv.backend.pyusb_available === "boolean") return dv.backend.pyusb_available;
  if (typeof st.pyusb === "boolean") return st.pyusb;
  return null;
}

function renderDevicesPanel(st){
  var area = $("dev-area");
  if (!st){
    if (!App.agentd){
      unavailable(area, "agentd offline (" + (App.agentdErr || "no status") + ")");
      unavailable($("hotplug-list"), "agentd offline (" + (App.agentdErr || "no status") + ")");
    }
    return;                                   /* otherwise: keep the last table */
  }
  var d = st.devices || {};
  var devs = d.devices || [];
  $("dev-summary").innerHTML =
    chip("", "attached", String(devs.length)) +
    chip("", "scans", d.scans != null ? String(d.scans) : "—") +
    chip(d.running ? "good" : "off", "watcher", d.running ? "running" : "stopped") +
    (d.interval_s != null ? chip("", "poll", d.interval_s + "s") : "");
  $("dev-count").textContent = devs.length + " device(s)";
  var flag = pyusbFlag(st);
  var note = $("pyusb-note");
  note.hidden = (flag !== false);
  if (flag === false) note.textContent = "endpoint I/O requires pyusb; discovery runs on sysfs";
  if (!devs.length){
    area.innerHTML = '<p class="muted">no USB devices attached right now. Plug one in — the watcher emits a hotplug event within a second.</p>';
  } else {
    var rows = "";
    for (var i = 0; i < devs.length; i++){
      var dv = devs[i];
      rows += "<tr><td>" + esc(dv.addr || "?") + "</td>" +
        "<td>" + esc((dv.vid || "?") + ":" + (dv.pid || "?")) + "</td>" +
        "<td>" + esc(dv.product || "—") + "</td>" +
        "<td>" + esc(dv.manufacturer || "—") + "</td>" +
        "<td>" + devBadge(dv["class"] || dv.devclass) + "</td>" +
        "<td>" + esc(dv.driver || "—") + "</td></tr>";
    }
    area.innerHTML = '<table class="dev-table"><thead><tr><th>addr</th><th>vid:pid</th>' +
      "<th>product</th><th>manufacturer</th><th>class</th><th>driver</th></tr></thead>" +
      "<tbody>" + rows + "</tbody></table>";
  }
  App.devicesLoaded = true;
  mergeDeviceEvents(d.recent_events);
  renderHotplugList();
}

function devEventId(e){
  return e.event_id || ((e.addr || "") + "|" + (e.kind || "") + "|" + (e.ts || ""));
}

function normDevEvent(e){
  return { id: devEventId(e), kind: String(e.kind || "event"),
           addr: e.addr || "?", vid: e.vid || "", pid: e.pid || "",
           product: e.product || "", cls: (e["class"] || e.devclass || ""),
           ts: toNum(e.ts, Date.now() / 1000) };
}

function mergeDeviceEvents(serverList){
  var list = serverList || [];
  for (var i = 0; i < list.length; i++){
    var id = devEventId(list[i]);
    if (!App.deviceEventIds[id]){
      App.deviceEventIds[id] = true;
      App.deviceEvents.push(normDevEvent(list[i]));
    }
  }
  App.deviceEvents.sort(function(a, b){ return b.ts - a.ts; });
  if (App.deviceEvents.length > 60) App.deviceEvents = App.deviceEvents.slice(0, 60);
}

function deviceEventAdd(e){
  var id = devEventId(e);
  if (App.deviceEventIds[id]) return;
  App.deviceEventIds[id] = true;
  App.deviceEvents.unshift(normDevEvent(e));
  if (App.deviceEvents.length > 60) App.deviceEvents.pop();
  renderHotplugList();
}

function renderHotplugList(){
  var box = $("hotplug-list");
  if (!App.deviceEvents.length){
    box.innerHTML = '<p class="muted">no hotplug events yet — device add/remove will appear here live.</p>';
    return;
  }
  var html = "";
  for (var i = 0; i < App.deviceEvents.length; i++){
    var e = App.deviceEvents[i];
    html += '<div class="hp ' + (e.kind === "added" ? "hp-add" : "hp-rm") + '">' +
      '<span class="t">' + esc(hhmmss(e.ts)) + "</span>" +
      '<span class="tagged">' + esc(e.kind.toUpperCase()) + "</span>" +
      '<span class="dev">' + esc(e.addr + "  " + (e.vid || "?") + ":" + (e.pid || "?")) + "</span>" +
      '<span class="what">' + esc((e.product ? e.product + " " : "") + "[" + (e.cls || "?") + "]") + "</span></div>";
  }
  box.innerHTML = html;
}

async function scanNow(){
  var btn = $("scan-btn"), out = $("scan-out");
  btn.disabled = true;
  out.textContent = "scanning…";
  out.className = "small muted";
  var r = await postJson("/api/devices/scan", {}, "device scan");
  btn.disabled = false;
  if (r.needLogin){
    out.textContent = "login required — the scan was not run.";
    out.className = "small warn";
    return;
  }
  var j = r.data || {};
  if (!r.ok){
    out.textContent = "scan failed: " + (j.error || ("HTTP " + r.status));
    out.className = "small bad";
    return;
  }
  var n = (j.devices || j.items || []).length;
  var count = j.count != null ? j.count : n;
  var note = j.note || j.backend || "";
  out.textContent = "scan complete — " + count + " device(s) seen" +
    (note ? " · " + note : "");
  out.className = "small ok";
  pollAgentd();
}

/* ================================================================= logs */
function normLog(rec){
  var ts = rec.ts;
  var when, sort;
  if (typeof ts === "number"){
    when = hhmmss(ts);
    try { sort = new Date(ts * 1000).toISOString(); } catch (e){ sort = String(ts); }
  } else {
    var s = String(ts || "");
    when = s.length >= 19 ? s.slice(11, 19) : s;
    sort = s;
  }
  return { when: when, sort: sort,
           subsystem: String(rec.subsystem || "sys"),
           level: String(rec.level || "info"),
           event: String(rec.event || ""),
           data: rec.data || {} };
}

async function loadLogs(force){
  if (!force && App.logs.length && (Date.now() - App.logsLoadedAt) < 30000) return;
  var state = $("log-state"), body = $("log-body");
  state.textContent = "loading logs…";
  state.className = "placeholder";
  var arr;
  try { arr = await getJson("/api/logs?n=200"); }
  catch (err){
    state.textContent = "unavailable: " + (err && err.message ? err.message : String(err));
    state.className = "unavail";
    body.innerHTML = "";
    return;
  }
  if (!Array.isArray(arr)) arr = (arr && (arr.logs || arr.events || arr.records)) || [];
  App.logs = [];
  for (var i = 0; i < arr.length; i++) App.logs.push(normLog(arr[i] || {}));
  App.logs.sort(function(a, b){ return a.sort < b.sort ? 1 : a.sort > b.sort ? -1 : 0; });
  App.logsLoadedAt = Date.now();
  state.textContent = "";
  state.className = "";
  renderLogs();
}

function logsPrepend(ev){
  var d = ev.data || {};
  var rec = {
    when: hhmmss(ev.ts),
    sort: new Date(ev.ts * 1000).toISOString(),
    subsystem: TAIL_MAP[ev.kind] || ev.kind,
    level: ev.kind === "anomaly" ? "warn" : "info",
    event: d.event || ev.kind,
    data: d
  };
  App.logs.unshift(rec);
  if (App.logs.length > 500) App.logs.pop();
  if (App.tab === "logs") renderLogs();
}

function renderLogs(){
  var body = $("log-body");
  var rows = [];
  for (var i = 0; i < App.logs.length; i++){
    var r = App.logs[i];
    if (App.logSub !== "all" && r.subsystem !== App.logSub) continue;
    if (App.logLevel !== "all" && r.level !== App.logLevel) continue;
    rows.push(r);
  }
  var max = Math.min(rows.length, 400);
  var html = "";
  for (var j = 0; j < max; j++){
    var row = rows[j];
    var dj;
    try { dj = JSON.stringify(row.data); } catch (e){ dj = "{}"; }
    if (dj === "{}") dj = "";
    if (dj.length > 300) dj = dj.slice(0, 300) + "…";
    html += '<tr class="lv-' + esc(row.level) + '">' +
      "<td>" + esc(row.when) + "</td>" +
      '<td><span class="sub-badge">' + esc(row.subsystem) + "</span></td>" +
      '<td><span class="lvl-badge lv-' + esc(row.level) + '">' + esc(row.level) + "</span></td>" +
      '<td class="evname">' + esc(row.event || "—") + "</td>" +
      '<td class="d">' + esc(dj) + "</td></tr>";
  }
  if (!max){
    html = '<tr><td colspan="5"><span class="placeholder">no log records match the current filters.</span></td></tr>';
  }
  body.innerHTML = html;
  $("log-count").textContent = rows.length + " record(s) · live tail " +
    (App.liveTail ? "on" : "off");
}

function buildLogFilters(){
  var subs = $("log-subs"), lvls = $("log-levels");
  function mk(parent, val, target){
    var b = document.createElement("button");
    b.type = "button";
    b.className = "fbtn";
    b.setAttribute("data-f", val);
    b.textContent = val;
    b.onclick = function(){
      if (target === "sub") App.logSub = val; else App.logLevel = val;
      syncFilterBtns();
      renderLogs();
    };
    parent.appendChild(b);
  }
  for (var i = 0; i < LOG_SUBS.length; i++) mk(subs, LOG_SUBS[i], "sub");
  for (var j = 0; j < LOG_LEVELS.length; j++) mk(lvls, LOG_LEVELS[j], "level");
  syncFilterBtns();
}

function syncFilterBtns(){
  var subs = $("log-subs").querySelectorAll(".fbtn");
  for (var i = 0; i < subs.length; i++){
    subs[i].classList.toggle("on", subs[i].getAttribute("data-f") === App.logSub);
  }
  var lvls = $("log-levels").querySelectorAll(".fbtn");
  for (var j = 0; j < lvls.length; j++){
    lvls[j].classList.toggle("on", lvls[j].getAttribute("data-f") === App.logLevel);
  }
}

/* ================================================================= layers (v9) */
async function loadGlass(){
  var host = $("glass-cards");
  var j;
  try { j = await getJson("/api/v9"); }
  catch (err){
    host.innerHTML = '<p class="unavail">unavailable: ' +
      esc(err && err.message ? err.message : String(err)) + "</p>";
    return;
  }
  if (j.error){
    host.innerHTML = '<p class="unavail">unavailable: ' + esc(j.error) + "</p>";
    return;
  }
  renderGlass(j);
}

function renderGlass(j){
  var host = $("glass-cards");
  var cl = j.command_log || {};
  var ts = j.tensor_state || {};
  var nt = j.neural_trace || [];
  var html = "";

  /* command log card */
  html += '<div class="card"><div class="card-head"><span>Glass Box — command log</span>' +
    '<span class="spacer"></span><span class="head-note">' +
    (cl.entries != null ? cl.entries : 0) + " entries</span>" +
    '<span class="lvl-badge ' + (cl.verified ? "lv-info" : "lv-error") + '">' +
    (cl.verified ? "chain verified" : "CHAIN BROKEN") + "</span></div>" +
    '<div class="card-body">' +
    kvRow("merkle root", '<span class="merkle">' + esc(cl.merkle_root || "—") + "</span>") +
    '<pre class="mini-out">' +
    esc(((cl.tail || []).join("\n")) || "— no autonomous commands recorded yet —") +
    "</pre></div></div>";

  /* tensor state card */
  html += '<div class="card"><div class="card-head"><span>Tensor state</span>' +
    '<span class="spacer"></span><span class="head-note">' + esc(ts.ts || "") + "</span></div>" +
    '<div class="card-body">';
  var names = [];
  for (var k in ts){ if (k !== "ts" && Object.prototype.hasOwnProperty.call(ts, k)) names.push(k); }
  if (names.length){
    names.sort();
    for (var n = 0; n < names.length; n++){
      var src;
      try { src = JSON.stringify(ts[names[n]]); } catch (e){ src = "{}"; }
      if (src.length > 240) src = src.slice(0, 240) + "…";
      html += kvRow(names[n], esc(src));
    }
  } else {
    html += '<p class="muted">no tensor sources attached yet — run a layer to attach them.</p>';
  }
  html += "</div></div>";

  /* neural trace card */
  html += '<div class="card"><div class="card-head"><span>Neural trace — recent decisions</span></div><div class="card-body">';
  if (nt.length){
    for (var r = 0; r < nt.length; r++){
      var rec = nt[r] || {};
      html += '<div class="nt"><div class="nt-d">' + esc(rec.decision || "—") +
        ' <span class="muted small">' + esc(rec.ts || "") + "</span></div>";
      var acts = rec.activations || {};
      var anames = [];
      for (var a in acts){ if (Object.prototype.hasOwnProperty.call(acts, a)) anames.push(a); }
      for (var ai = 0; ai < anames.length && ai < 5; ai++){
        var v = toNum(acts[anames[ai]], 0);
        var filled = Math.round(Math.max(0, Math.min(1, v)) * 8);
        var bar = "";
        for (var bi = 0; bi < filled; bi++) bar += "█";
        for (var be = filled; be < 8; be++) bar += "·";
        html += '<div class="nt-a"><span class="nt-name">' + esc(anames[ai]) +
          '</span><span class="nt-bar">' + bar + "</span> " +
          (v >= 0 ? "+" : "") + v.toFixed(3) + "</div>";
      }
      if (rec.note) html += '<div class="nt-a">note: ' + esc(rec.note) + "</div>";
      html += "</div>";
    }
  } else {
    html += '<p class="muted">no decisions traced yet.</p>';
  }
  html += "</div></div>";
  host.innerHTML = html;
}

function colorizeLines(lines){
  var html = "";
  var arr = lines || [];
  for (var i = 0; i < arr.length; i++){
    var s = String(arr[i]);
    var cls = "ln-dim";
    if (/FAIL|FAILED|ERROR|DENY|DENIED|refused|rejected|aborted|broken/i.test(s)) cls = "ln-bad";
    else if (/PASS|passed|OK\b|verified|ALLOW|promoted|allowed|built/i.test(s)) cls = "ln-ok";
    else if (/warn|canary|pending|quarantine|timeout/i.test(s)) cls = "ln-warn";
    html += '<span class="' + cls + '">' + esc(s) + "</span>\n";
  }
  return html;
}

function flattenCard(j){
  var lines = [];
  var keys = ["card", "model_check", "oversight", "cards", "coordination"];
  for (var i = 0; i < keys.length; i++){
    var v = j[keys[i]];
    if (!v) continue;
    if (Array.isArray(v)){
      for (var x = 0; x < v.length; x++) lines.push(keys[i] + ": " + JSON.stringify(v[x]));
    } else {
      for (var k in v){
        if (Object.prototype.hasOwnProperty.call(v, k))
          lines.push(keys[i] + "." + k + ": " + JSON.stringify(v[k]));
      }
    }
  }
  return lines.length ? lines : null;
}

async function runLayer(btn){
  var layer = btn.getAttribute("data-layer");
  var out = $("out-" + layer);
  if (layer === "glass"){
    /* L7 is the snapshot facade: refresh the cards above */
    out.hidden = true;
    await loadGlass();
    return;
  }
  btn.disabled = true;
  out.hidden = false;
  out.innerHTML = '<span class="ln-dim">running — the layer executes live…</span>';
  var r = await postJson("/api/v9/run", { layer: layer }, "run layer " + layer);
  btn.disabled = false;
  if (r.needLogin){
    out.innerHTML = '<span class="ln-bad">login required — the layer was not run.</span>';
    return;
  }
  var j = r.data || {};
  if (!r.ok){
    out.innerHTML = '<span class="ln-bad">' + esc(j.error || ("HTTP " + r.status)) + "</span>";
    return;
  }
  var lines = j.lines && j.lines.length ? j.lines : flattenCard(j);
  if (!lines || !lines.length){
    out.innerHTML = '<span class="ln-dim">the layer returned no output.</span>';
    return;
  }
  out.innerHTML = colorizeLines(lines);
}

/* forge: keep the legacy sentence + tool-call interactions */
async function forgeBuild(e){
  e.preventDefault();
  var sent = $("forge-sentence").value.trim();
  if (!sent) return;
  var btn = $("forge-btn"), out = $("forge-report");
  btn.disabled = true;
  out.classList.remove("empty");
  out.innerHTML = '<span class="ln-dim">forging — the gates are running…</span>';
  var r = await postJson("/api/forge", { sentence: sent }, "forge a tool");
  btn.disabled = false;
  if (r.needLogin){
    out.innerHTML = '<span class="ln-bad">login required — the forge did not run.</span>';
    return;
  }
  var j = r.data || {};
  if (j.error){
    out.innerHTML = '<span class="ln-bad">' + esc(j.error) + "</span>";
    return;
  }
  var html = colorizeLines(j.lines || []);
  out.innerHTML = html || '<span class="ln-dim">the forge returned no lines.</span>';
}

async function forgeCall(e){
  e.preventDefault();
  var tool = $("forge-tool").value.trim();
  var text = $("forge-text").value;
  if (!tool) return;
  var out = $("forge-out");
  out.classList.remove("empty");
  out.innerHTML = '<span class="ln-dim">calling ' + esc(tool) + "…</span>";
  var r = await postJson("/api/forge/call", { tool: tool, text: text },
                         "call a forged tool");
  if (r.needLogin){
    out.innerHTML = '<span class="ln-bad">login required — the call did not run.</span>';
    return;
  }
  var j = r.data || {};
  if (j.ok){
    var res;
    try { res = JSON.stringify(j.result); } catch (err){ res = String(j.result); }
    out.innerHTML = '<span class="ln-ok">result:</span> <span class="ln-dim">' + esc(res) + "</span>";
  } else {
    out.innerHTML = '<span class="ln-bad">error: ' + esc(j.error || ("HTTP " + r.status)) + "</span>";
  }
}

/* ================================================================= overview actions */
async function sendCommand(e){
  e.preventDefault();
  var inp = $("cmd-inp"), out = $("cmd-out");
  var text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  out.hidden = false;
  var u = document.createElement("div");
  u.className = "cmd-u";
  u.textContent = "> " + text;
  out.appendChild(u);
  var wait = document.createElement("div");
  wait.className = "cmd-wait";
  wait.textContent = "…";
  out.appendChild(wait);
  var r = await postJson("/api/command", { text: text }, "run a command");
  out.removeChild(wait);
  if (r.needLogin){
    var m = document.createElement("div");
    m.className = "cmd-err";
    m.textContent = "login required — the command was not run.";
    out.appendChild(m);
    out.scrollTop = out.scrollHeight;
    return;
  }
  var j = r.data || {};
  if (!r.ok){
    var er = document.createElement("div");
    er.className = "cmd-err";
    er.textContent = "error: " + (j.error || ("HTTP " + r.status));
    out.appendChild(er);
    out.scrollTop = out.scrollHeight;
    return;
  }
  var lines = j.lines || [];
  for (var i = 0; i < lines.length; i++){
    var ln = document.createElement("div");
    var s = String(lines[i]);
    if (s.indexOf("?") === 0) ln.className = "cmd-line cmd-warn";
    else if (/error|unknown|failed|cannot/i.test(s)) ln.className = "cmd-line cmd-err";
    else if (/^(ok|done|created|passed|built|enabled)/i.test(s)) ln.className = "cmd-line cmd-ok";
    else ln.className = "cmd-line";
    ln.textContent = s;
    out.appendChild(ln);
  }
  out.scrollTop = out.scrollHeight;
}

async function agentRun(){
  var btn = $("ag-run"), rep = $("ag-report");
  btn.disabled = true;
  rep.classList.remove("empty");
  rep.innerHTML = '<span class="ln-dim">the agent is working — it picks the goal, plans, runs the gates…</span>';
  var r = await postJson("/api/agent/run", {}, "let the agent work");
  btn.disabled = false;
  if (r.needLogin){
    rep.innerHTML = '<span class="ln-bad">login required — the agent did not run.</span>';
    return;
  }
  var j = r.data || {};
  if (!r.ok){
    rep.innerHTML = '<span class="ln-bad">' + esc(j.error || ("HTTP " + r.status)) + "</span>";
    return;
  }
  renderAgentReport(j);
}

function renderAgentReport(j){
  var rep = $("ag-report");
  var goal = (j.goal && j.goal.sentence) || "";
  var state = String(j.state || "");
  var html = '<div class="ag-head">' +
    '<span class="lvl-badge ' + (state === "awaiting_approval" ? "lv-warn" : "lv-info") + '">' +
    esc(state || "done") + "</span>" +
    '<span class="muted small">report ' + esc(j.report_id || "—") + "</span>" +
    (goal ? '<span class="ag-goal">goal: ' + esc(goal) + "</span>" : "") +
    "</div>";
  html += colorizeLines(j.lines || []);
  rep.innerHTML = html;
  $("ag-approve").hidden = (state !== "awaiting_approval");
}

async function agentVerdict(verdict){
  var fb = $("ag-feedback").value.trim();
  var out = $("ag-report");
  var r = await postJson("/api/agent/approve",
                         { verdict: verdict, feedback: fb }, "approve the agent report");
  if (r.needLogin){
    out.innerHTML = '<span class="ln-bad">login required — the verdict was not recorded.</span>';
    return;
  }
  var j = r.data || {};
  if (!r.ok || j.ok === false){
    out.innerHTML = '<span class="ln-bad">verdict rejected: ' +
      esc(j.error || ("HTTP " + r.status)) + "</span>";
    return;
  }
  var html = '<div class="ag-head"><span class="lvl-badge lv-info">verdict recorded: ' +
    esc(verdict) + "</span></div>";
  if (j.rolled_back && j.rolled_back.length){
    html += '<span class="ln-bad">rolled back: ' + esc(j.rolled_back.join(", ")) + "</span>\n";
  }
  var notes = j.notes || [];
  for (var i = 0; i < notes.length; i++) html += '<span class="ln-dim">note: ' + esc(notes[i]) + "</span>\n";
  if (fb) html += '<span class="ln-dim">feedback: ' + esc(fb) + "</span>\n";
  out.innerHTML = html;
  $("ag-approve").hidden = true;
  $("ag-feedback").value = "";
}

async function promoteProposal(){
  var id = $("promote-id").value.trim();
  var out = $("promote-out");
  if (!id){
    out.textContent = "enter a proposal id first.";
    out.className = "small warn";
    return;
  }
  out.textContent = "promoting…";
  out.className = "small muted";
  var r = await postJson("/api/promote", { proposal_id: id }, "promote a proposal");
  if (r.needLogin){
    out.textContent = "login required — the proposal was not promoted.";
    out.className = "small warn";
    return;
  }
  var j = r.data || {};
  out.textContent = j.ok ? "promoted — the canary window is closed."
    : "failed: " + (j.error || "proposal not found");
  out.className = "small " + (j.ok ? "ok" : "bad");
  if (j.ok) $("promote-id").value = "";
}

async function rollbackAgent(){
  var agent = $("rb-agent").value.trim();
  var out = $("rb-out");
  if (!agent){
    out.textContent = "enter an agent name first.";
    out.className = "small warn";
    return;
  }
  var reason = $("rb-reason").value.trim() || "workbench rollback";
  out.textContent = "rolling back…";
  out.className = "small muted";
  var r = await postJson("/api/rollback", { agent: agent, reason: reason },
                         "rollback an agent");
  if (r.needLogin){
    out.textContent = "login required — the rollback was not performed.";
    out.className = "small warn";
    return;
  }
  var j = r.data || {};
  out.textContent = j.ok ? ("rolled back " + agent + ".")
    : "failed: " + (j.error || "the rollback window is closed");
  out.className = "small " + (j.ok ? "ok" : "bad");
  if (j.ok) $("rb-agent").value = "";
}

/* ================================================================= system */
function installAsk(){
  var box = $("install-confirm");
  $("confirm-target").textContent = $("disk-inp").value.trim() || "/dev/sda";
  $("erase-inp").value = "";
  $("erase-btn").disabled = true;
  box.hidden = false;
  setTimeout(function(){ $("erase-inp").focus(); }, 0);
}

function installCancel(){
  $("install-confirm").hidden = true;
  $("erase-inp").value = "";
}

async function installGo(){
  var disk = $("disk-inp").value.trim() || "/dev/sda";
  var btn = $("erase-btn"), out = $("install-out");
  btn.disabled = true;
  out.innerHTML = '<p class="placeholder">installing — partitioning, formatting, copying the root, installing bootloaders… this can take minutes.</p>';
  var r = await postJson("/api/install", { disk: disk, yes: false }, "install to disk");
  btn.disabled = false;
  $("install-confirm").hidden = true;
  $("erase-inp").value = "";
  if (r.needLogin){
    out.innerHTML = '<p class="unavail">login required — nothing was written to the disk.</p>';
    return;
  }
  renderInstallResult(r.data || {});
}

function renderInstallResult(j){
  var out = $("install-out");
  var html = "";
  if (j.error){
    out.innerHTML = '<div class="danger-box">install refused: ' + esc(j.error) + "</div>";
    return;
  }
  if (Array.isArray(j.steps) && j.steps.length){
    html += '<ol class="steps">';
    for (var i = 0; i < j.steps.length; i++){
      var s = j.steps[i];
      html += "<li>" + esc(typeof s === "string" ? s : JSON.stringify(s)) + "</li>";
    }
    html += "</ol>";
  } else if (j.ok === true){
    html += '<div class="ok-box">install finished on ' + esc(j.disk || "?") +
      " in " + (j.wall_s != null ? esc(j.wall_s) : "?") + " s.</div><ol class=\"steps\">";
    if (j.root_uuid) html += "<li>root partition ext4 — UUID " + esc(j.root_uuid) + "</li>";
    if (j.esp_uuid) html += "<li>EFI system partition FAT32 — UUID " + esc(j.esp_uuid) + "</li>";
    html += "<li>bootloader: syslinux MBR (BIOS) + \\EFI\\BOOT\\BOOTX64.EFI (UEFI fallback)</li>";
    html += "<li>data carried over: /var/lib/nlcl, /var/log/nlcl, /etc/nlcl</li>";
    if (j.note) html += "<li>" + esc(j.note) + "</li>";
    html += "</ol>";
  } else {
    html += '<ol class="steps">';
    for (var k in j){
      if (Object.prototype.hasOwnProperty.call(j, k)){
        var v;
        try { v = JSON.stringify(j[k]); } catch (e){ v = String(j[k]); }
        html += "<li>" + esc(k) + ": " + esc(v) + "</li>";
      }
    }
    html += "</ol>";
  }
  out.innerHTML = html;
}

async function selfbuildRun(){
  var btn = $("selfbuild-btn"), out = $("selfbuild-out");
  btn.disabled = true;
  out.innerHTML = '<p class="placeholder">rebuilding — verifying sources, running self-tests, writing the ISO… this can take a while.</p>';
  var r = await postJson("/api/selfbuild", {}, "rebuild the ISO");
  btn.disabled = false;
  if (r.needLogin){
    out.innerHTML = '<p class="unavail">login required — the build did not run.</p>';
    return;
  }
  renderSelfbuildCard(r.data || {}, out);
  loadSelfbuildHistory();
}

function renderSelfbuildCard(j, el){
  if (j.error || j.ok === false){
    var html = '<div class="danger-box">build refused' +
      (j.error ? ": " + esc(j.error) : " — the self-test failed") + "</div>";
    if (j.checks && j.checks.length) html += '<pre class="mini-out">' + colorizeLines(j.checks) + "</pre>";
    el.innerHTML = html;
    return;
  }
  var html = '<div class="ok-box">ISO built in ' +
    (j.wall_s != null ? esc(j.wall_s) : "?") + " s — " + esc(fmtBytes(j.size_bytes)) + "</div>";
  html += kvRow("iso", '<span class="wrap">' + esc(j.iso || "?") + "</span>");
  html += kvRow("digest", '<span class="wrap">' + esc(j.digest || "?") + "</span>");
  if (j.checks && j.checks.length){
    html += '<pre class="mini-out">' + colorizeLines(j.checks) + "</pre>";
  }
  el.innerHTML = html;
}

async function loadSelfbuildHistory(){
  var el = $("selfbuild-history");
  el.innerHTML = '<p class="placeholder">loading build history…</p>';
  var j;
  try { j = await getJson("/api/selfbuild/history"); }
  catch (err){
    el.innerHTML = '<p class="unavail">unavailable: ' +
      esc(err && err.message ? err.message : String(err)) + "</p>";
    return;
  }
  var arr = j;
  if (!Array.isArray(arr)) arr = (j && (j.builds || j.history || j.entries)) || [];
  if (!arr.length){
    el.innerHTML = '<p class="muted">no previous builds recorded on this node.</p>';
    return;
  }
  var html = "";
  var max = Math.min(arr.length, 12);
  for (var i = 0; i < max; i++){
    var b = arr[i] || {};
    var iso = String(b.iso || b.out || "?").split("/").pop();
    html += '<div class="hb">' +
      '<span class="t">' + esc(b.built_at || b.started || "—") + "</span>" +
      '<span class="iso">' + esc(iso) + "</span>" +
      '<span class="sz">' + (b.size_bytes != null ? esc(fmtBytes(b.size_bytes)) : "—") + "</span>" +
      '<span class="ws">' + (b.wall_s != null ? esc(b.wall_s) + "s" : "—") + "</span>" +
      (b.ok === false ? '<span class="lvl-badge lv-error">failed</span>'
                      : '<span class="lvl-badge lv-info">ok</span>') +
      "</div>";
  }
  el.innerHTML = html;
}

async function loadAuthStatus(){
  var el = $("auth-status");
  el.innerHTML = '<p class="placeholder">loading account status…</p>';
  var j;
  try { j = await getJson("/api/auth/status"); }
  catch (err){
    el.innerHTML = '<p class="unavail">unavailable: ' +
      esc(err && err.message ? err.message : String(err)) + "</p>";
    return;
  }
  function pillList(list){
    if (!list || !list.length) return '<span class="muted">none</span>';
    var out = "";
    for (var i = 0; i < list.length; i++) out += '<span class="pill">' + esc(list[i]) + "</span>";
    return out;
  }
  el.innerHTML =
    kvRow("accounts installed", j.installed ? "yes" : "no — run: nlcl install") +
    kvRow("workbench users", pillList(j.users)) +
    kvRow("os users", pillList(j.os_users));
}

function togglePasswdForm(){
  var f = $("passwd-form");
  f.hidden = !f.hidden;
  if (!f.hidden){
    f.reset();
    $("passwd-out").textContent = "";
    setTimeout(function(){ $("pw-old").focus(); }, 0);
  }
}

async function passwdSubmit(e){
  e.preventDefault();
  var old = $("pw-old").value, n1 = $("pw-new1").value, n2 = $("pw-new2").value;
  var out = $("passwd-out");
  if (n1 !== n2){
    out.textContent = "the two new passwords do not match.";
    out.className = "small bad";
    return;
  }
  out.textContent = "changing…";
  out.className = "small muted";
  var r = await postJson("/api/auth/passwd",
                         { old: old, new1: n1, new2: n2 }, "change your password");
  if (r.needLogin){
    out.textContent = "login required — the password was not changed.";
    out.className = "small warn";
    return;
  }
  var j = r.data || {};
  if (r.ok && j.ok !== false){
    out.textContent = "password changed.";
    out.className = "small ok";
    $("passwd-form").hidden = true;
  } else {
    out.textContent = "failed: " + (j.error || j.reason || ("HTTP " + r.status));
    out.className = "small bad";
  }
}

/* ================================================================= boot */
function bind(){
  $("btn-login").onclick = function(){ openLogin(""); };
  $("btn-logout").onclick = logout;
  $("login-form").addEventListener("submit", doLogin);
  $("li-cancel").onclick = closeLogin;

  var tabs = document.querySelectorAll(".tab-btn");
  for (var i = 0; i < tabs.length; i++){
    tabs[i].onclick = (function(btn){
      return function(){ setTab(btn.getAttribute("data-tab")); };
    })(tabs[i]);
  }

  /* overview */
  $("cmd-form").addEventListener("submit", sendCommand);
  $("ag-run").onclick = agentRun;
  $("ag-like").onclick = function(){ agentVerdict("like"); };
  $("ag-dislike").onclick = function(){ agentVerdict("dislike"); };
  $("promote-btn").onclick = promoteProposal;
  $("rb-btn").onclick = rollbackAgent;

  /* devices */
  $("scan-btn").onclick = scanNow;

  /* layers */
  var runs = document.querySelectorAll(".run-btn");
  for (var r = 0; r < runs.length; r++){
    runs[r].onclick = (function(btn){ return function(){ runLayer(btn); }; })(runs[r]);
  }
  /* forge */
  $("forge-form").addEventListener("submit", forgeBuild);
  $("forge-call-form").addEventListener("submit", forgeCall);

  /* v11 planes */
  $("synth-run").onclick = synthRun;
  $("research-form").addEventListener("submit", researchRun);
  $("grow-run").onclick = growRun;

  /* v12: graphs */
  $("graph-load").onclick = graphsLoad;
  $("graph-save").onclick = graphsSave;
  $("graph-reset").onclick = graphsReset;
  $("graph-select").addEventListener("change", graphsLoad);

  /* logs */
  $("logs-refresh").onclick = function(){ loadLogs(true); };
  $("live-tail").addEventListener("change", function(){
    App.liveTail = this.checked;
    renderLogs();
  });

  /* system */
  $("install-btn").onclick = installAsk;
  $("install-cancel").onclick = installCancel;
  $("erase-btn").onclick = installGo;
  $("erase-inp").addEventListener("input", function(){
    $("erase-btn").disabled = (this.value.trim() !== "ERASE");
  });
  $("erase-inp").addEventListener("keydown", function(e){
    if (e.key === "Enter" && this.value.trim() === "ERASE") installGo();
  });
  $("selfbuild-btn").onclick = selfbuildRun;
  $("passwd-btn").onclick = togglePasswdForm;
  $("passwd-form").addEventListener("submit", passwdSubmit);

  /* keep the sparkline crisp */
  window.addEventListener("resize", drawSpark);
}

function init(){
  restoreSession();
  renderAuth();
  buildLogFilters();
  bind();
  setTab("overview");
  openTrace();
  pollAgentd();
  setInterval(pollAgentd, 3000);            /* the only poll in the app */
  loadV11();
  setInterval(loadV11, 8000);               /* the v11 plane cards */
}

/* ================================================================ v11 */
async function loadV11(){
  try {
    var s = await getJson("/api/synth");
    $("synth-status").textContent = "kbuild tree: " + (s.kbuild_tree || "none") +
      "  |  admitted modules: " + (s.admitted || 0) + "/" + (s.max || 8) +
      "  |  job: " + (s.job && s.job.state ? s.job.state : "-");
    if (s.job && s.job.state === "done" && s.job.card) {
      var c = s.job.card;
      $("synth-out").textContent = "verdict=" + c.verdict + "  iterations=" +
        c.iterations + "  module=" + (c.module_path || "(none)") +
        "  sha256=" + String(c.module_sha256 || "").slice(0, 16) + "…";
    }
  } catch (e) { /* quiet */ }
  try {
    var st = await getJson("/api/storage");
    if (st && st.digest) {
      $("storage-out").textContent = "device " + st.device.block + "  digest=" +
        st.digest + "  files=" + st.files.length + "  flags=" + st.flags.length;
    }
  } catch (e) { /* quiet */ }
  try {
    var sp = await getJson("/api/state");
    $("state-out").textContent = sp.mounted
      ? ("state partition ACTIVE on " + sp.device + "  generation " +
         sp.generation + "  last sync " + (sp.last_sync_ago_s || 0) + "s ago")
      : "no state device yet — the OS claims a blank disk automatically, or install to disk";
  } catch (e) { /* quiet */ }
  try {
    var r = await getJson("/api/research");
    var last = (r.last && r.last[0]) || null;
    $("research-out").textContent = "agenda " + (r.agenda || 0) +
      "  |  evidence memories " + (r.memories || 0) +
      (last ? ("\nlast run: " + last.query + "  online=" + last.online +
               "  confidence=" + last.confidence + "  citations=" +
               (last.citations ? last.citations.length : 0)) : "\nno research yet");
  } catch (e) { /* quiet */ }
  try {
    var d = await getJson("/api/desktop");
    $("desktop-out").textContent = (d.running ? "running" : "not running") +
      "  |  session: " + (d.session || "-") + "  |  " + (d.tiles || "");
  } catch (e) { /* quiet */ }
}

async function synthRun(){
  $("synth-out").textContent = "synthesis started — the OS is writing C, " +
    "compiling it against its own kernel tree and loading it…";
  var job = await postJson("/api/synth", {}, "start kernel synthesis");
  if (!job.ok && job.error) { $("synth-out").textContent = "refused: " + job.error; }
}

async function researchRun(e){
  e.preventDefault();
  var topic = $("research-topic").value;
  $("research-out").textContent = "researching " + (topic || "(next agenda topic)") +
    "… the ladder queries real keyless sources";
  var job = await postJson("/api/research", {topic: topic}, "run research");
  if (!job.ok && job.error) { $("research-out").textContent = "error: " + job.error; }
}

async function growRun(){
  $("grow-out").textContent = "fine-tuning the brain on live telemetry " +
    "(holdout-validated — admitted only on improvement)…";
  var job = await postJson("/api/grow", {}, "grow brain");
  if (job && job.card) { $("grow-out").textContent = JSON.stringify(job.card); }
}

/* ================================================================== MONITOR (v12)
   The OS Task Manager: processes (live /proc, two-sample cpu%),
   openrc services, the settle auto-installer card, the guardian
   repairs + precise blockers. 2 s refresh, pausable. */
var Mon = { timer: null, on: false };

function monStop(){
  Mon.on = false;
  if (Mon.timer) { clearInterval(Mon.timer); Mon.timer = null; }
}

function monStart(){
  monStop();
  Mon.on = true;
  monRefresh();
  Mon.timer = setInterval(function(){ if (App.tab === "monitor" && Mon.on) monRefresh(); }, 2000);
}

async function monRefresh(){
  var m;
  try { m = await getJson("/api/monitor"); }
  catch (e) { return; }
  if (!m || App.tab !== "monitor") return;
  /* chips */
  var env = m.env || {};
  var chips = [];
  chips.push(["platform", env.platform + " (" + (env.boot_mode || "?") + ")"]);
  if (env.cpu) chips.push(["cpu", (env.cpu.model || "?") + " x" + (env.cpu.cores || "?")]);
  if (env.ram) chips.push(["ram", env.ram.total_gib + " GiB (" + env.ram.available_gib + " free)"]);
  if (m.load && m.load.loadavg) chips.push(["loadavg", m.load.loadavg.join(" ")]);
  if (m.agentd != null) chips.push(["agentd cycles", m.agentd]);
  var box = $("mon-chips");
  box.textContent = "";
  chips.forEach(function(c){
    var s = document.createElement("span"); s.className = "chip";
    s.textContent = c[0] + ": " + c[1];
    box.appendChild(s);
  });
  /* processes */
  var pb = $("mon-proc-body"); pb.textContent = "";
  (m.processes || []).forEach(function(p){
    var tr = document.createElement("tr");
    [p.pid, p.comm, p.cpu + "%", p.mem_mb, p.state].forEach(function(v){
      var td = document.createElement("td"); td.textContent = v; tr.appendChild(td);
    });
    var td = document.createElement("td");
    var kb = document.createElement("button");
    kb.className = "btn btn-small"; kb.textContent = "end task";
    kb.onclick = function(){ procKill(p.pid, p.comm); };
    td.appendChild(kb); tr.appendChild(td);
    pb.appendChild(tr);
  });
  $("mon-proc-count").textContent = (m.processes || []).length + " shown";
  /* services */
  var sb = $("mon-svc-body"); sb.textContent = "";
  (m.services || []).forEach(function(s){
    var tr = document.createElement("tr");
    [s.component, (s.rc || "") + (s.healthy ? "" : "  (DOWN)")].forEach(function(v){
      var td = document.createElement("td"); td.textContent = v;
      if (v.indexOf("(DOWN)") >= 0) td.style.color = "#e74c3c";
      tr.appendChild(td);
    });
    var td = document.createElement("td");
    ["restart", "stop", "start"].forEach(function(a){
      var b = document.createElement("button");
      b.className = "btn btn-small"; b.textContent = a;
      b.style.marginLeft = "4px";
      b.onclick = function(){ svcAction(s.component, a); };
      td.appendChild(b);
    });
    tr.appendChild(td); sb.appendChild(tr);
  });
  if (!(m.services || []).length){ sb.textContent = ""; var tr = document.createElement("tr");
    var td = document.createElement("td"); td.colSpan = 3; td.className = "placeholder";
    td.textContent = "no supervised services (guardian graph services list)";
    tr.appendChild(td); sb.appendChild(tr); }
  /* settle */
  var se = m.settle || {};
  var seLines = ["state: " + (se.state || "?"), ""];
  if (se.note) seLines.push(se.note);
  if (se.env) seLines.push("environment: " + se.env.platform + " " + se.env.boot_mode);
  if (se.target) seLines.push("target: " + se.target + " (" + se.target_gib + " GiB)");
  if (se.last_error) seLines.push("last error: " + se.last_error);
  (se.blockers || []).forEach(function(b){ seLines.push("blocked — " + b.disk + ": " + b.reason); });
  (se.attempts || []).slice(-3).forEach(function(a){ seLines.push("attempt " + a.disk + " ok=" + a.ok + (a.error ? "  " + String(a.error).slice(0, 90) : "")); });
  $("mon-settle").textContent = seLines.join("\n");
  $("mon-settle").classList.remove("empty");
  /* guardian */
  var g = m.guardian || {};
  var gLines = ["state: " + (g.state || "?") + "   probes " + (g.healthy || 0) + "/" + (g.probes_total || 0) + " healthy",
               "settle: " + (g.settle_state || "?"), ""];
  (m.repairs || []).slice(0, 6).forEach(function(r){
    gLines.push((r.repaired ? "FIXED  " : "FAILED ") + r.component + "  (attempt " + (r.attempt || "?") + ")");
  });
  (m.guardian_blockers || []).forEach(function(b){
    gLines.push("");
    gLines.push("BLOCKED " + b.component + " — " + b.hypothesis);
    gLines.push("  why: " + (b.why_stuck || ""));
    gLines.push("  fix: " + (b.suggestion || ""));
  });
  if (!(m.guardian_blockers || []).length && !(m.repairs || []).length){
    gLines.push("no blockers, no repairs — every generated program is proving itself.");
  }
  $("mon-guardian").textContent = gLines.join("\n");
  $("mon-guardian").classList.remove("empty");
}

async function procKill(pid, comm){
  var out = await postJson("/api/monitor/kill", {pid: pid}, "kill " + pid);
  $("mon-svc-out").textContent = (out.ok ? "SIGTERM sent to " + pid + " (" + comm + ")"
    : "refused: " + (out.error || out.note || "rc " + out.rc));
  monRefresh();
}

async function svcAction(name, action){
  var out = await postJson("/api/monitor/service",
                           {name: name, action: action}, action + " " + name);
  $("mon-svc-out").textContent = action + " " + name + " -> rc " + out.rc +
    (out.out ? "  " + String(out.out).split("\n").pop() : "");
  setTimeout(monRefresh, 1200);
}

/* ================================================================== GRAPHS (v12) */
var Graphs = { current: null };

async function graphsLoadList(){
  var r;
  try { r = await getJson("/api/graphs"); }
  catch (e) { return; }
  var sel = $("graph-select");
  sel.textContent = "";
  (r.graphs || []).forEach(function(g){
    var o = document.createElement("option");
    o.value = g.name;
    o.textContent = g.name + (g.overridden ? " *" : "");
    sel.appendChild(o);
  });
  if (Graphs.current) sel.value = Graphs.current;
  graphsLoad();
}

async function graphsLoad(){
  var name = $("graph-select").value || "settle";
  Graphs.current = name;
  var g = await getJson("/api/graphs/" + name);
  if (g.error) { $("graph-out").textContent = g.error; return; }
  $("graph-editor").value = JSON.stringify(g, null, 2);
  $("graph-out").textContent = "loaded " + name + " — edit the JSON and save; " +
    "the services pick it up on their next cycle";
  var sum = document.createElement("div");
  sum.className = "small muted";
  sum.textContent = (g.description || "") + " — nodes " +
    (g.nodes || []).length + ", edges " + (g.edges || []).length;
  var box = $("graph-summary"); box.textContent = ""; box.appendChild(sum);
  var nb = $("graph-nodes"); nb.textContent = "";
  (g.nodes || []).forEach(function(n){
    var d = document.createElement("div"); d.className = "mono-list-item";
    d.textContent = "• " + n.id + " — " + (n.label || "");
    nb.appendChild(d);
  });
  (g.edges || []).forEach(function(e){
    var d = document.createElement("div"); d.className = "mono-list-item muted";
    d.textContent = "  " + e.from + " -> " + e.to + (e.enabled ? "" : " (disabled)");
    nb.appendChild(d);
  });
}

async function graphsSave(){
  var name = $("graph-select").value;
  var txt = $("graph-editor").value;
  var graph;
  try { graph = JSON.parse(txt); }
  catch (e) { $("graph-out").textContent = "invalid JSON: " + e.message; return; }
  var out = await postJson("/api/graphs/" + name + "/save",
                           {graph: graph}, "save graph " + name);
  if (out.ok) { $("graph-out").textContent = "saved " + name +
    " (history: " + out.history + ") — services hot-reload next cycle"; graphsLoadList(); }
  else { $("graph-out").textContent = "REFUSED: " + (out.error || "validation failed"); }
}

async function graphsReset(){
  var name = $("graph-select").value;
  var out = await postJson("/api/graphs/" + name + "/reset", {}, "reset graph " + name);
  $("graph-out").textContent = out.ok || out.removed_override
    ? "override removed — the code default applies"
    : (out.error || "no override existed");
  graphsLoadList();
}

if (document.readyState === "loading"){
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
