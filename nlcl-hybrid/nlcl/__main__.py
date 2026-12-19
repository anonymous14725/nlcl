"""AgenticOS — the NLCL hybrid AgentOS entry point (v3.1, architecture v9.0).

    AgenticOS                        # interactive REPL (profile mid)
    AgenticOS install                # create the owner account (username+password)
    AgenticOS boot                   # POST + login + autonomous cycle
    AgenticOS web [--port 8765]      # the Glass Box Workbench (HTTP+SSE)
    AgenticOS parse FILE.nl          # parse a file of NL commands
    AgenticOS train                  # replay the failure ledger as guards
    AgenticOS benchmark               # silent-error benchmark report
    AgenticOS self-test               # fast cross-plane self check

    AgenticOS brain [--tokens N]      # L2: stream the sparse MoE brain
    AgenticOS device [--mode M]       # L3: synthesize USB drivers (HIL)
    AgenticOS tensor [--task T]       # L4: the tensor mind swarm
    AgenticOS sim [--expr E]          # L5: physics + symbolic math
    AgenticOS will                    # L6: autonomous pip + oversight
    AgenticOS kernel                   # L1: the unfireable safety kernel
    AgenticOS glass                   # L7: the Glass Box dump
    AgenticOS v9                      # run every layer end to end

(Any of these also runs as `python -m nlcl <cmd>`; after `pip install .`
the console scripts `AgenticOS` and `agenticos` are on PATH.)

Inside the session (blueprint §8):
    :hw               hardware profile
    :think lidar      parallel reasoning trace
    :evolve-live      live evolution trace
    :debug list       list active debuggers
    :forge <sentence> build a new tool from one English sentence
                      (through the vault, the 8 gates and the canary)
    :call <tool> <text>   call a forged tool (its own OS process)
    :agent            the Blueprint Agent: it picks the goal, plans,
                      executes through the same gates, shows what it did,
                      and waits for your like / dislike (the 9th gate)
                      :agent run [sentence] | :agent like|dislike [why]
    :brain            stream tokens through the MoE core (L2)
    :device           synthesize a USB driver, end to end (L3)
    :tensor           spawn the coordinated agent swarm (L4)
    :sim <expr>       physics + symbolic math (L5)
    :will             autonomous pip + self-correction (L6)
    :kernel           the safety kernel card + policy matrix (L1)
    :glass            the Glass Box dump (L7)
    :quit
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path


def _make_profile_path(profile: str, home: Path) -> Path:
    from .boot.config_loader import write_default_configs
    home.mkdir(parents=True, exist_ok=True)
    paths = {p.stem: p for p in write_default_configs(home / "profiles")}
    return paths.get(profile, paths["mid"])


def _login_or_install(home: Path = Path(".nlcl")):
    """First boot installs the owner; later boots require the login.

    Returns (username, password) on success — boot() re-verifies them inside
    its own fail-closed gate, so the login exists exactly once, audited.
    """
    from .boot.installer import ensure_installed
    from .security.accounts import AccountError
    store = ensure_installed(home)
    if store is None:
        print("no account installed and no terminal to install one —")
        print("run: python -m nlcl install")
        return None
    import getpass
    tries = 3
    while tries:
        try:
            user = input("login: username: ").strip().lower()
            pw = getpass.getpass("login: password: ")
            store.verify(user, pw)          # lockout logic applies here too
            return user, pw
        except AccountError as e:
            tries -= 1
            print(f"  ✗ {e}" + ("" if tries else " — refusing to boot"))
    return None


def cmd_install(args) -> int:
    from .boot.installer import install
    home = Path(args.home)
    install(home, interactive=True)
    return 0


def cmd_boot(args) -> int:
    home = Path(tempfile.gettempdir()) / "nlcl-session"
    cfg_path = _make_profile_path(args.profile, home)

    # login gate: the OS asks who is booting it (fail-closed)
    creds = _login_or_install(Path(".nlcl"))
    if creds is None:
        return 1
    username, password = creds

    from .boot.bootloader import boot
    result = boot(cfg_path, require_auth=True, username=username,
                  password=password, start_live=True)
    for ln in result.post_lines:
        print(ln)
    print(f"boot ok={result.ok} backend={result.backend} "
          f"user={username} reason={result.safe_mode_reason}")
    if result.tools is not None:
        oc = result.tools["outcome"]
        print(f"tool plane: {len(oc['registered'])} registered, "
              f"{len(oc['skipped'])} skipped (environment-aware)")
    if not result.ok:
        return 1

    # L1 fail-closed: no live Safety Kernel, no autonomous will (A.6.6)
    from .governance import SafetyKernel, model_check
    sk = result.safety_kernel or SafetyKernel()
    if (sk.proc is None or sk.proc.poll() is not None) and not sk.start():
        print("safety kernel: could not boot — refusing the autonomous "
              "cycle (fail-closed, A.6.6)")
        return 1
    d, r = sk.request("agent", "boot self-check", "fs.sandbox", "A")
    print(f"safety kernel: {sk.card()['state']} "
          f"(signing={sk.card()['ipc_protocol']['message_signing']}, "
          f"self-check={d})")
    if d != "ALLOW":
        print(f"  self-check refused: {r} — refusing the autonomous cycle")
        return 1
    mc = model_check()
    print(f"model check: {'PASS' if mc['ok'] else 'FAIL'} "
          f"({mc['states_explored']} states, "
          f"invariants: {', '.join(mc['invariants_verified'])})")
    if not mc["ok"]:
        sk.shutdown()
        return 1

    # v10: THE AUTONOMOUS LOOP IS CONTINUOUS (audit fix: the old code ran
    # autonomous_loop(max_cycles=1) and exited — there was no daemon at
    # all).  AgentDaemon runs the real cycles: brain scoring, self-heal,
    # hotplug, periodic full governance evolution, housekeeping — until
    # the user stops it (Ctrl-C) or --cycles N elapses (0 = forever).
    from .agentd import AgentDaemon
    daemon = AgentDaemon(mode="foreground")
    daemon.start()
    print("\nagentd: autonomous loop RUNNING (continuous). Ctrl-C to stop.")
    from .governance.meta_testing import byzantine_quorum_test, honest_quorum_test
    print("quorum:", "byzantine blocked" if byzantine_quorum_test()["ok"]
          else "FAILED", "|", honest_quorum_test()["why"])
    try:
        import threading
        stop = threading.Event()
        import signal as _signal
        _signal.signal(_signal.SIGINT, lambda *_: stop.set())
        _signal.signal(_signal.SIGTERM, lambda *_: stop.set())
        n = 0
        while not stop.is_set() and daemon._thread.is_alive():
            stop.wait(1.0)
            n = daemon.state.cycles
            if args.cycles and n >= args.cycles:
                break
    finally:
        daemon.stop("boot-exit")
        sk.shutdown()
    print(f"autonomous cycles completed: {daemon.state.cycles}")
    return 0


def cmd_web(args) -> int:
    from .boot.web_boot import web_boot
    return web_boot(port=args.port, profile=args.profile,
                    require_auth=not args.no_auth, host=args.host)


# ------------------------------------------------------------- v10 commands
def cmd_daemon(args) -> int:
    """The openrc service entry: the always-on autonomous daemon."""
    from .agentd import run_daemon
    return run_daemon(with_evolution=not args.no_evolution)


def cmd_status(_args) -> int:
    """One Glass Box frame (agentd status + recent logs)."""
    from .tui import print_once
    print_once()
    return 0


def cmd_top(_args) -> int:
    """The live Glass Box console (refreshes until Ctrl-C)."""
    from .tui import top
    top()
    return 0


def cmd_install_disk(args) -> int:
    from .installer_disk import main as _main
    return _main([args.disk] + (["--yes"] if args.yes else []))


def cmd_rebuild(_args) -> int:
    from .selfbuild import rebuild
    card = rebuild()
    print(json.dumps(card, indent=2, default=str))
    return 0 if card.get("ok") else 1


# ------------------------------------------------------------ v12 planes
def cmd_env(_args) -> int:
    """The live environment card — VMware / VirtualBox / QEMU / bare."""
    from .envdetect import detect, lines
    for ln in lines(detect()):
        print(ln)
    return 0


def cmd_settle(args) -> int:
    from . import settle
    if args.action == "run":
        return settle.run_supervisor()
    if args.action == "kick":
        print(json.dumps(settle.kick(), indent=2))
        return 0
    for ln in settle.lines():
        print(ln)
    return 0


def cmd_guardian(args) -> int:
    from . import guardian
    if args.action == "service":
        return guardian.run_supervisor()
    if args.action == "scan":
        card = guardian.scan_once()
        print(json.dumps(card, indent=2, default=str))
        return 0
    if args.action == "blockers":
        bl = guardian.blockers()
        if not bl:
            print("no blockers — every supervised component is healthy")
            return 0
        for b in bl:
            print(f"BLOCKED {b['component']} ({b.get('kind')})")
            print(f"  symptom   {json.dumps(b.get('symptom', {}))[:160]}")
            print(f"  attempts  {len(b.get('attempts', []))} — last: "
                  f"{(b.get('attempts') or [{}])[-1].get('out', '')[:120]}")
            print(f"  hypothesis {b.get('hypothesis', '')}")
            print(f"  why stuck {b.get('why_stuck', '')}")
            print(f"  evidence  {len(b.get('evidence', []))} log lines")
            print()
        return 1
    for ln in guardian.lines():
        print(ln)
    return 0


def cmd_graphs(args) -> int:
    from . import graphs
    if args.action == "list":
        for g in graphs.list_graphs():
            mark = "* user override" if g["overridden"] else "  code default"
            print(f"{g['name']:10} {mark}  nodes={g['nodes']} "
                  f"edges={g['edges']}")
            print(f"           {g['description']}")
            print(f"           thresholds: {', '.join(g['threshold_keys'])}")
        print("\nedit: nlcl graphs edit <name> '<json>' (merged over the "
              "default) — or the Graphs tab in the web workbench")
        return 0
    if not args.name:
        print("which graph? " + ", ".join(g["name"] for g in
                                        graphs.list_graphs()))
        return 1
    if args.action == "path":
        print(graphs.path_of(args.name))
        return 0
    if args.action == "show":
        print(json.dumps(graphs.load(args.name), indent=2))
        return 0
    if args.action == "edit":
        if not args.value:
            print("edit needs a JSON object, e.g.: nlcl graphs edit settle "
                  "'{\"thresholds\": {\"min_disk_gib\": 16}}'")
            return 1
        try:
            graph = json.loads(args.value)
        except ValueError as e:
            print(f"invalid JSON: {e}")
            return 1
        try:
            card = graphs.save(args.name, graph, actor="cli")
        except graphs.GraphError as e:
            print(f"REFUSED: {e}")
            return 1
        print(json.dumps({k: card[k] for k in ("ok", "graph", "path",
                                              "history")}, indent=2))
        return 0
    return 1


def cmd_pretrain(args) -> int:
    from . import pretrain
    if args.action == "service":
        return pretrain.service()
    if args.action == "run":
        card = pretrain.run()
        print(json.dumps(card, indent=2, default=str))
        return 0 if card.get("ok") else 1
    for ln in pretrain.lines():
        print(ln)
    return 0


def cmd_verify(args) -> int:
    """The neural verification layer (v16 doctrine in the core).

    status      the full layer card (live three-question assessment +
                self-monitor + critic + provenance + trust)
    assess      ONE live assessment of the current input
    certify     the Ising-style robustness certificate at the live input
    provenance  the anchor-chain tail + chain re-verification
    trust       measured-boot report (--pin to pin after install)
    """
    from . import verification
    a = getattr(args, "action", "status")
    if a == "status":
        print(json.dumps(verification.status(), indent=2, default=str))
        return 0
    if a == "assess":
        card = verification.assess()
        keep = {"ts", "score", "gate", "action", "three_questions",
                "lr_scale", "safety_critic", "ising", "error"}
        print(json.dumps({k: v for k, v in card.items() if k in keep},
                         indent=2, default=str))
        return 0 if card.get("action", "").startswith("proceed") else 1
    if a == "certify":
        card = verification.certify(
            epsilon=getattr(args, "epsilon", None))
        print(json.dumps(card, indent=2, default=str))
        return 0 if card.get("certified") else 1
    if a == "provenance":
        from .verification import provenance as _prov
        card = {"chain": _prov.verify(),
                "tail": _prov.tail(int(getattr(args, "n", 8) or 8))}
        print(json.dumps(card, indent=2, default=str))
        return 0 if card["chain"]["ok"] else 1
    if a == "trust":
        from .verification import trust as _trust
        if getattr(args, "pin", False):
            card = _trust.measure(pin=True)
        else:
            card = _trust.status()
        print(json.dumps(card, indent=2, default=str))
        v = card.get("verify", card)
        return 0 if v.get("ok", True) else 1
    return 1


# ----------------------------------------------------------- v11 planes
def cmd_synth(args) -> int:
    """Real kernel-module synthesis, executed in this running OS."""
    from .brain.telemetry_moe import brain
    b = brain()
    from .synth.kernelsynth import KernelSynthesizer
    ks = KernelSynthesizer(brain=b)
    card = ks.synthesize(spec=args.spec, force=args.force,
                         telemetry=b.snapshot_telemetry())
    for ln in card.lines():
        print(ln)
    return 0 if card.verdict in ("admitted", "repaired_and_admitted") else 1


def cmd_research(args) -> int:
    """The real research ladder: online sources, citations, memory."""
    from .research import ResearchPlane
    rp = ResearchPlane()
    topic = " ".join(args.query).strip() or rp.pop_agenda_topic()
    if not topic:
        print("no topic given and the agenda is empty "
              "(/var/lib/nlcl/research/agenda.txt)")
        return 1
    card = rp.research(topic)
    for ln in card.lines():
        print(ln)
    return 0


def cmd_recall(args) -> int:
    from .research import ResearchPlane
    rp = ResearchPlane()
    q = " ".join(args.query).strip()
    hits = rp.recall(q) if q else []
    print(f"offline recall: {len(hits)} hit(s) from "
          f"{len(rp.mem)} indexed evidence memories")
    for h in hits[:8]:
        item = h["item"]
        print(f"  [{h['score']:.3f}] {item['kind']}: "
              f"{item['text'][:100]}")
        if item.get("meta", {}).get("url"):
            print(f"          {item['meta']['url']}")
    return 0


def cmd_storage(_args) -> int:
    from .storage import scan_all
    profiles = scan_all()
    if not profiles:
        print("no writable block devices to inspect")
        return 1
    for p in profiles:
        print(f"storage {p['device']['block']}: digest={p['digest']} "
              f"files={len(p['files'])} flags={len(p['flags'])}")
        for part in p["layout"]:
            print(f"  {part['device']} {part['fstype']} "
                  f"label='{part['label']}' {part['size_bytes'] // 1048576} MiB")
        for f in p["files"][:5]:
            print(f"    {f['size']:>10}  {f['path']}")
    return 0


def cmd_state(args) -> int:
    from . import persist
    if args.action == "mount":
        plane = persist.StatePlane()
        ok = plane.mount()
        print("mounted" if ok else "no state device available")
        return 0 if ok else 1
    if args.action == "restore":
        wait = getattr(args, "wait", 0) or 0
        print(json.dumps(persist.boot_restore(wait_s=wait), indent=2))
        return 0
    if args.action == "sync":
        print(json.dumps(persist.flush(), indent=2))
        return 0
    plane = persist.StatePlane()
    if not plane.mounted and not plane.mount():
        print("state: no device (live writes stay in RAM; attach a blank "
              "disk or install to disk for persistence)")
        return 0
    print(json.dumps(plane.status(), indent=2))
    return 0


def cmd_grow(_args) -> int:
    from .brain.telemetry_moe import grow
    card = grow()
    print(json.dumps(card, indent=2))
    return 0 if card.get("ok") else 1


def cmd_desktop(args) -> int:
    from .desktop import DesktopSynthesizer
    ds = DesktopSynthesizer()
    if args.action == "status":
        print(json.dumps(ds.status(), indent=2))
        return 0
    card = ds.boot_desktop()
    print(json.dumps(card, indent=2, default=str))
    return 0 if card.get("ok") else 1


def cmd_desktop_service(_args) -> int:
    """The tty1 supervisor body: generate -> run -> verify, forever.
    A session that cannot prove itself (no framebuffer, dead heartbeat)
    exits and the supervisor loops — the console never locks up."""
    import time
    from .desktop import DesktopSynthesizer
    from .fbui import available
    if not available():
        print("[desktop-service] no framebuffer: sleeping (getty owns tty1)")
        while True:
            time.sleep(3600)
    ds = DesktopSynthesizer()
    n = 0
    while True:
        n += 1
        try:
            card = ds.boot_desktop()
            print(f"[desktop-service] session {n}: ok={card.get('ok')} "
                  f"heartbeat={card.get('heartbeat')}", flush=True)
        except Exception as e:                              # noqa: BLE001
            print(f"[desktop-service] generation failed: {e}", flush=True)
        if not card.get("ok"):
            time.sleep(20)             # cool down before regenerating
        while card.get("ok") and ds.proc and ds.proc.poll() is None:
            time.sleep(5)              # supervise the running session
        ds.stop_session()
        time.sleep(2)


def cmd_logs(args) -> int:
    from .logs import tail_all
    for rec in tail_all(args.n):
        print(f"{rec.get('ts', '')} [{rec.get('subsystem', '?')}] "
              f"{rec.get('level', 'info'):5} {rec.get('event', '')} "
              f"{json.dumps(rec.get('data', {}), default=str)[:args.width]}")
    return 0


def cmd_profile(_args) -> int:
    """Build and print the REAL hardware profile (HDS, v10 L3)."""
    from .hds import build_profile
    prof = build_profile(Path("/var/lib/nlcl"))
    print("\n".join(prof.lines()))
    return 0


def cmd_devices(_args) -> int:
    """The REAL USB scan (sysfs + optional pyusb) — the audit's flash-drive
    test now sees the device and says what it is."""
    from .device import scan_report, backend_report
    rep = scan_report()
    print(f"backend: {rep['backend']} "
          f"(pyusb io: {'yes' if rep['pyusb'] else 'no'})")
    for d in rep["devices"]:
        print(f"  {d['vid']}:{d['pid']}  {d['product'][:36]:36} "
              f"[{d['manufacturer'][:24]}] "
              f"{','.join(i.get('class', '?') for i in d['interfaces'])}")
    if not rep["devices"]:
        print("  (no USB devices attached)")
    return 0


def cmd_parse(args) -> int:
    from .language_path import SentencePipeline
    p = SentencePipeline(Path(".nlcl"))
    for ln in Path(args.file).read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.strip().startswith("#"):
            continue
        print(f"> {ln}")
        for out in p.process(ln):
            print(out)
    return 0


def cmd_train() -> int:
    from .language_path import SentencePipeline
    from .evolution import SelfTrainer
    p = SentencePipeline(Path(".nlcl"))
    rep = SelfTrainer(p, p.ledger).train()
    print(f"guards: {rep.guards_total} | still refused: {rep.still_refused} | regressions: {len(rep.regressions)}")
    for r in rep.regressions[:5]:
        print("  regression:", r["text"][:60])
    return 0 if rep.ok else 1


def cmd_benchmark() -> int:
    from .language_path import SentencePipeline
    from .evolution import silent_error_benchmark as bench
    p = SentencePipeline(None)
    rep = bench.run(p)
    for s in bench.stats(rep):
        print(s)
    for c in rep.cases:
        if c.verdict == "silent":
            print(f"  SILENT: {c.sentence}  [{c.family}]")
    return 0


def cmd_self_test() -> int:
    from .governance.meta_testing import gate_tables, byzantine_quorum_test, honest_quorum_test
    from .kernel._rust import backend
    ok = True
    t = gate_tables()
    print(f"gates exhaustive tables: {'OK' if t['ok'] else t['failures']}")
    ok &= t["ok"]
    print(f"byzantine quorum blocked: {byzantine_quorum_test()['ok']}")
    ok &= byzantine_quorum_test()["ok"]
    print(f"honest quorum: {honest_quorum_test()['ok']}")
    ok &= honest_quorum_test()["ok"]
    print(f"backend: {backend()}")
    return 0 if ok else 1


# --------------------------------------------------------------------- v9.0
def _v9(home: Path | None = None):
    """Lazily build (and cache) the seven-layer facade for this process."""
    global _V9_CACHE
    import atexit
    from .v9 import build_v9
    if _V9_CACHE is None:
        _V9_CACHE = build_v9(home or Path(".nlcl-v9"))
        atexit.register(_v9_shutdown)
    return _V9_CACHE


_V9_CACHE = None


def _v9_shutdown():
    global _V9_CACHE
    if _V9_CACHE is not None and _V9_CACHE._kernel is not None:
        _V9_CACHE._kernel.shutdown()
    _V9_CACHE = None


def cmd_brain(args) -> int:
    rep = _v9().brain(tokens=args.tokens)
    print("\n".join(rep.lines()))
    base = _v9()._brain[0].resident_baseline(150)
    m = rep.latency_metrics
    print(f"resident-baseline p99={base:.2f} ms -> streamed p99={m['p99_ms']} ms "
          f"(ratio {m['p99_ms'] / max(base, 0.001):.2f}x, budget <= 2x)")
    return 0


def cmd_device(args) -> int:
    cards = _v9().device(mode=args.mode)
    for card in cards:
        print("\n".join(card.lines()))
        print()
    return 0 if all(c.verdict == "admitted" for c in cards) else 1


def cmd_tensor(args) -> int:
    rep = _v9().tensor(task=args.task)
    print("\n".join(rep.lines()))
    return 0


def cmd_sim(args) -> int:
    thermal, vib, res = _v9().sim(expr=args.expr)
    print("\n".join(thermal.lines()))
    print("\n".join(vib.lines()))
    print("\n".join(res.lines()))
    return 0


def cmd_will() -> int:
    pip_rep, ov = _v9().will()
    print("\n".join(pip_rep.lines()))
    print()
    print("\n".join(ov.lines()))
    return 0


def cmd_kernel() -> int:
    k, mc = _v9().kernel()
    card = k.card()
    print(f"kernel: state={card['state']} signing="
          f"{card['ipc_protocol']['message_signing']} "
          f"decisions={card['decisions_so_far']}")
    print(f"model check: {'PASS' if mc['ok'] else 'FAIL'} "
          f"states={mc['states_explored']} "
          f"invariants={','.join(mc['invariants_verified'])} "
          f"tla={mc['tla2_tools']}")
    # the honest policy demo (v3.1): the pipe is channel-bound, so the
    # agent asks AS the agent — and impersonating the kernel is refused
    for principal, action, cap, risk, res, want in [
        ("agent", "run in sandbox", "fs.sandbox", "A", {}, "ALLOW"),
        ("agent", "change owner", "identity", "C", {}, "DENY"),
        ("agent", "replay packet", "usb", "B", {"confirmed": False}, "DENY"),
        ("agent", "replay packet", "usb", "B", {"confirmed": True}, "ALLOW"),
        ("kernel", "write config", "fs.write", "A", {"bytes": 100}, "DENY"),
    ]:
        d, r = k.request(principal, action, cap, risk, res)
        mark = "OK " if d == want else "FAIL"
        print(f"  {mark} {principal:10} {action:14} -> {d}")
        if d != want:
            return 1
    return 0 if mc["ok"] else 1


def cmd_glass() -> int:
    print("\n".join(_v9().render()))
    return 0


def cmd_v9(args) -> int:
    print(f"AgenticOS v3.1 (architecture v9.0) — running all seven layers:")
    rc = 0
    print("\n[L2 brain]")
    rc |= cmd_brain(args)
    print("\n[L3 device]")
    rc |= cmd_device(args)
    print("\n[L4 tensor]")
    rep = _v9().tensor(args.task)
    print("\n".join(rep.lines()[:2]))
    print("\n[L5 simmath]")
    thermal, vib, res = _v9().sim(expr=args.expr)
    print("  " + thermal.lines()[0])
    print("  " + res.lines()[0])
    print("\n[L6 will]")
    pip_rep, ov = _v9().will()
    print(f"  pip: numpy -> {pip_rep.status}")
    print(f"  oversight: {'corrected itself' if ov.final_outcome_match else 'quarantined'} "
          f"in {ov.iterations} iteration(s): {ov.correction}")
    print("\n[L1 kernel]")
    rc |= cmd_kernel()
    print("\n[L7 glass box]")
    print("\n".join(_v9().render()))
    return rc


def repl(profile: str) -> int:
    from .language_path import SentencePipeline
    from .debug import (TraceBusWrapper, DebugOrchestrator, AuditChainDebugger,
                         KernelComponentDebugger, ConsensusDebugger,
                         PerformanceRegressionDebugger, ModelDriftDetector)
    from .kernel._rust import backend
    from .hardware import probe_hardware, tier_for
    from .kernel.tools import build_tool_plane
    from .live.environment import LiveEnvironment
    from .live.trace import TraceHub
    import os as _os
    home = Path(_os.environ.get("NLCL_HOME", ".nlcl"))
    p = SentencePipeline(home, tier=profile)
    bus = TraceBusWrapper()
    debuggers = {n: cls() for n, cls in [
        ("audit", AuditChainDebugger), ("kernel", KernelComponentDebugger),
        ("consensus", ConsensusDebugger), ("perf", PerformanceRegressionDebugger),
        ("drift", ModelDriftDetector)]}
    orch = DebugOrchestrator(bus, debuggers)

    # v2.0 — the Body (tool plane) and the Self (live environment)
    hw = probe_hardware()
    hub = TraceHub()
    plane = build_tool_plane(hardware_profile=hw, modules=p.modules,
                             state=p.state, home=home,
                             audit_sink=lambda e: hub.emit(
                                 "tools", e.get("type", "event"), e),
                             trace_sink=hub.sink("tools"),
                             principal="kernel")
    p.attach_tools(plane, hub)
    try:
        live = LiveEnvironment(home, p.state,
                               capability_checker=plane["capabilities"].vault_checker(),
                               audit_sink=lambda e: hub.emit(
                                   "vault", e.get("type", "event"), e),
                               hub=hub)
    except Exception as e:                                  # noqa: BLE001
        live = None
        print(f"  (live environment unavailable: {e})")

    print(f"NLCL hybrid AgentOS v10.0 (backend={backend()}, profile={profile}, "
          f"tier={tier_for(hw)}).")
    oc = plane["outcome"]
    print(f"body: {len(oc['registered'])} tools registered, "
          f"{len(oc['skipped'])} skipped (environment-aware)")
    print("commands: :status :hw :devices :tools :vault :forge <sentence> "
          ":call <tool> <text> :agent :think <t> :evolve-live :debug list "
          ":brain :device :tensor :will :kernel :glass :quit")
    forge = None
    agent = None
    while True:
        try:
            line = input("nlcl> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == ":quit":
            break
        if line == ":status":
            # the one-shot Glass Box frame over the live daemon state file
            from .tui import print_once
            print_once()
            continue
        if line == ":devices":
            cmd_devices(None)
            continue
        if line == ":hw":
            import platform
            print(f"  python {platform.python_version()} | backend={backend()} | tier={p.tier}")
            for ln in hw.post_lines():
                print("  " + ln)
            print(f"  entities={len(p.state.entities)} links={len(p.state.links)} "
                  f"learned={len(p.vocab.learned)} modules={len(p.modules)}")
            continue
        if line == ":tools":
            for t in plane["registry"].list():
                print(f"  {t['name']:<12} cap={t['capability']:<14} "
                      f"effects={','.join(t['side_effects'])}")
            continue
        if line == ":vault" and live is not None:
            st = live.status()
            print(f"  vault files: {len(st['vault'])}, agents: {len(st['agents'])}, "
                  f"pending swaps: {len(st['pending'])}")
            for f in st["vault"]:
                print(f"    {f['path']}  [{f['status']}/{f['swap']}]")
            for ev in live.tick():
                print("  swap:", ev)
            continue
        if line.startswith(":forge"):
            from .live.forge import ToolForge
            rest = line[len(":forge"):].strip()
            if not rest:
                print("  the forge builds a NEW tool from ONE English sentence;")
                print("  it writes the vault, faces the same 8 gates + canary:")
                for ln in ToolForge.blueprint_lines():
                    print("    " + ln)
                print('  usage: :forge build a tool that counts words in a text')
                print('  append " now" to close the canary window immediately:')
                print('  :forge build a tool called shouter that shouts text now')
                continue
            if live is None:
                print("  (live environment unavailable — cannot forge)")
                continue
            window = None
            if rest.lower().endswith(" now"):
                rest = rest[:-4].strip()
                window = 0.3
            if forge is None:
                from .governance import GovernanceService
                forge = ToolForge.from_environment(
                    live, registry=plane["registry"],
                    capabilities=plane["capabilities"],
                    governance=GovernanceService())
            try:
                report = forge.forge(rest, window_s=window)
            except Exception as e:                              # noqa: BLE001
                print(f"  forge error: {e}")
                continue
            for ln in report.lines():
                print(ln)
            continue
        if line.startswith(":call"):
            parts = line.split(maxsplit=2)
            if forge is None or len(parts) < 2:
                print("  usage: :call forge.<tool> <text>  (after :forge)")
                continue
            name = parts[1]
            if name.startswith("forge."):
                name = name[len("forge."):]
            text = parts[2] if len(parts) > 2 else ""
            try:
                out = forge.call_tool(name, text, principal="user:admin")
                print("  " + json.dumps(out, ensure_ascii=False, default=str))
            except Exception as e:                              # noqa: BLE001
                print(f"  ✗ {e}")
            continue
        if line.startswith(":agent"):
            from .live.agent import BlueprintAgent
            from .live.forge import ToolForge
            if live is None:
                print("  (live environment unavailable — the agent cannot work)")
                continue
            rest = line[len(":agent"):].strip()
            if forge is None:
                from .governance import GovernanceService
                forge = ToolForge.from_environment(
                    live, registry=plane["registry"],
                    capabilities=plane["capabilities"],
                    governance=GovernanceService())
            if agent is None:
                agent = BlueprintAgent(
                    forge, state=p.state, live=live, home=home,
                    audit_sink=lambda e: hub.emit(
                        "agent", e.get("type", "event"), e))
            if rest.startswith("run"):
                goal = rest[len("run"):].strip() or None
                print("  agent: working... (gates run live; watch the trace)")
                try:
                    rep = agent.run(goal, window_s=0.3)
                except Exception as e:                              # noqa: BLE001
                    print(f"  agent error: {e}")
                    continue
                for ln in rep.lines:
                    print(ln)
                continue
            if rest.startswith("like") or rest.startswith("dislike"):
                verdict = "like" if rest.startswith("like") else "dislike"
                feedback = rest[len(verdict):].strip()
                out = agent.approve(verdict, feedback)
                if not out.get("ok"):
                    print(f"  ✗ {out.get('error')}")
                    continue
                for ln in (agent.current.lines if agent.current else []):
                    if ln.startswith("  human:") or ln.startswith("  rolled") \
                            or ln.startswith("  learned:") or ln.startswith("  note:"):
                        print(ln)
                continue
            # plain ':agent' -> status: memory + what it would do next
            st_ = agent.status()
            print(f"  agent memory: {st_['verdicts']} verdict(s), "
                  f"families: {st_['families'] or '{}'}")
            if st_["current"]:
                cur = st_["current"]
                print(f"  current: {cur['report_id']} [{cur['state']}] "
                      f"goal: {cur['goal'].get('sentence', '')}")
                if cur["state"] == "awaiting_approval":
                    print("  awaiting you: :agent like [why]  |  "
                          ":agent dislike [why]")
            print("  candidates (top 5, best first):")
            for g in st_["candidates"][:5]:
                print(f"    [{g['confidence']:<4}] {g['sentence']}")
                print(f"           why: {g['why']}")
            print("  let it work:  :agent run      (it decides alone)")
            print("  pin a goal:   :agent run build a tool that counts words")
            continue
        if line.startswith(":think"):
            topic = line[len(":think"):].strip() or "the current state"
            print(f"  [think] parallel x3 branches on '{topic}':")
            print("    1. rule core: deterministic offline parse (the sole authority)")
            print("    2. confidence gate: weight vs threshold -> route")
            print("    3. gated LLM: proposes; symbolic core decides")
            for out in p.process(topic):
                print("  " + out)
            continue
        if line == ":evolve-live":
            from .evolution.evolution_trace_viewer import EvolutionTraceViewer
            v = EvolutionTraceViewer()
            v.record("cycle", {"detail": "goal -> risk -> swarm -> sandbox -> gates -> quorum -> splice"})
            for ln in v.render():
                print(ln)
            continue
        if line == ":debug list":
            print("  active UDA debuggers:")
            for n, d in debuggers.items():
                print(f"    {n}: {type(d).__name__} (layers: {', '.join(d.layers)})")
            continue
        # ---- architecture v9.0: the seven layers --------------------------
        if line == ":brain":
            v9f = _v9(home)
            rep = v9f.brain(tokens=200)
            for ln in rep.lines():
                print("  " + ln)
            continue
        if line == ":device":
            v9f = _v9(home)
            for card in v9f.device():
                for ln in card.lines():
                    print("  " + ln)
                print()
            continue
        if line == ":tensor":
            v9f = _v9(home)
            rep = v9f.tensor()
            print("  " + "\n  ".join(rep.lines()))
            continue
        if line.startswith(":sim"):
            v9f = _v9(home)
            rest = line[len(":sim"):].strip()
            thermal, vib, res = v9f.sim(expr=rest or "(x+1)*(x-2)")
            print("  " + thermal.lines()[0])
            print("  " + vib.lines()[0])
            print("  " + res.lines()[0])
            continue
        if line == ":will":
            v9f = _v9(home)
            pip_rep, ov = v9f.will()
            print("  " + "\n  ".join(pip_rep.lines()))
            print("  " + "\n  ".join(ov.lines()))
            continue
        if line == ":kernel":
            v9f = _v9(home)
            k, mc = v9f.kernel()
            card = k.card()
            print(f"  state={card['state']} signing="
                  f"{card['ipc_protocol']['message_signing']} "
                  f"decisions={card['decisions_so_far']}")
            print(f"  model check: {'PASS' if mc['ok'] else 'FAIL'} "
                  f"({mc['states_explored']} states, "
                  f"{','.join(mc['invariants_verified'])})")
            continue
        if line == ":glass":
            v9f = _v9(home)
            print("  " + "\n  ".join(v9f.render()))
            continue
        for out in p.process(line):
            print(out)
    if live is not None:
        live.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="AgenticOS",
        description="AgenticOS — the NLCL hybrid AgentOS v12.0 "
                    "(architecture v9/v12; autonomous daemon, self-heal, "
                    "hotplug, installer, self-build; v12: auto-settle "
                    "install, guardian supervision, editable autonomy "
                    "graphs, pre-trained brain, environment detection)")
    ap.add_argument("--profile", default="mid", choices=["low", "mid", "high", "max"])
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("parse"); sp.add_argument("file")
    sub.add_parser("train")
    sub.add_parser("benchmark")
    sub.add_parser("self-test")
    sub.add_parser("repl")
    sp = sub.add_parser("install"); sp.add_argument("--home", default=".nlcl")
    sp = sub.add_parser("web")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--host", default="127.0.0.1",
                    help="bind address (0.0.0.0 for the VM port-forward)")
    sp.add_argument("--no-auth", action="store_true")
    sp = sub.add_parser("boot"); sp.add_argument("--cycles", type=int, default=0,
                    help="0 = run the autonomous loop continuously "
                         "(default; Ctrl-C stops)")
    # ---- v10: the OS-level commands -------------------------------------
    sp = sub.add_parser("daemon")
    sp.add_argument("--no-evolution", action="store_true",
                    help="skip the periodic full governance runs")
    sub.add_parser("status")
    sub.add_parser("top")
    sp = sub.add_parser("install-disk")
    sp.add_argument("disk")
    sp.add_argument("--yes", action="store_true")
    sub.add_parser("rebuild")
    sp = sub.add_parser("logs")
    sp.add_argument("--n", type=int, default=50)
    sp.add_argument("--width", type=int, default=120)
    sub.add_parser("profile")
    sub.add_parser("devices")
    # ---- v11: the limitation-removal planes -----------------------------
    sp = sub.add_parser("synth", help="synthesize a REAL kernel module "
                                      "in the running OS")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--spec", default="telemetry sensor")
    sp = sub.add_parser("research", help="run the real web-research ladder "
                                         "on a topic")
    sp.add_argument("query", nargs="*")
    sp = sub.add_parser("recall", help="offline associative recall")
    sp.add_argument("query", nargs="*")
    sp = sub.add_parser("storage", help="inspect every attached block device")
    sp = sub.add_parser("state", help="persistent-state plane")
    sp.add_argument("action", nargs="?", default="status",
                    choices=["status", "sync", "restore", "mount"])
    sp.add_argument("--wait", type=int, default=0,
                    help="seconds to wait for the state device to appear "
                         "(the boot service uses this: USB enumeration "
                         "can lose the race with the service start)")
    sub.add_parser("grow", help="grow the brain in-OS on live telemetry")
    sp = sub.add_parser("desktop", help="the generated graphical console")
    sp.add_argument("action", nargs="?", default="regenerate",
                    choices=["regenerate", "status", "service"])
    # ---- v12: the autonomy planes ---------------------------------------
    sub.add_parser("env", help="WHERE am I? the live environment card "
                                 "(VMware/VirtualBox/QEMU/bare metal)")
    sp = sub.add_parser("settle", help="the auto-installer: install the OS "
                                        "onto a blank disk, autonomously")
    sp.add_argument("action", nargs="?", default="status",
                    choices=["status", "run", "kick"])
    sp = sub.add_parser("guardian", help="supervise every generated "
                                           "program + service; fix or "
                                           "explain precisely")
    sp.add_argument("action", nargs="?", default="status",
                    choices=["status", "scan", "blockers", "service"])
    sp = sub.add_parser("graphs", help="view and edit the autonomy graphs "
                                         "(the Graphs tab is the web UI)")
    sp.add_argument("action", nargs="?", default="list",
                    choices=["list", "show", "path", "edit"])
    sp.add_argument("name", nargs="?", default=None)
    sp.add_argument("value", nargs="?", default=None,
                    help="edit: a JSON object merged over the default")
    sp = sub.add_parser("pretrain", help="the brain pre-training plane "
                                           "(curriculum + live refresh)")
    sp.add_argument("action", nargs="?", default="status",
                    choices=["status", "run", "service"])
    # ---- v16: the neural verification layer in the core ----------------
    sp = sub.add_parser("verify", help="the neural verification layer: "
                                        "is the input in-distribution? "
                                        "how sensitive? is the decision "
                                        "safe?")
    sp.add_argument("action", nargs="?", default="status",
                    choices=["status", "assess", "certify",
                             "provenance", "trust"])
    sp.add_argument("--epsilon", type=float, default=None,
                    help="certify: the l_inf perturbation bound")
    sp.add_argument("--n", type=int, default=8,
                    help="provenance: how many tail events")
    sp.add_argument("--pin", action="store_true",
                    help="trust: pin the measured-boot manifest")
    # ---- the seven layers of architecture v9.0 --------------------------
    sp = sub.add_parser("brain"); sp.add_argument("--tokens", type=int, default=400)
    sp = sub.add_parser("device")
    sp.add_argument("--mode", default="both",
                    choices=["PLAINTEXT", "ENCRYPTED", "both"])
    sp = sub.add_parser("tensor")
    sp.add_argument("--task", default="understand the new sensor and build "
                                      "the python module that reads it")
    sp = sub.add_parser("sim")
    sp.add_argument("--expr", default="(x+1)*(x-2)")
    sub.add_parser("will")
    sub.add_parser("kernel")
    sub.add_parser("glass")
    sp = sub.add_parser("v9")
    sp.add_argument("--tokens", type=int, default=300)
    sp.add_argument("--task", default="understand the new sensor and build "
                                      "the python module that reads it")
    sp.add_argument("--expr", default="(x+1)*(x-2)")
    sp.add_argument("--mode", default="both",
                    choices=["PLAINTEXT", "ENCRYPTED", "both"])
    args = ap.parse_args(argv)
    if args.cmd == "boot":
        return cmd_boot(args)
    if args.cmd == "install":
        return cmd_install(args)
    if args.cmd == "web":
        return cmd_web(args)
    if args.cmd == "daemon":
        return cmd_daemon(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "top":
        return cmd_top(args)
    if args.cmd == "install-disk":
        return cmd_install_disk(args)
    if args.cmd == "rebuild":
        return cmd_rebuild(args)
    if args.cmd == "synth":
        return cmd_synth(args)
    if args.cmd == "research":
        return cmd_research(args)
    if args.cmd == "recall":
        return cmd_recall(args)
    if args.cmd == "storage":
        return cmd_storage(args)
    if args.cmd == "state":
        return cmd_state(args)
    if args.cmd == "grow":
        return cmd_grow(args)
    if args.cmd == "desktop":
        if args.action == "service":
            return cmd_desktop_service(args)
        return cmd_desktop(args)
    # ---- v12 autonomy planes
    if args.cmd == "env":
        return cmd_env(args)
    if args.cmd == "settle":
        return cmd_settle(args)
    if args.cmd == "guardian":
        return cmd_guardian(args)
    if args.cmd == "graphs":
        return cmd_graphs(args)
    if args.cmd == "pretrain":
        return cmd_pretrain(args)
    # ---- v16: the neural verification layer
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "logs":
        return cmd_logs(args)
    if args.cmd == "profile":
        return cmd_profile(args)
    if args.cmd == "devices":
        return cmd_devices(args)
    if args.cmd == "parse":
        return cmd_parse(args)
    if args.cmd == "train":
        return cmd_train()
    if args.cmd == "benchmark":
        return cmd_benchmark()
    if args.cmd == "self-test":
        return cmd_self_test()
    if args.cmd == "brain":
        return cmd_brain(args)
    if args.cmd == "device":
        return cmd_device(args)
    if args.cmd == "tensor":
        return cmd_tensor(args)
    if args.cmd == "sim":
        return cmd_sim(args)
    if args.cmd == "will":
        return cmd_will()
    if args.cmd == "kernel":
        return cmd_kernel()
    if args.cmd == "glass":
        return cmd_glass()
    if args.cmd == "v9":
        return cmd_v9(args)
    return repl(args.profile)


if __name__ == "__main__":
    sys.exit(main())
