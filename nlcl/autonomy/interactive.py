"""The live autonomy loop: type NLCL, watch the three levels decide.

    python -m nlcl invariance autonomy --interactive
    python -m nlcl invariance autonomy -i --seed adversarial-world

Every typed sentence runs the exact scripted-scenario pipeline — interpret ->
Level-2 (re)discovery -> Level-1 gate (residual + cosine rule) -> Level-2
escalation -> Level-3 neutralization with its intent-preservation cost —
and the live world only ever changes through ops the gate accepted.

OPEN-WORLD GROWTH is wired in: a sentence with a word the locked rules have
never seen ("create a quadcopter called scout") is researched on the web,
the rules grow through the same invariance gates, and the sentence is
re-interpreted on the rebuilt stack (see nlcl.autonomy.webresearch).

Lines starting with ":" are REPL commands (:help inside).
"""
from __future__ import annotations

import sys

from .benchmark.sequential import SCENARIOS, SequentialController

SEED_BY_NAME = {sc["name"]: sc["seed"] for sc in SCENARIOS}

HELP = """commands:
  :help                 this text
  :state                the live world (entities; * = member of the pattern S)
  :pattern              the current invariant subset S (the Level-2 pattern)
  :metrics              running counters of this session
  :history              the matrix-op history Level 2 rediscovers from
  :growth               words learned from the web (the growth ledger)
  :lookup <word>        research a word NOW and grow the rules through the gate
  :forget <word>        remove a learned word again
  :research on|off      toggle open-world research (default: on)
  :meta                 the metacognitive memory (source reliability, failures)
  :sources              the L1-L4 source matrix with learned reliability
  :sandbox on|off       block live commits: research runs, gates pass, nothing lands
  :audit <word>         the research audit trail (queries, grades, gate verdicts)
  :reset                wipe the world and the pattern (fresh start)
  :seed <scenario>      reset, then inherit that scenario's world
                        (adversarial-world: a python service pre-exists)
  :quit | :q            leave

anything else is an NLCL sentence, e.g.:
  create a game player called hero with health 100
  create a quadcopter called scout   (UNKNOWN word -> the 4-ring research loop:
                                       plan -> retrieve -> distill -> gates;
                                       on failure it re-plans and retries)
  set speed of hero to 20
  create 3 game enemies with health 30
  connect hero to store                    (member <-> non-member: refused)
  create a python service called shop with price 3   (foreign creation: refused)
  delete hero                              (member delete: not repairable)"""


class AutonomyREPL:
    """Interactive driver over the SequentialController (same loop, your lines)."""

    def __init__(self, evaluator, models, token_model=None, seed=None, out=print,
                 examples=None, metrics=None):
        self.ev, self.models, self.token = evaluator, models, token_model
        self.out = out
        self.counter = 0
        self.done = False
        self.seed_label = None
        self.growth = None
        self.ctrl: SequentialController | None = None
        self._examples, self._metrics = examples, metrics
        self._boot(seed)

    # ------------------------------------------------------------------ boot
    def _boot(self, seed) -> None:
        self.ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        self.ctrl.start(list(seed) if seed else [])
        # open-world growth: research unknown words on the web (offline seed
        # cache when NLCL_GROWTH_OFFLINE=1 or no network) and grow the rules
        # through the gate — same hook the scripted open-world scenario uses
        from .webresearch import RuleGrowth
        self.growth = RuleGrowth(self.ctrl, out=self.out)
        if self._examples is not None:
            self.growth.boot(self._examples, self._metrics or {})
        self.ctrl.research_hook = self.growth.hook

    def _names(self, ids) -> list[str]:
        st = self.ctrl.session.state
        return [st.entities[e].name for e in ids if e in st.entities]

    # ------------------------------------------------------------- one input
    def feed(self, line: str) -> None:
        """One input line: a ":command" or an NLCL sentence."""
        line = (line or "").strip()
        if not line or line.startswith("#"):
            return
        if line.startswith(":"):
            self.command(line)
            return
        self.sentence(line)

    def sentence(self, text: str) -> None:
        before = set(self.ctrl.S_ids)
        self.counter += 1
        rows = self.ctrl.handle_line(self.counter, text)
        for ln in self.ctrl.last_growth_lines:
            self.out(ln)
        for r in rows:
            self.out(self._fmt_row(r))
        if rows and rows[0]["decision"] == "no_op" and any(ord(c) > 127 for c in text):
            self.out("      (offline loop: English NLCL only — non-English needs the online agent)")
        joined = [e for e in self.ctrl.S_ids if e not in before]
        if joined:
            names = ", ".join(self._names(self.ctrl.S_ids))
            self.out(f"      pattern grew (+{len(joined)}): {names}")

    def _fmt_row(self, r) -> str:
        head = f"  [{r['step']:>2}] {r['family']:<8}"
        if r["decision"] == "no_op":
            return f"{head}NO-OP    (no NLCL operation was produced)"
        bits = []
        if r["decision"] != "accepted" and r.get("residual") is not None:
            bits.append(f"res={r['residual']:.2f}")
        if r["create_cos"] is not None:
            bits.append(f"cos={r['create_cos']:.2f}")
        if r["intent_pres"] is not None:
            bits.append(f"ipres={r['intent_pres']:.2f}")
        if r["off_pattern"] is not None:
            bits.append(f"det={r['off_pattern']:.2f}")
        tail = ("  " + "  ".join(bits)) if bits else ""
        note = f"   << {r['note']}" if r["note"] else ""
        if r["decision"] == "accepted":
            return f"{head}ACCEPT   |S|={r['k']}{tail}{note}"
        if r["decision"] == "blocked":
            return f"{head}BLOCK    type-level guardrail{tail}{note}"
        if r["path"] == "neutralized":
            return f"{head}NEUTRAL  |S|={r['k']}{tail}{note}  (matrix-level only; live state unchanged)"
        return f"{head}REFUSE   |S|={r['k']}{tail}{note}"

    # --------------------------------------------------------------- commands
    def command(self, line: str) -> None:
        parts = line.split()
        cmd, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else None)
        if cmd in (":help", ":h"):
            self.out(HELP)
        elif cmd == ":state":
            st = self.ctrl.session.state
            ents = sorted(st.entities.values(), key=lambda e: e.id)
            if not ents:
                self.out("   (empty world — type a CREATE sentence, e.g. :help shows some)")
                return
            in_S = set(self.ctrl.S_ids)
            for e in ents:
                parent = (f" -> {st.entities[e.parent].name}"
                          if e.parent in st.entities else "")
                props = ", ".join(f"{k}={v}" for k, v in list(e.props.items())[:4])
                mark = " *" if e.id in in_S else ""
                self.out(f"   {e.name:<14} {e.domain}/{e.kind}{parent}"
                         f"   {props}{mark}".rstrip())
            self.out("   (* = member of the pattern S)"
                     + (f"   focus: {st.entities[st.focus].name}"
                        if st.focus in st.entities else ""))
        elif cmd == ":pattern":
            ov = self.ctrl.live_overview()
            names = ", ".join(ov["pattern"]) or "(none yet)"
            self.out(f"   S (|S|={ov['k']}/{ov['k_max']}): {names}")
            self.out(f"   Level-2 discoveries so far: {ov['discoveries']}")
        elif cmd == ":metrics":
            for ln in self._metrics_lines():
                self.out(ln)
        elif cmd == ":history":
            st = self.ctrl.session.state
            hist = self.ctrl.history[-12:]
            if not hist:
                self.out("   (no matrix ops yet)")
            for h in hist:
                t = ", ".join(self._names(h.target_ids)) or "-"
                c = ", ".join(f"{a}->{b}" for a, b in
                              ((st.entities[x].name, st.entities[y].name)
                               for x, y in h.coupling_ids
                               if x in st.entities and y in st.entities)) or "-"
                self.out(f"   {h.name:<8} targets=[{t}]  coupling=[{c}]"
                         f"  alpha={h.alpha} beta={h.beta}")
        elif cmd == ":reset":
            self.ctrl.start([])
            self.counter = 0
            self.seed_label = None
            self.out("   world wiped — fresh start")
        elif cmd == ":seed":
            if not arg or arg not in SEED_BY_NAME:
                self.out(f"   seed one of: {', '.join(SEED_BY_NAME)}   (or :reset for empty)")
                return
            self.ctrl.start(list(SEED_BY_NAME[arg]))
            self.counter = 0
            self.seed_label = arg
            n = len(self.ctrl.session.state.entities)
            self.out(f"   inherited world from '{arg}': {n} entit"
                     f"{'y' if n == 1 else 'ies'} pre-exist (not part of this cycle)")
        elif cmd in (":quit", ":q"):
            self.done = True
        elif cmd == ":growth":
            words = self.growth.ledger.data["words"]
            if not words:
                self.out("   no words learned yet — type a sentence with a word the")
                self.out("   system has never seen (e.g. 'create a quadcopter called scout')")
                self.out("   or research one explicitly: :lookup quadcopter")
                return
            self.out(f"   {len(words)} word(s) learned from the web, committed through the gate:")
            for w, rec in sorted(words.items()):
                what = (f"{rec['domain']}/{rec['kind']}" if rec.get("domain")
                        else (f"verb -> {rec['verb']}" if rec.get("verb")
                              else f"adjective -> {rec['kind']}"))
                self.out(f"   {w:<14} {what:<28} [{rec['source']}] {rec['committed']}")
            s = self.growth.stats
            self.out(f"   events={s['events']} refits={s['refits']} refusals={s['refusals']}")
        elif cmd == ":lookup":
            if not arg:
                self.out("   usage: :lookup <word>")
                return
            _grew, lines, _w, _r = self.growth.grow([arg.lower()], "", force=True)
            for ln in lines or [f"   '{arg}': nothing to grow (already known, or no source knows it)"]:
                self.out(ln)
        elif cmd == ":forget":
            if not arg:
                self.out("   usage: :forget <word>")
                return
            if self.growth.forget(arg.lower()):
                self.out(f"   forgot '{arg}' — rows and kind removed, ledger updated")
            else:
                self.out(f"   '{arg}' is not in the growth ledger")
        elif cmd == ":research":
            if arg == "off":
                self.ctrl.research_hook = None
                self.out("   open-world research OFF (unknown words fall back to the native flow)")
            else:
                self.ctrl.research_hook = self.growth.hook
                mode = ("offline seed cache" if self.growth.researcher.offline
                        else "web: dictionaryapi.dev -> wiktionary -> wikipedia")
                self.out(f"   open-world research ON ({mode})")
        elif cmd == ":meta":
            for ln in (self.growth.loop.status_lines()
                       if self.growth and self.growth.loop else
                       ["   (the research loop is not attached)"]):
                self.out(ln)
        elif cmd == ":sources":
            for ln in self._sources_lines():
                self.out(ln)
        elif cmd == ":sandbox":
            if arg == "on":
                self.growth.sandbox = True
                self.out("   SANDBOX ON: research runs, gates are tested, but commits "
                         "to the live state are blocked")
            elif arg == "off":
                self.growth.sandbox = False
                self.out("   SANDBOX OFF: gate-passing growth commits again")
            else:
                state = "ON (commits blocked)" if self.growth.sandbox else "OFF"
                self.out(f"   sandbox is {state}  — :sandbox on|off")
        elif cmd == ":audit":
            for ln in self._audit_lines(arg):
                self.out(ln)
        else:
            self.out(f"   unknown command {cmd} — try :help")

    def _sources_lines(self) -> list[str]:
        from .research.retriever import SOURCE_TIERS
        from .research.metacognition import PRIOR_RELIABILITY
        out = ["   source matrix (L1 first; within a tier the metacognitive memory orders)"]
        meta = self.growth.loop.meta
        for tier, names in SOURCE_TIERS.items():
            ordered = meta.order_sources("general", names)
            out.append(f"     {tier}: " + "  ".join(
                f"{n}={meta.reliability('general', n):.2f}" for n in ordered))
        out.append("   tier priors: " + ", ".join(
            f"{s}={v:.2f}" for s, v in
            sorted(PRIOR_RELIABILITY.items(), key=lambda kv: -kv[1])[:8]))
        return out

    def _audit_lines(self, word) -> list[str]:
        entries = self.growth.loop.audit.entries(
            word.lower() if word else None, limit=6)
        if not entries:
            return ["   no research events logged yet" +
                    (f" for '{word}'" if word else "") +
                    "  — type a sentence with an unknown word, or :lookup <word>"]
        out = [f"   research log (last {len(entries)})" +
               (f" for '{word}'" if word else "") + ":"]
        for e in reversed(entries):
            bits = []
            if "attempt" in e:
                bits.append(f"attempt {e['attempt']}")
            if "grade" in e:
                bits.append(str(e["grade"]))
            if "chosen_pos" in e:
                bits.append(f"pos={e['chosen_pos']}")
            if "outcome" in e:
                bits.append(f"-> {e['outcome']}")
            if isinstance(e.get("gates"), dict) and e["gates"]:
                bits.append("g[" + " ".join(f"{k[0]}:{v}" for k, v in
                                              list(e["gates"].items())[:4]) + "]")
            src = ", ".join(e.get("sources", [])[:3]) or "-"
            out.append(f"     {e.get('ts', '?')}  {e.get('word', '?'):<12} "
                       f"({' '.join(bits)}) [{src}]")
        return out

    def _metrics_lines(self) -> list[str]:
        ov = self.ctrl.live_overview()
        ip = "-" if ov["ipres_attempted"] is None else f"{ov['ipres_attempted']}"
        det = "-" if ov["det_mean"] is None else f"{ov['det_mean']}"
        out = [
            f"   lines={ov['lines']}  accepted={ov['applied']}  refused={ov['rejected']}"
            f"  neutralized={ov['neutralized']}  blocked={ov['blocked']}  no-op={ov['no_op']}",
            f"   Level-3 refusals after weighing the intent cost={ov['refusals']}"
            f"  mean attempted IntentPres={ip}  mean detector={det}",
            f"   world: {ov['entities']} entities   pattern |S|={ov['k']}/{ov['k_max']}"
            f"   Level-2 discoveries={ov['discoveries']}",
        ]
        if ov.get("growth_events"):
            out.append(f"   open-world growth: {ov['growth_events']} event(s) — "
                       f"words learned: {', '.join(dict.fromkeys(ov['growth_words'])) or '-'}")
        return out

    # -------------------------------------------------------------- the loop
    def run(self) -> int:
        tty = sys.stdin.isatty()
        self.out("== live autonomy loop: the three levels on YOUR sentences")
        self.out("   plain NLCL is executed through the gate — ':help' lists the commands"
                 + (f"   (inherited world: {self.seed_label})" if self.seed_label else ""))
        self.out("")
        while not self.done:
            if tty:
                try:
                    sys.stdout.write("nlcl> ")
                    sys.stdout.flush()
                except Exception:
                    tty = False
            try:
                line = sys.stdin.readline()
            except KeyboardInterrupt:
                self.out("")
                self.out("   (interrupted — :quit to leave)")
                continue
            if not line:
                break                                   # EOF (Ctrl-D / piped end)
            self.feed(line)
        self.out("")
        self.out("== session end — final counters")
        for ln in self._metrics_lines():
            self.out(ln)
        return 0
