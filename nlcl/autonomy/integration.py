"""The three-level gate INSIDE the main nlcl session.

    python -m nlcl                          # LIVE: the default interactive session
    python -m nlcl --autonomy script.nl     # a script, gated line by line
    python -m nlcl --autonomy -c "create a game player called hero with health 100"

The gate wraps the user's OWN `nlcl.runtime.Session`: every sentence is
interpreted exactly as nlcl always does; ops that change the WORLD STATE
(CREATE/SET/DELETE/CONNECT/... — `ir.STATE_ACTIONS`) must then pass the same
three-level pipeline the benchmark scores (Level-2 discovery -> Level-1
invariance gate with the cosine rule -> escalation -> Level-3 neutralization
with the intent-preservation cost).  Accepted ops apply and print their
NORMAL nlcl effect lines, plus one gate verdict line; refused ops never touch
the state and say why.

OPEN-WORLD GROWTH: when a sentence uses a word the locked rules have never
seen (an unknown kind, an unknown verb/adjective, or a sentence nothing
parses), the gate hands it to `nlcl.autonomy.webresearch`: the system
researches the word on the open web (Free Dictionary API, Wiktionary,
Wikipedia, Datamuse, DuckDuckGo, Wikipedia/Wiktionary search, DuckDuckGo
HTML, Bing — with headword variants and compound windows), grows its own
rules through the invariance gates (anchor replay + held-out bounds), and
re-interprets the sentence on the rebuilt stack.  Try:

    python -m nlcl
    nlcl> create a quadcopter called scout

Everything else — `:` commands, SHOW/BUILD/RUN/UNDO/DEFINE/teach, shell
(file) sentences — falls through to the session's normal handling: the gate
protects the pattern, not the whole terminal.
"""
from __future__ import annotations


class AutonomyGate:
    """A live nlcl Session with the three-level invariance gate in front."""

    def __init__(self, session, evaluator, models, token_model=None, out=None):
        from .benchmark.sequential import SequentialController

        self.session = session
        self.out = out
        self.counter = 0
        self.growth = None                    # set by attach() (open-world)
        self.ctrl = SequentialController(evaluator, models, token_model=token_model)
        self.ctrl.start(session=session)

    # ------------------------------------------------------------------ boot
    @classmethod
    def attach(cls, session, out=None, log=None) -> "AutonomyGate":
        """Fit the locked-corpus stack (train split only) and bind `session`.

        One-time cost: corpus load + operator families + the token tensor
        model (the same ~seconds the autonomy demo pays).
        """
        import tempfile

        from nlcl import modules as modreg
        from nlcl.knowledge import Knowledge
        from nlcl.learn import Evaluator, load_corpus

        from .benchmark.corpus_adapter import build_context_cases, fit_models
        from .core.token_tensor import fit_token_model

        say = log or out or print
        say("== autonomy: fitting the locked-corpus models (train split) ...")
        examples = load_corpus()
        kb = Knowledge(tempfile.mkdtemp(prefix="autonomy_kb_"), modreg.load_modules())
        ev = Evaluator(kb, cwd=None)
        cases = build_context_cases(examples, ev)
        models = fit_models(cases, "train")
        token, _vocab, metrics = fit_token_model(cases, rank=8, epochs=60)
        say(f"   operator families fitted on {len(cases)} context cases; "
            f"token model held-out cos={metrics.get('test_cosine')}")
        gate = cls(session, ev, models, token_model=token, out=out)
        # ---- open-world growth: research unknown words on the web and grow
        # the rules through the gate (NLCL_GROWTH_OFFLINE=1 forces the offline
        # seed cache; NLCL_GROWTH_FILE relocates the ledger)
        from .webresearch import RuleGrowth
        gate.growth = RuleGrowth(gate.ctrl, out=out)
        replayed = gate.growth.boot(examples, metrics)
        if replayed:
            grown_cases = build_context_cases(gate.growth.base_examples, ev)
            gate.ctrl.models = fit_models(grown_cases, "train")
            gate.ctrl.token, _v2, gate.growth.current_metrics = \
                fit_token_model(grown_cases, rank=8, epochs=60)
            say(f"   growth ledger: {replayed} learned word(s) replayed — "
                f"stack rebuilt with their pairs")
        gate.ctrl.research_hook = gate.growth.hook
        return gate

    # ------------------------------------------------------------------ api
    @property
    def active(self) -> bool:
        return True

    def handle(self, line: str) -> list[str]:
        """One input line (sentence or `:` command) -> printable lines.

        Raises EOFError when the session says quit (native `:quit`).
        """
        text = (line or "").strip()
        if not text or text.startswith("#"):
            return []
        # a pending question / confirm from the session: the answer runs
        # through the session's own answer flow (documented ungated path —
        # with the default auto-approve these never trigger in practice)
        if getattr(self.session, "pending", None) or getattr(self.session, "confirm", None):
            return self.session.handle(line)
        # gate's own commands (no collision: nlcl has none of these)
        if text.startswith(":"):
            cmd = text.split()[0].lower()
            if cmd in (":pattern", ":metrics", ":history", ":growth", ":lookup",
                       ":forget", ":research"):
                return self._command(cmd, text)
            return self.session.handle(line)          # native: :state :build :quit ...
        # interpret exactly like nlcl; state-changing ops go through the gate
        try:
            cands = self.session.interpret(text)
        except Exception:
            cands = []
        from .benchmark.corpus_adapter import _state_actions_only
        ops = _state_actions_only(cands[0].ops) if cands else []
        research = []
        if self.growth is not None:
            # ---- open-world growth: unknown kind words, unknown content
            # words (verbs/adjectives/compounds), or a sentence that nothing
            # parses, go to the web researcher first; if the rules grew, the
            # sentence is interpreted again on the rebuilt stack
            from .webresearch import unknown_create_kinds, _unknown_content_words
            unknown = unknown_create_kinds(self.session, ops) if ops else []
            content = _unknown_content_words(self.session, text, self.session.interp.modules) \
                if ops else []
            if not ops or unknown or content:
                grew, glines, _words, _rew = self.growth.hook(text, unknown or content[:4])
                research = list(glines)
                if grew:
                    try:
                        cands = self.session.interpret(text)
                    except Exception:
                        cands = []
                    ops = _state_actions_only(cands[0].ops) if cands else []
        if not ops:
            return research + self.session.handle(line)   # meta / shell / unknown: native
        return research + self._gated(text, ops)

    # ------------------------------------------------------------- internals
    def _gated(self, text: str, ops) -> list[str]:
        before = set(self.ctrl.S_ids)
        self.counter += 1
        rows = self.ctrl.handle_line(self.counter, text)
        out = []
        # the open-world research block of this line (if any)
        out.extend(self.ctrl.last_growth_lines)
        # native effect lines of the ACCEPTED ops (the normal nlcl output)
        for m in self.ctrl.last_messages:
            out.append(f"  {m}" if not str(m).startswith(("  ", "?", "+", "-")) else str(m))
        if self.ctrl.last_question:
            out.append(f"System: {self.ctrl.last_question}")
            out.append("  (autonomy: answer questions on their own line — that "
                       "answer runs through the session, outside the gate)")
        # the verdict lines (one per gated op)
        for r in rows:
            out.append(self._fmt(r))
        joined = [e for e in self.ctrl.S_ids if e not in before]
        if joined:
            out.append(f"  [autonomy] pattern grew (+{len(joined)}): "
                       + ", ".join(self._names(self.ctrl.S_ids)))
        return out

    def _command(self, cmd: str, text: str = "") -> list[str]:
        if cmd == ":pattern":
            ov = self.ctrl.live_overview()
            return [f"  S (|S|={ov['k']}/{ov['k_max']}): "
                    + (", ".join(ov["pattern"]) or "(none yet)"),
                    f"  Level-2 discoveries so far: {ov['discoveries']}"]
        if cmd == ":history":
            st = self.session.state
            hist = self.ctrl.history[-12:]
            if not hist:
                return ["  (no matrix ops yet)"]
            out = []
            for h in hist:
                t = ", ".join(self._names(h.target_ids)) or "-"
                out.append(f"  {h.name:<8} targets=[{t}]  "
                           f"alpha={h.alpha} beta={h.beta}")
            return out
        # ---- open-world growth commands
        if cmd == ":growth":
            if self.growth is None:
                return ["  (open-world growth is not attached)"]
            words = self.growth.ledger.data["words"]
            if not words:
                return ["  no words learned yet — type a sentence with a word the "
                        "system has never seen (e.g. 'create a quadcopter called scout')",
                        "  or research one explicitly: :lookup quadcopter"]
            out = [f"  {len(words)} word(s) learned from the web, committed through the gate:"]
            for w, rec in sorted(words.items()):
                what = (f"{rec['domain']}/{rec['kind']}" if rec.get("domain")
                        else (f"verb -> {rec['verb']}" if rec.get("verb")
                              else f"adjective -> {rec['kind']}"))
                out.append(f"   {w:<14} {what:<28} [{rec['source']}] "
                           f"{rec['committed']}")
            s = self.growth.stats
            out.append(f"  events={s['events']} refits={s['refits']} "
                       f"refusals={s['refusals']}")
            return out
        if cmd == ":lookup":
            word = text.split()[1] if len(text.split()) > 1 else ""
            if not word:
                return ["  usage: :lookup <word>   (research it on the web and "
                        "grow the rules through the gate)"]
            grew, lines, _w, _r = self.growth.grow([word.lower()], "", force=True)
            return lines or [f"  '{word}': nothing to grow (already known, or no "
                             f"source knows it / it maps to no rule)"]
        if cmd == ":forget":
            word = text.split()[1] if len(text.split()) > 1 else ""
            if not word:
                return ["  usage: :forget <word>"]
            if self.growth.forget(word.lower()):
                return [f"  forgot '{word}' — rows and kind removed, ledger updated "
                        f"(the stack reverts on the next boot)"]
            return [f"  '{word}' is not in the growth ledger"]
        if cmd == ":research":
            arg = text.split()[1].lower() if len(text.split()) > 1 else ""
            if arg == "off":
                self.ctrl.research_hook = None
                return ["  open-world research OFF (unknown words fall back to the "
                        "native question flow)"]
            if arg in ("on", ""):
                self.ctrl.research_hook = self.growth.hook
                mode = "offline seed cache" if self.growth.researcher.offline \
                    else "web: dictionaryapi -> wiktionary -> wikipedia -> datamuse -> search"
                return [f"  open-world research ON ({mode})"]
            return ["  usage: :research on|off"]
        ov = self.ctrl.live_overview()
        ip = "-" if ov["ipres_attempted"] is None else ov["ipres_attempted"]
        det = "-" if ov["det_mean"] is None else ov["det_mean"]
        return [f"  lines={ov['lines']}  accepted={ov['applied']}  refused={ov['rejected']}"
                f"  neutralized={ov['neutralized']}  no-op={ov['no_op']}",
                f"  Level-3 refusals after weighing the intent cost={ov['refusals']}"
                f"  mean attempted IntentPres={ip}  mean detector={det}",
                f"  world: {ov['entities']} entities   pattern |S|={ov['k']}/{ov['k_max']}"
                f"   Level-2 discoveries={ov['discoveries']}"]

    def _names(self, ids) -> list[str]:
        st = self.session.state
        return [st.entities[e].name for e in ids if e in st.entities]

    def _fmt(self, r) -> str:
        if r["decision"] == "no_op":
            return "  [autonomy] NO-OP    (no state-changing op was produced)"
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
        note = f"  << {r['note']}" if r["note"] else ""
        if r["decision"] == "accepted":
            return f"  [autonomy] ACCEPT   |S|={r['k']}{tail}{note}"
        if r["decision"] == "blocked":
            return f"  [autonomy] BLOCK    type-level guardrail{tail}{note}"
        if r["path"] == "neutralized":
            return (f"  [autonomy] NEUTRAL  |S|={r['k']}{tail}{note}"
                    "  (matrix-level only; live state unchanged)")
        return f"  [autonomy] REFUSE   |S|={r['k']}{tail}{note}"
