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
        # v4.0 (set by attach()): hardware profile, tensor-buffer engine,
        # parallel reasoning orchestrator, domain synthesizer
        self.hw = None
        self.tuning = {}
        self.tbsm = None
        self.pro = None
        self.synth = None
        # v4.1 (set by attach()): live-thinking bus + web viewer, data pipeline
        self.bus = None
        self.viewer = None
        self.pipe = None
        self.pipe_boot = {}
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
        # ---- v4.0 hardware profiling: the stack tunes itself to THIS machine
        from .v4 import DomainSynthesizer, ParallelReasoningOrchestrator
        from .v4 import TensorBufferEngine as _TBSM
        from .v4.hardware import apply_profile, detect_hardware
        import nlcl.autonomy.research.retriever as _retr_mod
        hw = detect_hardware()
        tuning = apply_profile(hw, _retr_mod)
        say("== autonomy v4.0: hardware profile — device detected, stack "
            "self-tuned:")
        for ln in hw.status_lines():
            say(ln)
        say("== autonomy: fitting the locked-corpus models (train split) ...")
        examples = load_corpus()
        kb = Knowledge(tempfile.mkdtemp(prefix="autonomy_kb_"), modreg.load_modules())
        ev = Evaluator(kb, cwd=None)
        cases = build_context_cases(examples, ev)
        models = fit_models(cases, "train")
        token, _vocab, metrics = fit_token_model(
            cases, rank=tuning["token_rank"], epochs=tuning["refit_epochs"])
        say(f"   operator families fitted on {len(cases)} context cases; "
            f"token model held-out cos={metrics.get('test_cosine')}")
        gate = cls(session, ev, models, token_model=token, out=out)
        # ---- open-world growth: research unknown words on the web and grow
        # the rules through the gate (NLCL_GROWTH_OFFLINE=1 forces the offline
        # seed cache; NLCL_GROWTH_FILE relocates the ledger)
        from .webresearch import RuleGrowth
        gate.growth = RuleGrowth(gate.ctrl, out=out)
        gate.growth.refit = tuning["refit"]
        replayed = gate.growth.boot(examples, metrics)
        if replayed:
            grown_cases = build_context_cases(gate.growth.base_examples, ev)
            gate.ctrl.models = fit_models(grown_cases, "train")
            gate.ctrl.token, _v2, gate.growth.current_metrics = \
                fit_token_model(grown_cases, rank=tuning["token_rank"],
                                 epochs=tuning["refit_epochs"])
            say(f"   growth ledger: {replayed} learned word(s) replayed — "
                f"stack rebuilt with their pairs")
        gate.ctrl.research_hook = gate.growth.hook
        # ---- v4.0: the TBSM (fitted on the corpus), the PRO and the DSE
        gate.hw = hw
        gate.tuning = tuning
        gate.tbsm = _TBSM(window=tuning["buffer_window"],
                          entity_slots=tuning["entity_slots"])
        try:
            gate.tbsm.fit([ex.text for ex in examples
                           if getattr(ex, "valid", True)][:200])
        except Exception:
            pass
        # ---- v4.1: the live-thinking bus (terminal + web subscribe to it)
        from .v4 import ThinkEventBus
        gate.bus = ThinkEventBus()
        gate.pro = ParallelReasoningOrchestrator(gate.growth, gate.tbsm,
                                                 tuning, out=out, bus=gate.bus)
        gate.synth = DomainSynthesizer(gate.growth, tuning, out=out)
        n_synth = gate.synth.boot(gate.growth)
        if n_synth:
            say(f"   synthesized domains replayed: {n_synth} (re-gated on boot)")
        # ---- v4.1: the synthetic data pipeline (locked corpus -> measured
        # pairs -> quality gates -> CV-selected refit; the test split stays
        # untouched until :data run asks for the final scoring)
        from .v4 import DataPipeline
        gate.pipe = DataPipeline(cases, ev, tuning, out=say)
        gate.pipe_boot = dict(gate.growth.current_metrics or metrics)
        if gate.pro.parallel:
            # v4.0 LIVE: every unknown word goes through the parallel
            # thinking branches (the PRO pre-warms the evidence cache, then
            # commits through the same shadow-stack gates); low hardware
            # profiles keep the v3.1 sequential hook.
            gate.ctrl.research_hook = gate._pro_hook
        say(f"   v4.1 LIVE: tensor-buffer engine + "
            f"{gate.pro.status_lines()[0].strip()}")
        say("   v4.1 LIVE: live thinking on the ThinkEventBus — "
            ":thinklive <word> streams it here, :thinkweb serves it to "
            "your browser")
        say("   v4.1 LIVE: synthetic data pipeline attached — :data run "
            "composes, measures, screens and CV-selects before any refit")
        return gate

    def _pro_hook(self, sentence: str, unknown_kinds: list[str]):
        """The controller's research hook, v4.0 edition.

        Same contract as `RuleGrowth.hook`: (grew, lines, words, rewritten).
        The PRO thinks about the FIRST unknown word in parallel branches
        (which also pre-warms the evidence cache for the commit path's rings);
        any remaining unknown words after it fall back to the v3.1 hook.
        """
        words = [w for w in (unknown_kinds or []) if not self.growth._known(w)]
        if not words:
            words = self._first_unknown_list(sentence)
        if not words:
            return False, [], [], None
        report = self.pro.think(words[0], sentence)
        grew, lines = report.grew, list(report.lines)
        rew = report.rewritten
        words_out = list(report.words or [])
        rest = [w for w in words[1:] if w != report.word]
        if rest and not report.grew:
            g2, gl2, w2, rw2 = self.growth.grow(rest, sentence, force=False)
            lines += gl2
            grew = grew or g2
            rew = rew or rw2
            words_out += list(w2 or [])
        return grew, lines, words_out, rew

    def _first_unknown_list(self, text: str) -> list[str]:
        if self.growth is None:
            return []
        try:
            from .webresearch import _unknown_content_words
            return _unknown_content_words(self.growth.ctrl.session, text,
                                          self.growth.modules)[:4]
        except Exception:
            return []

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
                       ":forget", ":research", ":meta", ":sandbox", ":audit",
                       ":sources", ":hw", ":hardware", ":profile", ":buffer",
                       ":think", ":thinklive", ":thinkweb", ":synthesize",
                       ":data"):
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
        if self.growth is not None and not ops:
            # ---- v4.0: the TBSM localizes WHICH buffers went off-pattern and
            # the PRO thinks about the unknown word in PARALLEL branches; the
            # winning branch is committed through the same shadow-stack gates
            # (the branch retrieval pre-warms the evidence cache, so the
            # commit path's rings are cache-fast).  Falls back to the v3.1
            # sequential hook on low hardware profiles or missing parts.
            word = self._first_unknown(text)
            if word and self.pro is not None and self.pro.parallel:
                traj = self.pro.localize(text, set())   # oov localization
                report = self.pro.think(word, text)
                research = list(report.lines)
                if traj is not None and traj.anomaly_buffers:
                    research.insert(0, f"   [tbsm] buffer trajectory: "
                                     f"{traj.length} window(s), anomaly in "
                                     f"buffer {traj.anomaly_buffers[0]} "
                                     f"({', '.join(traj.oov_words[:3])})")
                if report.grew:
                    try:
                        cands = self.session.interpret(text)
                    except Exception:
                        cands = []
                    ops = _state_actions_only(cands[0].ops) if cands else []
            if not ops and not research:
                # ---- v3.1 fallback: sequential open-world growth for a
                # sentence NOTHING parses (the hook falls back to the unknown
                # content words on its own); if the rules grew, the sentence
                # is interpreted again on the rebuilt stack.  When ops DO
                # exist the controller's own research hook below does this
                # exactly once — the two paths must never both run or every
                # unknown word would be researched twice.
                grew, glines, _words, _rew = self.growth.hook(text, [])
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

    def _first_unknown(self, text: str) -> str:
        """The first unknown content word of the sentence (v4.0 entry)."""
        if self.growth is None:
            return ""
        try:
            from .webresearch import _unknown_content_words
            words = _unknown_content_words(self.growth.ctrl.session, text,
                                           self.growth.modules)
            return words[0] if words else ""
        except Exception:
            return ""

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
        # ---- the autonomous research loop (v3.1) commands
        if cmd == ":meta":
            if self.growth is None or self.growth.loop is None:
                return ["  (the research loop is not attached)"]
            return self.growth.loop.status_lines() or ["  (no metacognition yet)"]
        if cmd == ":sources":
            return self._sources_lines()
        if cmd == ":sandbox":
            arg = text.split()[1].lower() if len(text.split()) > 1 else ""
            if arg == "on":
                self.growth.sandbox = True
                return ["  SANDBOX ON: research runs and gates are tested, but "
                        "commits to the live state are blocked"]
            if arg == "off":
                self.growth.sandbox = False
                return ["  SANDBOX OFF: gate-passing growth commits to the live "
                        "state again"]
            return [f"  sandbox is {'ON (commits blocked)' if self.growth.sandbox else 'OFF'}"
                    "  — :sandbox on|off"]
        if cmd == ":audit":
            word = text.split()[1].lower() if len(text.split()) > 1 else None
            return self._audit_lines(word)
        # ---- the v4.0 parallel tensor-buffer architecture commands
        if cmd in (":hw", ":hardware"):
            if self.hw is None:
                return ["  (the hardware profiler is not attached)"]
            return ["  v4.0 hardware profile"
                    + (" (PINNED)" if self.hw.forced else "") + ":"] \
                + self.hw.status_lines()
        if cmd == ":profile":
            arg = text.split()[1].lower() if len(text.split()) > 1 else ""
            if arg not in ("low", "mid", "high", "max"):
                cur = self.hw.tier if self.hw else "?"
                return [f"  current tier: {cur} — usage: :profile low|mid|high|max "
                        "(retunes parallelism, budgets and refit for THIS session)"]
            from .v4.hardware import apply_profile, detect_hardware
            import nlcl.autonomy.research.retriever as retr_mod
            hw = detect_hardware(forced=arg)
            self.tuning = apply_profile(hw, retr_mod)
            self.hw = hw
            if self.pro is not None:
                self.pro.tuning = self.tuning
                self.pro.parallel = self.tuning.get("parallel_branches", True)
                self.pro.max_workers = max(1, int(self.tuning.get("max_workers", 4)))
                self.pro.max_hypotheses = max(1, int(self.tuning.get("max_hypotheses", 3)))
            if self.growth is not None:
                self.growth.refit = self.tuning["refit"]
            return [f"  profile -> {arg.upper()} (applied: research workers="
                    f"{self.tuning['max_workers']}, wall {self.tuning['wall_budget']:.0f}s, "
                    f"token rank {self.tuning['token_rank']}, "
                    f"refit {'on' if self.tuning['refit'] else 'parse-level only'}, "
                    f"parallel branches "
                    f"{'on' if self.tuning['parallel_branches'] else 'off'})"]
        if cmd == ":buffer":
            rest = text.partition(" ")[2].strip()
            if not rest or self.tbsm is None:
                return ["  usage: :buffer <sentence>   (the tensor-buffer "
                        "trajectory: windows, OOV localization, energies)"]
            return self._buffer_lines(rest)
        if cmd == ":think":
            word = text.split()[1] if len(text.split()) > 1 else ""
            if not word or self.pro is None:
                return ["  usage: :think <word>   (parallel reasoning: all POS "
                        "hypotheses researched at once, best branch committed "
                        "through the gates) — :thinklive <word> streams the "
                        "steps here, :thinkweb shows them in your browser"]
            if self.bus is not None:
                self.bus.clear()               # the web page replays THIS run
            report = self.pro.think(word.lower(), "")
            return report.lines
        if cmd == ":thinklive":
            word = text.split()[1] if len(text.split()) > 1 else ""
            if not word or self.pro is None or self.bus is None:
                return ["  usage: :thinklive <word>   (the parallel branches "
                        "spawn, land evidence, prune and commit — streamed "
                        "to this terminal LIVE while they happen)"]
            from .v4.live_think import LiveThinkPrinter
            self.bus.clear()
            printer = LiveThinkPrinter(self.out or print)
            off = self.bus.subscribe(printer)
            try:
                report = self.pro.think(word.lower(), "")
            finally:
                off()
            return ["  [think-live] streaming the parallel pass as it "
                    "happens (same events the :thinkweb page receives):"] \
                + report.lines
        if cmd == ":thinkweb":
            from .v4.live_think import ThinkWebViewer
            arg = text.split()[1].lower() if len(text.split()) > 1 else ""
            if arg == "off":
                if self.viewer is not None and self.viewer.stop():
                    self.viewer = None
                    return ["  [thinkweb] viewer stopped (the session keeps "
                            "running; events are still recorded on the bus)"]
                return ["  [thinkweb] the viewer is not running"]
            if self.viewer is not None and self.viewer.running:
                return [f"  [thinkweb] LIVE at {self.viewer.url()} — open it "
                        "in a browser, then run :think <word> or :thinklive "
                        "<word> here; the branches will appear live "
                        "(stop: :thinkweb off)"]
            port = int(arg) if arg.isdigit() else 8765
            viewer = ThinkWebViewer(self.bus, port=port,
                                    out=self.out or print)
            if viewer.start():
                self.viewer = viewer
                return [f"  [thinkweb] LIVE at {viewer.url()} — open it in a "
                        "browser on this machine, then run :think <word> or "
                        ":thinklive <word> here and watch the parallel "
                        "branches arrive in real time",
                        "  [thinkweb] the page works offline (stdlib SSE); "
                        "stop it with :thinkweb off"]
            return ["  [thinkweb] could not start — try :thinkweb <port> "
                    "with another port"]
        if cmd == ":data":
            arg = text.split()[1].lower() if len(text.split()) > 1 else ""
            if self.pipe is None:
                return ["  [data] the data pipeline is not attached"]
            if arg == "run":
                rep = self.pipe.refit(
                    rank=self.tuning.get("token_rank", 8),
                    epochs=self.tuning.get("refit_epochs", 60),
                    baseline=self.pipe_boot)
                out = list(rep.lines)
                model = getattr(self.pipe, "_model", None)
                if model is not None:
                    # the CV-gated fit (augmented when a recipe validated,
                    # the CV-selected control fit otherwise — seed selection
                    # alone is a real reliability upgrade, and it never
                    # consulted the test split)
                    self.ctrl.token = model
                    if self.growth is not None:
                        self.growth.current_metrics = dict(rep.augmented)
                    if not rep.recipe.startswith("none"):
                        out.append("  [data] the live token model now runs the "
                                   "CV-selected AUGMENTED fit (the detector "
                                   "inside the gate scores with it from this "
                                   "line on)")
                    else:
                        out.append("  [data] the live token model now runs the "
                                   "CV-selected CONTROL fit — seed selection "
                                   "only, zero synthetic pairs used (boot "
                                   f"{(rep.boot or {}).get('test_cosine', '?')} "
                                   f"-> {rep.augmented.get('test_cosine', '?')}"
                                   " held-out cosine)")
                return out
            if self.pipe.report is not None:
                return self.pipe.status_lines()
            return ["  [data] the synthetic data pipeline: the locked corpus "
                    "becomes a factory of MEASURED, quality-screened pairs",
                    "  [data] :data run  (compose -> measure -> screen -> "
                    "CV-select recipe -> refit -> honest before/after)",
                    "  [data] hardware budget: "
                    f"{self.pipe.max_candidates} candidates for this profile, "
                    f"{self.tuning.get('cv_folds', 5)}-fold CV, "
                    f"{self.tuning.get('cv_seeds', 3)} seeds"]
        if cmd == ":synthesize":
            names = [n.lower() for n in text.split()[1:]]
            if not names or self.synth is None:
                return ["  usage: :synthesize <domain> [more domains ...]  "
                        "(research each domain's code, parse the ASTs in "
                        "parallel, gate + register brand-new domain modules; "
                        "several domains run CONCURRENTLY; offline seed "
                        "domains: robotics, audio, blockchain, "
                        "bioinformatics)"]
            if len(names) == 1:
                result = self.synth.synthesize(names[0])
                return result.lines
            results = self.synth.synthesize_many(names)
            out = ["  [synth] parallel batch: " + ", ".join(names)]
            for r in results:
                out += r.lines
            return out
        ov = self.ctrl.live_overview()
        ip = "-" if ov["ipres_attempted"] is None else ov["ipres_attempted"]
        det = "-" if ov["det_mean"] is None else ov["det_mean"]
        return [f"  lines={ov['lines']}  accepted={ov['applied']}  refused={ov['rejected']}"
                f"  neutralized={ov['neutralized']}  no-op={ov['no_op']}",
                f"  Level-3 refusals after weighing the intent cost={ov['refusals']}"
                f"  mean attempted IntentPres={ip}  mean detector={det}",
                f"  world: {ov['entities']} entities   pattern |S|={ov['k']}/{ov['k_max']}"
                f"   Level-2 discoveries={ov['discoveries']}"]

    def _sources_lines(self) -> list[str]:
        """The live L1-L4 source matrix, ordered by learned reliability."""
        if self.growth is None or self.growth.loop is None:
            return ["  (the research loop is not attached)"]
        from nlcl.autonomy.research.retriever import SOURCE_TIERS
        from nlcl.autonomy.research.metacognition import PRIOR_RELIABILITY
        out = ["  source matrix (L1 answers first; within a tier the metacognitive "
                "memory orders by learned reliability)"]
        for tier, names in SOURCE_TIERS.items():
            bucket = "general"
            meta = self.growth.loop.meta
            ordered = meta.order_sources(bucket, names)
            rows = [f"{n}={meta.reliability(bucket, n):.2f}" for n in ordered]
            out.append(f"   {tier}: " + "  ".join(rows))
        prior = ", ".join(f"{s}={v:.2f}" for s, v in
                           sorted(PRIOR_RELIABILITY.items(), key=lambda kv: -kv[1])[:8])
        out.append(f"  tier priors: {prior}")
        return out

    def _buffer_lines(self, sentence: str) -> list[str]:
        """The TBSM read of a sentence: the tensor-buffer trajectory."""
        known = set()
        try:                      # the locked vocabulary the TBSM tests against
            from .webresearch import _locked_vocab
            known = _locked_vocab(self.growth.modules, self.growth.ctrl.session)
        except Exception:
            pass
        # labels introduced by this very sentence ("called scout") are names,
        # not concepts to research — the TBSM must not flag them as OOV
        import re as _re
        toks = _re.findall(r"[A-Za-z][A-Za-z_-]*", sentence.lower())
        for i, t in enumerate(toks[:-1]):
            if t in ("called", "named"):
                known.add(toks[i + 1])
        traj = self.tbsm.analyze(sentence, known)
        out = [f"  tensor-buffer trajectory ({len(traj.buffers)} window(s) of "
                f"{self.tbsm.window} tokens, stride {self.tbsm.stride}):"]
        for b in traj.buffers:
            mark = " <-- ANOMALOUS" if b.anomalous else ""
            toks = " ".join(b.tokens)
            out.append(f"   [{b.index}] {toks:<34} energy={b.energy:.2f}"
                       + (f"  oov={b.oov}" if b.oov else "") + mark)
        if traj.transition_energy:
            out.append(f"  transition energies: {traj.transition_energy}")
        if traj.oov_words:
            out.append(f"  localized unknown words: {', '.join(traj.oov_words)}"
                       "  -> the PRO thinks about these in parallel branches")
        else:
            out.append("  no unknown words localized: every window is in-grammar")
        return out

    def _audit_lines(self, word: str | None) -> list[str]:
        """The audit trail of the research loop (research_log.jsonl)."""
        if self.growth is None or self.growth.loop is None:
            return ["  (the research loop is not attached)"]
        entries = self.growth.loop.audit.entries(word, limit=6 if not word else 6)
        if not entries:
            return ["  no research events logged yet" +
                    (f" for '{word}'" if word else "") +
                    "  — type a sentence with an unknown word, or :lookup <word>"]
        out = [f"  research log (last {len(entries)} event(s))"
                + (f" for '{word}'" if word else "") + ":"]
        for e in reversed(entries):
            bits = [f"attempt {e.get('attempt', '-')}" if "attempt" in e else ""]
            if "grade" in e:
                bits.append(str(e["grade"]))
            if "chosen_pos" in e:
                bits.append(f"pos={e['chosen_pos']}")
            if "outcome" in e:
                bits.append(f"-> {e['outcome']}")
            if "gates" in e and isinstance(e["gates"], dict) and e["gates"]:
                bits.append("g[" + " ".join(f"{k[:2]}:{v}" for k, v in
                                              list(e["gates"].items())[:4]) + "]")
            src = ", ".join(e.get("sources", [])[:3]) or "-"
            out.append(f"   {e.get('ts', '?')}  {e.get('word', '?'):<12} "
                        f"({' '.join(b for b in bits if b)}) [{src}]")
        return out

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
