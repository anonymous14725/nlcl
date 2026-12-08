"""The three-level gate INSIDE the main nlcl session.

    python -m nlcl --autonomy                 # REPL, every state op gated
    python -m nlcl --autonomy script.nl       # a script, gated line by line
    python -m nlcl --autonomy -c "create a game player called hero with health 100"

The gate wraps the user's OWN `nlcl.runtime.Session`: every sentence is
interpreted exactly as nlcl always does; ops that change the WORLD STATE
(CREATE/SET/DELETE/CONNECT/... — `ir.STATE_ACTIONS`) must then pass the same
three-level pipeline the benchmark scores (Level-2 discovery -> Level-1
invariance gate with the cosine rule -> escalation -> Level-3 neutralization
with the intent-preservation cost).  Accepted ops apply and print their
NORMAL nlcl effect lines, plus one gate verdict line; refused ops never touch
the state and say why.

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
        return cls(session, ev, models, token_model=token, out=out)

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
        # gate's own commands (no collision: nlcl has no :pattern/:metrics/:history)
        if text.startswith(":"):
            cmd = text.split()[0].lower()
            if cmd in (":pattern", ":metrics", ":history"):
                return self._command(cmd)
            return self.session.handle(line)          # native: :state :build :quit ...
        # interpret exactly like nlcl; state-changing ops go through the gate
        try:
            cands = self.session.interpret(text)
        except Exception:
            cands = []
        from .benchmark.corpus_adapter import _state_actions_only
        ops = _state_actions_only(cands[0].ops) if cands else []
        if not ops:
            return self.session.handle(line)          # meta / shell / unknown: native
        return self._gated(text, ops)

    # ------------------------------------------------------------- internals
    def _gated(self, text: str, ops) -> list[str]:
        before = set(self.ctrl.S_ids)
        self.counter += 1
        rows = self.ctrl.handle_line(self.counter, text)
        out = []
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

    def _command(self, cmd: str) -> list[str]:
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
