"""pipeline — the sentence pipeline of the hybrid language path.

  sentence
    → semantic gate (classify / rule core / rescue / finalize — v5.3, vendored)
    → Confidence Gate ── RULE_CONFIDENT → weights → execute via the applier
          │ (doubt: no ops / errors / unknown words / weight below the tier
          │  threshold)
          ▼ LLM_REQUIRED
    → LLM Intent Translator (schema + vocabulary lock, temperature 0, seed 42)
    → LAG1 determinism → symbolic validation → ONE bounded repair → LAG2
    → typed refusal? → honest refusal (nothing changed)
    → LAG3 semantic safety (a question may only become QUERY ops)
    → LAG4 shadow execution on a clone of the live state
    → execute through the SAME applier as the rule core
    → distillation proposal queued (gated admission via `admit()`)
    → every refusal lands in the failure ledger (self-training evidence)

Everything here is offline-deterministic unless an LLM backend is explicitly
attached (``backend=``), and the v5.3 ``mock`` backend exists for tests.
"""
from __future__ import annotations

import json
from pathlib import Path

from .core import hybrid as _hyb
from .core.ir import Op, SystemState
from .core.llm import make_backend, autodetect
from .core.tokens import Vocabulary
from .core.weights import rule_features, score, decision, EXECUTE_AT, ASK_BELOW
from .core.parser import RuleParser
from .applier import Interpreter
from .semantic_gate import SemanticGate, SentenceClass
from .failure_ledger import FailureLedger


class SentencePipeline:
    """The live NLCL session of the hybrid AgentOS language path."""

    def __init__(self, home: Path | str | None = None, tier: str = "mid",
                 backend=None, modules: dict | None = None,
                 trace: bool = False, auto_distill: bool = False,
                 llm_enabled: bool = False):
        self.home = Path(home) if home else None
        self.state = SystemState("project")
        self.modules = modules if modules is not None else self._default_modules()
        self.vocab = Vocabulary()
        self.vocab.register_domains(self.modules)
        self.parser = RuleParser(self.vocab, self.modules)
        self.gate = SemanticGate(self.parser, self.modules)
        self.interp = Interpreter(self.state, self.modules)
        self.ledger = FailureLedger(self.home)
        self.metrics = _hyb.HybridMetrics(self.home)
        self.distiller = _hyb.DistillationEngine(self.home)
        self.tier = tier
        self.trace = trace
        self.auto_distill = auto_distill
        # LLM backend: explicitly attached; offline rule core is the default
        self.llm_enabled = llm_enabled
        self.backend = backend
        self.llm_history: list[dict] = []
        self._llm_verify = False
        self.last_gate_trace: list[str] = []
        self._kb = None

    # --------------------------------------------------------------- modules
    @staticmethod
    def _default_modules() -> dict:
        try:
            from .core.modules import load_modules
            return load_modules()
        except Exception:                                          # noqa: BLE001
            return {}

    # --------------------------------------------------------------- frontend
    def attach_tools(self, tool_plane: dict | None, hub=None):
        """Give the language path its Body: RUN/BUILD/FIX become real.

        Without a tool plane (legacy tests, offline REPL) the meta actions keep
        their honest 'reported, not executed' behaviour; with one, every meta
        op resolves to real tools through the gated dispatcher.
        """
        self.tools = tool_plane
        self.hub = hub
        if tool_plane is not None:
            disp = tool_plane["dispatcher"]
            if self.modules and disp.principal == "kernel":
                pass                    # principal set by build_tool_plane
            tool_plane["capabilities"].grant(
                disp.principal, "vault.write", "boot")
            tool_plane["capabilities"].grant(
                disp.principal, "vault.create", "boot")

    def _emit(self, kind: str, payload: dict):
        if getattr(self, "hub", None) is not None:
            self.hub.emit("language", kind, payload)

    def process(self, text: str) -> list[str]:
        out: list[str] = []
        d = self.gate.parse(text, self.state)
        pr = d.parse_result
        if self.trace and pr is not None:
            out.append(f"  [think] class={d.classification.value} ops={len(d.operations)}")
        if d.classification == SentenceClass.QUESTION:
            if d.query_answered_read_only:
                out += self._execute(d.operations, text)
                return out
            self.ledger.record(text, "unanswerable question", routing="RULE_CONFIDENT")
            return out + ["? " + d.refusals[0]]

        if d.classification in (SentenceClass.NEGATED, SentenceClass.HYPOTHETICAL):
            self.ledger.record(text, d.refusals[0], routing="RULE_CONFIDENT")
            return out + [f"? {d.refusals[0]}"]

        # ---- confidence routing
        feats = rule_features(pr, text, self.state) if pr is not None else {}
        weight = score(feats) if feats else 0.0
        route = _hyb.confidence_gate.decide(pr, weight, EXECUTE_AT,
                                            hardware_tier=self.tier,
                                            mode="hybrid" if self.backend else "rules")
        self.metrics.bump("sentences")
        if self.trace:
            out.append(f"  [think] weight {weight:.2f} -> {route.route} ({route.reason})")

        if route.route == _hyb.confidence_gate.LLM_REQUIRED and self.backend is not None \
                and self.llm_enabled:
            self.metrics.bump("routed")
            res = self._via_llm(text, rule_result=pr, route=route, weight=weight)
            if res is not None:
                return out + res

        if not d.operations or (pr is not None and pr.errors):
            msg = "; ".join(d.refusals) if d.refusals else "I could not understand that."
            self.ledger.record(text, msg, routing=route.route)
            out.append(f"? {msg}")
            if pr is not None and pr.unknown:
                out.append(f"  unknown words: {', '.join(dict.fromkeys(pr.unknown))}")
            if self.backend is None:
                out.append("  tip: teach a word with ':teach <word> <TOKEN>', "
                           "or attach a free LLM backend (':backend status').")
                if route.route == "LLM_REQUIRED":
                    self.metrics.bump("offline_refusals")
                    out.append(f"  [hybrid] rule-core doubt ({route.reason}); no translator attached,"
                               " so nothing was guessed.")
            return out

        out += [f"  note: {n}" for n in d.notes]
        d_exec = decision(weight, EXECUTE_AT, ASK_BELOW)
        if d_exec == "ask":
            out.append(f"  (weight {weight:.2f} is below the ask threshold: understood as "
                       + "; ".join(str(o) for o in d.operations) + "; nothing executed)")
            return out
        out += self._execute(d.operations, text)
        return out

    # --------------------------------------------------------------- execution
    def _execute(self, ops: list[Op], text: str) -> list[str]:
        out: list[str] = []
        if self.trace:
            out.append("  IR: " + "; ".join(str(o) for o in ops))
        res = self.interp.apply_all(ops)
        if res.changed:
            self.state.history.append(text)
        out += [f"  {m}" for m in res.messages]
        out += self._meta(res.meta)
        return out

    def _meta(self, ops: list[Op]) -> list[str]:
        out: list[str] = []
        tools = getattr(self, "tools", None)
        for op in ops:
            if op.action == "QUERY":
                out += [f"  {m}" for m in self.interp.apply(op).messages]
            elif tools is not None and op.action in ("RUN", "BUILD", "FIX",
                                                     "SHELL", "TEST"):
                self._emit("meta_dispatch", {"op": str(op)})
                disp = tools["dispatcher"]
                out += disp.dispatch_ir(op, state=self.state,
                                        on_line=lambda ln: self._emit(
                                            "tool_stream", {"line": ln}))
            elif tools is not None and op.action == "UNDO":
                did = self.state.undo()
                out.append("  undone" if did else "  nothing to undo")
            elif tools is not None and op.action == "SHOW":
                st = self.state
                ents = ", ".join(e.name for e in
                                 list(st.entities.values())[:20]) or "nothing yet"
                out.append(f"  state: {len(st.entities)} entities ({ents}); "
                           f"{len(st.links)} links")
            else:
                out.append(f"  note: {op.action} is a runtime meta action; the lean applier"
                            f" reports it without executing")
        return out

    # --------------------------------------------------------------- gated LLM path
    def _via_llm(self, text: str, rule_result=None, route=None, weight: float = 0.0):
        out: list[str] = []
        lock = _hyb.VocabularyLock(self.modules, self.state)
        translator = _hyb.LLMTranslator(self.backend, lock)
        tr = translator.translate(text, history=list(self.llm_history))
        if tr.error:
            self.metrics.bump("offline_refusals")
            out.append(f"  (LLM unavailable: {tr.error[:160]}; using offline parser)")
            if rule_result is not None and rule_result.ops:
                return out + self._execute(rule_result.ops, text)
            msg = "; ".join(rule_result.errors) if rule_result is not None and rule_result.errors \
                else "I could not understand that."
            return out + [f"? {msg}"]

        self.last_gate_trace = []
        # LAG1 determinism
        ok1, why1 = _hyb.lag1_determinism(tr, translator, verify=self._llm_verify)
        self.last_gate_trace.append(f"LAG1 determinism: {'PASS' if ok1 else 'FAIL'} - {why1}")
        if not ok1:
            self.metrics.bump("non_deterministic")
            self.metrics.gate_refused("LAG1")
            self.ledger.record(text, f"llm path refused: {why1}", routing="LLM_REQUIRED",
                               llm={"sha": tr.sha, "raw": tr.raw[:300]})
            return out + ["? refused: the translator is non-deterministic (same input, different IR);",
                          "  nothing was changed, nothing was distilled"]

        # LAG2 schema validity (+ one bounded repair)
        rep = _hyb.validate(tr, lock, self.state)
        if not rep.ok and not rep.is_refusal:
            self.metrics.bump("repairs")
            tr2 = translator.repair(text, tr, rep.diagnostics())
            rep2 = _hyb.validate(tr2, lock, self.state)
            tr, rep = tr2, rep2
            if rep.ok:
                out.append("  (llm repaired its IR after the validation diagnostics)")
        ok2, why2 = _hyb.lag2_schema(rep)
        self.last_gate_trace.append(f"LAG2 schema: {'PASS' if ok2 else 'FAIL'} - {why2}")
        if not ok2:
            self.metrics.bump("irreparable")
            self.metrics.gate_refused("LAG2")
            self.ledger.record(text, f"llm path refused: {why2}", routing="LLM_REQUIRED",
                               llm={"sha": tr.sha, "raw": tr.raw[:300], "errors": rep.errors[:4]})
            out += ["? refused: the translation is irreparable (one repair attempt was made);",
                    "  nothing was changed. Diagnostics:"]
            out += [f"    [{e['step']}] {e['error']}" for e in rep.errors[:4]]
            return out

        self.metrics.bump("translated")

        # typed refusal
        if rep.is_refusal:
            r = rep.refusal or {}
            if r.get("type") in ("negated_command", "hypothetical"):
                self.metrics.bump("refusals")
                self.ledger.record(text, f"llm refusal: {r.get('type')}", routing="LLM_REQUIRED", llm=tr)
                return out + [f"? refused: {r.get('type')} - nothing was changed"]
            reason = str(r.get("reason") or "unsupported").strip()
            self.metrics.bump("refusals")
            self.ledger.record(text, f"llm refusal: {reason}", routing="LLM_REQUIRED",
                               llm={"sha": tr.sha, "refusal": r})
            return out + [f"? {reason} (the translator cannot express this with the live vocabulary);"
                          " nothing was changed"]

        # clarifying question
        if tr.question and not rep.ops:
            return out + [f"System: {tr.question}"]

        # LAG3 semantic safety
        ok3, why3 = _hyb.lag3_semantic(text, rep.ops, None)
        self.last_gate_trace.append(f"LAG3 semantic: {'PASS' if ok3 else 'FAIL'} - {why3}")
        if not ok3:
            self.metrics.gate_refused("LAG3")
            self.ledger.record(text, f"llm path refused: {why3}", routing="LLM_REQUIRED",
                               llm={"sha": tr.sha, "raw": tr.raw[:300]})
            return out + [f"? refused: {why3}; nothing was changed"]

        # LAG4 shadow execution
        ok4, why4 = _hyb.lag4_compatibility(rep.ops, self.state)
        self.last_gate_trace.append(f"LAG4 compatibility: {'PASS' if ok4 else 'FAIL'} - {why4}")
        if not ok4:
            self.metrics.gate_refused("LAG4")
            self.ledger.record(text, f"llm path refused: {why4}", routing="LLM_REQUIRED",
                               llm={"sha": tr.sha, "raw": tr.raw[:300]})
            return out + [f"? refused: {why4}; nothing was changed"]

        # execute through the same applier as the rule core
        self.llm_history += [{"role": "user", "content": text},
                              {"role": "assistant", "content": json.dumps(
                                  {"ops": [o.to_dict() for o in rep.ops]}, ensure_ascii=False)}]
        self.llm_history = self.llm_history[-8:]
        if self.trace:
            out.append(f"  [llm:{self.backend.name}] " + "; ".join(str(o) for o in rep.ops))
        res = self._execute(rep.ops, text)
        out += res

        # distillation proposal (gated admission)
        executed = not any(str(ln).startswith("?") for ln in res)
        if executed and rep.ops:
            prop = self.distiller.propose(text, rep.ops,
                                          {"LAG1": ok1, "LAG2": ok2, "LAG3": ok3, "LAG4": ok4})
            if prop:
                self.metrics.bump("distilled")
                if self.auto_distill:
                    ok, msg = self.distiller.admit(prop, self)
                    out.append(f"  (distillation {prop['id']}: {'auto-' if ok else ''}{msg})")
                else:
                    out.append(f"  (distillation queued: {prop['id']} - ':distill list' to inspect,"
                               f" ':distill admit {prop['id']}' to learn it as an offline rule)")
            self.metrics.bump("executed")
        return out

    # --------------------------------------------------------------- session state
    @property
    def rules(self):
        """The pipeline exposes its parser as `rules` (the v5.3 Session contract)."""
        return self.parser

    @property
    def kb(self):
        """The Prolog KB (lazily built): rewrites, synonyms, evidence counts.
        Distillation admission (D1/D2/D3) writes learned rules through it."""
        if self._kb is None:
            try:
                from .core.knowledge import Knowledge
                self._kb = Knowledge(self.home, self.modules)
            except Exception:                                      # noqa: BLE001
                self._kb = _NoKb()
        return self._kb

    def attach_backend(self, name: str = "mock", responses: dict | None = None):
        if name == "mock":
            self.backend = _hyb.MockBackend(responses or {})
        else:
            self.backend = make_backend(name) or autodetect(name)
        self.llm_enabled = self.backend is not None
        return self.backend

    def summary(self) -> str:
        return self.state.summary()


class _NoKb:
    """Degenerate KB when the Prolog KB cannot be built: honest no-op writes."""

    def rewrites(self):
        return []

    def synonyms(self):
        return []

    def add_rewrite(self, frm, to, w):
        return None

    def save(self):
        return None
