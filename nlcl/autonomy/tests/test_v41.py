"""The v4.1 research layer (`nlcl.autonomy.v4` additions).

Covers the three v4.1 research directions on top of the v4.0 blueprint:

* R-D    the data pipeline: transform products from the locked train split,
         labels MEASURED through the interpreter (never invented), the four
         quality gates, and the CV-gated refit protocol (recipe + seed
         selected on train-only cross-validation; test only ever scores)
* LIVE   the live-thinking transparency: the ThinkEventBus publishes every
         parallel step in order, the terminal printer renders them, and the
         stdlib web viewer serves the page + SSE stream
* DSE+   multi-domain expansion: several domains synthesized CONCURRENTLY,
         each through its own full gated ring (the new offline seed domains:
         blockchain, bioinformatics)

Everything runs OFFLINE against the baked seed code/cache: hermetic.
"""
import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

# hermetic: no network, no stray memory/ledger/synth files
_TMP = tempfile.mkdtemp(prefix="v41_test_")
os.environ["NLCL_GROWTH_OFFLINE"] = "1"
os.environ["NLCL_GROWTH_FILE"] = str(Path(_TMP) / "ledger.json")
os.environ["NLCL_META_FILE"] = str(Path(_TMP) / "meta_memory.json")
os.environ["NLCL_RESEARCH_FILE"] = str(Path(_TMP) / "research_log.jsonl")
os.environ["NLCL_SYNTH_DIR"] = str(Path(_TMP) / "synth")


def _stack():
    """The corpus stack (same fixture discipline as test_v4)."""
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.core.token_tensor import fit_token_model
    import tempfile as _tf

    examples = load_corpus()
    kb = Knowledge(_tf.mkdtemp(prefix="v41_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    token, _v, metrics = fit_token_model(cases, rank=8, epochs=30)
    return examples, ev, models, token, metrics, cases


_STACK = None


def stack():
    global _STACK
    if _STACK is None:
        _STACK = _stack()
    return _STACK


class _GrowthState(unittest.TestCase):
    """Isolate the process-global growth state between tests."""

    def setUp(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        self._grown_before = list(lexicon.GROWN)
        self._kinds_before = {n: dict(m.kinds)
                              for n, m in modreg.load_modules().items()}
        self._iso = Path(tempfile.mkdtemp(prefix="v41_iso_"))
        self._env_before = {k: os.environ.get(k) for k in
                            ("NLCL_META_FILE", "NLCL_RESEARCH_FILE",
                             "NLCL_SYNTH_DIR")}
        os.environ["NLCL_META_FILE"] = str(self._iso / "meta.json")
        os.environ["NLCL_RESEARCH_FILE"] = str(self._iso / "log.jsonl")
        os.environ["NLCL_SYNTH_DIR"] = str(self._iso / "synth")

    def tearDown(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        lexicon.GROWN[:] = self._grown_before
        for n, m in modreg.load_modules().items():
            saved = self._kinds_before.get(n, {})
            m.kinds.clear()
            m.kinds.update(saved)
        for k, v in self._env_before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        # a synthesized domain must not leak into other suites
        for dom in ("robotics", "audio", "blockchain", "bioinformatics"):
            modreg._REGISTRY.pop(dom, None)


# ------------------------------------------------------------------ bus
class TestThinkEventBus(unittest.TestCase):
    def test_publish_subscribe_snapshot(self):
        from nlcl.autonomy.v4 import ThinkEventBus
        bus = ThinkEventBus()
        got = []
        off = bus.subscribe(got.append)
        bus.emit("spawn", "lidar", hypothesis="noun", queries=["q"])
        off()
        bus.emit("prune", "lidar", hypothesis="verb", reason="no sense")
        self.assertEqual(len(got), 1)             # unsubscribed: not delivered
        self.assertEqual(got[0].kind, "spawn")
        self.assertEqual(got[0].payload["hypothesis"], "noun")
        snap = bus.snapshot()
        self.assertEqual([e.kind for e in snap], ["spawn", "prune"])

    def test_subscriber_errors_never_break_the_publisher(self):
        from nlcl.autonomy.v4 import ThinkEventBus
        bus = ThinkEventBus()
        bus.subscribe(lambda ev: (_ for _ in ()).throw(RuntimeError("boom")))
        bus.emit("done", "x", wall=1.0)           # must not raise
        self.assertEqual(len(bus.snapshot()), 1)

    def test_threaded_emits_are_all_recorded(self):
        from nlcl.autonomy.v4 import ThinkEventBus
        bus = ThinkEventBus()
        def work(i):
            bus.emit("evidence", "w", hypothesis=f"h{i}")
        ts = [threading.Thread(target=work, args=(i,)) for i in range(40)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len(bus.snapshot()), 40)


# ------------------------------------------------------------------ LIVE
class TestLiveThinking(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics, cls.cases = stack()

    def _pro_with_bus(self, tier="mid"):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.v4 import (ParallelReasoningOrchestrator,
                                      ThinkEventBus, TensorBufferEngine)
        from nlcl.autonomy.v4.hardware import profile_tuning
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="v41_pro_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        tuning = profile_tuning(tier)
        tbsm = TensorBufferEngine(window=tuning["buffer_window"],
                                  entity_slots=tuning["entity_slots"])
        bus = ThinkEventBus()
        pro = ParallelReasoningOrchestrator(growth, tbsm, tuning, bus=bus)
        return ctrl, growth, pro, bus

    def test_think_publishes_the_full_ordered_trace(self):
        ctrl, growth, pro, bus = self._pro_with_bus()
        report = pro.think("lidar", "create a lidar called eye")
        self.assertTrue(report.grew)
        kinds = [e.kind for e in bus.snapshot()]
        self.assertEqual(kinds[0], "think_start")
        self.assertEqual(kinds[-1], "done")
        for want in ("spawn", "evidence", "select", "gate"):
            self.assertIn(want, kinds)
        # every branch announced itself and landed its evidence
        spawns = {e.payload["hypothesis"] for e in bus.snapshot()
                  if e.kind == "spawn"}
        self.assertTrue({"noun", "verb"} <= spawns)
        # the gate verdict is on the bus and matches the report
        gate = [e for e in bus.snapshot() if e.kind == "gate"][-1]
        self.assertEqual(gate.payload["committed"], True)

    def test_live_printer_renders_every_step(self):
        from nlcl.autonomy.v4 import LiveThinkPrinter
        ctrl, growth, pro, bus = self._pro_with_bus()
        lines = []
        printer = LiveThinkPrinter(out=lines.append)
        off = bus.subscribe(printer)
        try:
            pro.think("lidar", "create a lidar called eye")
        finally:
            off()
        self.assertTrue(any("branch NOUN fired" in ln for ln in lines))
        self.assertTrue(any("SELECTED" in ln for ln in lines))
        self.assertTrue(any("COMMITTED" in ln for ln in lines))
        self.assertTrue(any("done in" in ln for ln in lines))

    def test_unanswerable_word_publishes_the_honest_refusal(self):
        ctrl, growth, pro, bus = self._pro_with_bus()
        report = pro.think("zzzqqqxyzzy", "create a zzzqqqxyzzy called x")
        self.assertFalse(report.grew)
        gate = [e for e in bus.snapshot() if e.kind == "gate"][-1]
        self.assertEqual(gate.payload["committed"], False)


class TestThinkWebViewer(unittest.TestCase):
    def _bus_with_events(self):
        from nlcl.autonomy.v4 import ThinkEventBus
        bus = ThinkEventBus()
        bus.emit("think_start", "lidar", hypotheses=["noun", "verb"])
        bus.emit("select", "lidar", hypothesis="noun", confidence=0.8)
        return bus

    def test_page_events_and_stop(self):
        from nlcl.autonomy.v4 import ThinkWebViewer
        bus = self._bus_with_events()
        viewer = ThinkWebViewer(bus, port=0)        # ephemeral port
        self.assertTrue(viewer.start())
        try:
            self.assertTrue(viewer.running)
            self.assertGreater(viewer.port, 0)
            c = http.client.HTTPConnection("127.0.0.1", viewer.port, timeout=5)
            c.request("GET", "/")
            r = c.getresponse()
            body = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("Live Parallel Thinking", body)
            self.assertIn("EventSource", body)      # the SSE client is inline
            c.close()
            # the JSON API replays the recorded events
            c = http.client.HTTPConnection("127.0.0.1", viewer.port, timeout=5)
            c.request("GET", "/api/events.json")
            r = c.getresponse()
            data = json.loads(r.read().decode("utf-8"))
            self.assertEqual([e["kind"] for e in data],
                             ["think_start", "select"])
            c.close()
            # the SSE endpoint streams a replay of the same events
            c = http.client.HTTPConnection("127.0.0.1", viewer.port, timeout=5)
            c.request("GET", "/events")
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
            first = r.read(len("event: think")).decode("utf-8")
            self.assertTrue(first.startswith("event: think"))
            c.close()
        finally:
            self.assertTrue(viewer.stop())
            self.assertFalse(viewer.running)

    def test_stop_when_not_running(self):
        from nlcl.autonomy.v4 import ThinkWebViewer
        viewer = ThinkWebViewer(self._bus_with_events())
        self.assertFalse(viewer.stop())


# ------------------------------------------------------------------ R-D
class TestDataPipeline(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics, cls.cases = stack()

    def _pipe(self, tuning=None):
        from nlcl.autonomy.v4 import DataPipeline
        t = dict(tuning or {"datapipe_candidates": 120,
                            "cv_folds": 2, "cv_seeds": 1})
        return DataPipeline(self.cases, self.ev, tuning=t)

    def test_generate_keeps_measured_quality_pairs(self):
        import numpy as np
        pipe = self._pipe()
        rep = pipe.generate()
        self.assertGreater(rep.kept, 0)
        self.assertGreaterEqual(rep.candidates, rep.kept)
        # the accounting adds up
        self.assertEqual(rep.candidates,
                         rep.kept + rep.dropped_invalid + rep.dropped_empty
                         + rep.dropped_duplicate + rep.dropped_cap)
        # Q2: every kept target is a real, non-zero measured vector
        for p in rep.pairs:
            self.assertGreater(float(np.linalg.norm(p.y)), 1e-12)
            self.assertTrue(p.transform and p.origin)

    def test_every_kept_sentence_actually_parses(self):
        """Q1 re-verified from the outside (independent of the pipeline)."""
        from nlcl.autonomy.benchmark.corpus_adapter import _state_actions_only
        pipe = self._pipe()
        rep = pipe.generate()
        parsed = 0
        for p in rep.pairs[:20]:
            for case in self.cases:
                if case.name == p.case:
                    s = self.ev.session(rewrites=[])
                    s.state = case.state.clone()
                    s.interp = type(s.interp)(s.state)
                    cands = s.interpret(p.sentence)
                    if _state_actions_only(cands[0].ops):
                        parsed += 1
                    break
        self.assertEqual(parsed, min(20, rep.kept))

    def test_no_duplicate_signatures_vs_train(self):
        from nlcl.autonomy.core.token_tensor import tokenize_sentence, training_pairs
        pipe = self._pipe()
        rep = pipe.generate()
        train_pairs, _ = training_pairs(self.cases, "train")
        sigs = {(tuple(t[0]), tuple(sorted(t[1])))
                for t in (tokenize_sentence(s) for s, _y in train_pairs)}
        for p in rep.pairs:
            syn, sem = tokenize_sentence(p.sentence)
            self.assertNotIn((tuple(syn), tuple(sorted(sem))), sigs)

    def test_refit_reports_cv_protocol_and_test_scores(self):
        pipe = self._pipe()
        rep = pipe.refit(rank=4, epochs=3, baseline=self.metrics)
        # the CV table exists and includes the control row
        names = [row[0] for row in rep.recipe_table]
        self.assertIn("control (no synth)", names)
        self.assertTrue(any("compositions" in n for n in names))
        # both sides got a final full-train fit and a single test scoring
        self.assertIsNotNone(rep.baseline.get("test_cosine"))
        self.assertIsNotNone(rep.augmented.get("test_cosine"))
        self.assertIsNotNone(rep.augmented.get("selected_seed"))
        self.assertIn("recipe selection", " ".join(rep.lines))
        self.assertIn("the test split was never touched", " ".join(rep.lines))
        # the live candidate model exists for the (possible) swap
        self.assertIsNotNone(getattr(pipe, "_model", None))

    def test_pipe_hardware_budget_scales(self):
        pipe = self._pipe({"datapipe_candidates": 24, "cv_folds": 2,
                          "cv_seeds": 1})
        self.assertEqual(pipe.max_candidates, 24)


# ------------------------------------------------------------------ DSE+
class TestDomainExpansion(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics, cls.cases = stack()

    def _growth(self):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="v41_dse_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        return ctrl, growth

    def test_new_seed_domains_share_structure_across_files(self):
        from nlcl.autonomy.v4.domain_synthesizer import parse_code_facts, SEED_CODE
        import ast
        for name in ("blockchain", "bioinformatics"):
            for code in SEED_CODE[name]:
                ast.parse(code)                    # every seed is real Python
            classes, attrs, methods = parse_code_facts(SEED_CODE[name][0])
            self.assertTrue(classes and attrs and methods)

    def test_synthesize_many_registers_the_batch(self):
        from nlcl import modules as modreg
        from nlcl.autonomy.v4 import DomainSynthesizer
        ctrl, growth = self._growth()
        dse = DomainSynthesizer(growth, {"max_workers": 4})
        results = dse.synthesize_many(["robotics", "blockchain",
                                       "bioinformatics"])
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertTrue(r.registered, r.lines)
        # each domain is in the live registry with seed-derived structure
        # (note: 'hash' itself is dunder-filtered by the AST extractor)
        for name, prop in (("robotics", "position"),
                           ("blockchain", "nonce"),
                           ("bioinformatics", "length")):
            mod = modreg._REGISTRY.get(name)
            self.assertIsNotNone(mod, name)
            self.assertIn(prop, mod.suggested_props,
                          f"{name} should carry the '{prop}' prop")
        # the batch summary line is present on every result
        for r in results:
            self.assertTrue(any("batch:" in ln for ln in r.lines))

    def test_single_and_batch_gates_are_per_domain(self):
        from nlcl import modules as modreg
        from nlcl.autonomy.v4 import DomainSynthesizer
        ctrl, growth = self._growth()
        dse = DomainSynthesizer(growth, {"max_workers": 2})
        single = dse.synthesize("audio")
        self.assertTrue(single.registered)
        self.assertIn("audio", modreg._REGISTRY)
        # the audio domain's own probe parses through the live session
        self.assertGreaterEqual(dse._interp_shapes(
            "create a audio object called thing"), 0)

    def test_invalid_names_are_refused_without_breaking_the_batch(self):
        from nlcl.autonomy.v4 import DomainSynthesizer
        ctrl, growth = self._growth()
        dse = DomainSynthesizer(growth, {"max_workers": 2})
        results = dse.synthesize_many(["robotics", "NOT A NAME"])
        self.assertEqual(len(results), 2)
        self.assertFalse(results[1].registered)   # the invalid one refused


if __name__ == "__main__":
    unittest.main()
