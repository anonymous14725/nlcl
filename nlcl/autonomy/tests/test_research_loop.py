"""The Autonomous Research Loop (`nlcl.autonomy.research`, v3.1).

Covers the four rings as specified by the ARL blueprint:

* Ring 1  planner      hypothesis ranking (morphology + context + demotion)
* Ring 2  retriever   the L1-L4 matrix, offline seed path, deep-fetch
                      extraction, tier failover against a mock HTTP server
* Ring 3  distiller   E1-E4 grading, vector conflict resolution
* Ring 4  reflexive   diagnosis actions; the retry loop around a REAL
                      G4 failure (wrong POS hypothesis -> re-plan -> commit)
* metacognition       reliability learning, negative cache strikes/TTL
* shadow stack        G4 rollback restores the live state exactly
* sandbox             gates pass, live commit blocked, ledger untouched

Everything runs OFFLINE against the baked-in seed cache plus one local mock
HTTP server, so the suite is hermetic.
"""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

# hermetic: no network, no stray memory/ledger/audit files
_TMP = tempfile.mkdtemp(prefix="research_test_")
os.environ["NLCL_GROWTH_OFFLINE"] = "1"
os.environ["NLCL_GROWTH_FILE"] = str(Path(_TMP) / "ledger.json")
os.environ["NLCL_META_FILE"] = str(Path(_TMP) / "meta_memory.json")
os.environ["NLCL_RESEARCH_FILE"] = str(Path(_TMP) / "research_log.jsonl")


def _stack():
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.core.token_tensor import fit_token_model
    import tempfile as _tf

    examples = load_corpus()
    kb = Knowledge(_tf.mkdtemp(prefix="research_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    token, _v, metrics = fit_token_model(cases, rank=8, epochs=60)
    return examples, ev, models, token, metrics


class _GrowthState(unittest.TestCase):
    """Isolate the process-global growth state between tests."""

    def setUp(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        self._grown_before = list(lexicon.GROWN)
        self._kinds_before = {n: dict(m.kinds)
                              for n, m in modreg.load_modules().items()}
        # hermetic per-test meta memory + audit log: another suite's file
        # (test_growth.py) shares the process env vars with this one, and its
        # strikes/failed hypotheses must not leak into these runs
        self._iso = Path(tempfile.mkdtemp(prefix="research_iso_"))
        self._env_before = {k: os.environ.get(k) for k in
                            ("NLCL_META_FILE", "NLCL_RESEARCH_FILE")}
        os.environ["NLCL_META_FILE"] = str(self._iso / "meta.json")
        os.environ["NLCL_RESEARCH_FILE"] = str(self._iso / "log.jsonl")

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


# --------------------------------------------------------------- ring 1
class TestPlanner(unittest.TestCase):
    @staticmethod
    def _planner():
        from nlcl.autonomy.research import MetacognitiveMemory, Planner
        return Planner(MetacognitiveMemory(
            Path(tempfile.mkdtemp(prefix="planner_meta_")) / "meta.json"), {})

    def test_morphology_and_context_ranking(self):
        planner = self._planner()
        # -tion suffix -> noun; sentence-initial before a determiner -> verb
        hyps = planner.generate_hypotheses("simulation", "run a simulation", 1)
        self.assertEqual(hyps[0].pos, "noun")
        hyps = planner.generate_hypotheses("calibrate", "calibrate the sensor", 1)
        self.assertEqual(hyps[0].pos, "verb")
        # determiner before the word -> noun
        hyps = planner.generate_hypotheses("scout", "create a scout for me", 1)
        self.assertEqual(hyps[0].pos, "noun")
        # queries were expanded
        self.assertIn("scout", hyps[0].queries)

    def test_failed_hypotheses_are_demoted(self):
        from nlcl.autonomy.research import MetacognitiveMemory
        meta = MetacognitiveMemory(
            Path(tempfile.mkdtemp(prefix="planner_meta_")) / "meta.json")
        from nlcl.autonomy.research import Planner
        meta.fail_hypothesis("scout", "noun", "G4")
        planner = Planner(meta, {})
        hyps = planner.generate_hypotheses("scout", "create a scout for me", 1)
        self.assertEqual(hyps[0].pos, "verb")      # noun demoted below verb

    def test_bucket_inference(self):
        from nlcl.autonomy.research import Planner, infer_bucket
        from nlcl import modules as modreg
        self.assertEqual(infer_bucket("lidar", "create a lidar sensor on the board",
                                      modreg.load_modules()), "embedded")
        self.assertEqual(infer_bucket("xzy", "nothing matching here", {}), "general")


# --------------------------------------------------------------- ring 2
class TestRetriever(unittest.TestCase):
    def test_offline_seed_cache_path(self):
        from nlcl.autonomy.research import AdaptiveRetriever, MetacognitiveMemory
        from nlcl.autonomy.research.models import Hypothesis
        from nlcl.autonomy.webresearch import WebResearcher
        r = WebResearcher(offline=True)
        ret = AdaptiveRetriever(r, MetacognitiveMemory())
        ev = ret.execute("quadcopter", Hypothesis(pos="noun"), "embedded")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].source, "offline")
        self.assertEqual(ev[0].tier, "offline")
        self.assertEqual(ev[0].meanings[0]["pos"], "noun")
        # unknown word, offline -> no evidence at all
        self.assertEqual(ret.execute("zzzqqqxyzzy",
                                     Hypothesis(pos="noun"), "general"), [])

    def test_deep_fetch_definition_extraction(self):
        from nlcl.autonomy.research.retriever import AdaptiveRetriever
        text = ("Intro noise. The quadcopter is a rotorcraft propelled by four "
                "rotors. Something unrelated follows here. A lidar refers to a "
                "laser ranging device.")
        defs = AdaptiveRetriever._extract_definitions(text, "quadcopter")
        self.assertEqual(len(defs), 1)
        self.assertIn("rotorcraft", defs[0])

    def test_tier_failover_against_mock_server(self):
        """L1 fails (404) -> the loop cascades to L2 autonomously."""
        from nlcl.autonomy.research import AdaptiveRetriever, MetacognitiveMemory
        from nlcl.autonomy.research.models import Hypothesis
        from nlcl.autonomy.webresearch import WebResearcher

        wiki = {"type": "standard", "title": "mockdrone", "extract":
                "A mockdrone is a simulated rotor device for testing.",
                "description": "rotor device"}

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if "/wikipedia/" in self.path:
                    body, code = json.dumps(wiki).encode(), 200
                else:
                    body, code = b"{}", 404
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            r = WebResearcher(offline=False, endpoints={
                "dictionaryapi": base + "/api/v2/entries/en/{w}",
                "wiktionary": base + "/wiktionary/{w}",
                "wikipedia": base + "/wikipedia/{w}",
                "wikipedia_search": base + "/wsearch/{w}",
                "wiktionary_search": base + "/wsearch/{w}",
                "datamuse": base + "/datamuse/{w}",
                "stackoverflow": base + "/so/{w}",
                "github": base + "/gh/{w}",
                "duckduckgo": base + "/ddg/{w}",
            })
            meta = MetacognitiveMemory()
            ret = AdaptiveRetriever(r, meta)
            ev = ret.execute("mockdrone", Hypothesis(pos="noun"), "general")
            answered = [e for e in ev if e.answered]
            self.assertTrue(answered)
            self.assertEqual(answered[0].source, "wikipedia")
            # the failed L1 asks were remembered by the metacognition
            self.assertGreater(meta.data["source_reliability"]["general"]
                               .get("dictionaryapi", [0, 0])[1], 0)
        finally:
            srv.shutdown()


# --------------------------------------------------------------- ring 3
class TestDistiller(unittest.TestCase):
    def test_grading(self):
        from nlcl.autonomy.research import Distiller
        from nlcl.autonomy.research.models import Evidence, Hypothesis
        d = Distiller({}, out=lambda *_: None)
        # E1: an authoritative L1 lexicon answered
        ev = [Evidence(source="dictionaryapi", tier="L1", word="w",
                       meanings=[{"pos": "noun", "defs": ["A rotorcraft."]}])]
        self.assertEqual(d.grade(ev), "E1")
        # E2: two independent L2 sources
        ev = [Evidence(source="wikipedia", tier="L2", word="w",
                      meanings=[{"pos": "noun", "defs": ["A rotorcraft."]}]),
              Evidence(source="datamuse", tier="L2", word="w",
                        meanings=[{"pos": "noun", "defs": ["A rotor device."]}])]
        self.assertEqual(d.grade(ev), "E2")
        # E3: single L3
        ev = [Evidence(source="stackoverflow", tier="L3", word="w",
                      meanings=[{"pos": "noun", "defs": ["A thing."]}])]
        self.assertEqual(d.grade(ev), "E3")
        # E4: nothing answered
        self.assertEqual(d.grade([]), "E4")

    def test_vector_conflict_resolution(self):
        from nlcl import modules as modreg
        from nlcl.autonomy.research import Distiller
        from nlcl.autonomy.research.models import Evidence, Hypothesis
        d = Distiller(modreg.load_modules(), out=lambda *_: None)
        # one source says noun (rotorcraft -> embedded), one says verb (destroy)
        ev = [Evidence(source="wikipedia", tier="L2", word="w",
                       meanings=[{"pos": "noun", "defs":
                                  ["A rotorcraft propelled by four rotors."]}]),
              Evidence(source="wiktionary", tier="L2", word="w",
                       meanings=[{"pos": "verb", "defs":
                                  ["To destroy completely; to extirpate."]}])]
        out = d.process("w", Hypothesis(pos="noun"), ev)
        # the definition's vector lands in the embedded centroid -> noun wins
        self.assertEqual(out.hypothesis.pos, "noun")
        # domain cosine actually fires (positive, and embedded is the winner)
        cos, dom = d.domain_cosine("A rotorcraft propelled by four rotors", "w")
        self.assertGreater(cos, 0.02)
        self.assertEqual(dom, "embedded")

    def test_dead_hypothesis_stays_dead(self):
        """A POS that failed a gate loses even against strong evidence."""
        from nlcl import modules as modreg
        from nlcl.autonomy.research import Distiller
        from nlcl.autonomy.research.models import Evidence, Hypothesis
        d = Distiller(modreg.load_modules(), out=lambda *_: None)
        ev = [Evidence(source="wikipedia", tier="L2", word="w",
                       meanings=[{"pos": "noun", "defs":
                                  ["A rotorcraft propelled by four rotors."]}])]
        alive = Hypothesis(pos="verb", score=2.0)
        dead = Hypothesis(pos="noun", score=-2.0)          # failed a gate
        out = d.process("w", alive, ev, [alive, dead])
        self.assertEqual(out.hypothesis.pos, "verb")


# --------------------------------------------------------------- ring 4
class TestReflexiveLoop(unittest.TestCase):
    def test_diagnosis_actions(self):
        from nlcl.autonomy.research import (ABORT, DOWNGRADE, RETRY,
                                            diagnose_failure)
        from nlcl.autonomy.research.models import GateReport, Outcome
        rep = GateReport(success=False, failed_gate="G4", g4_utility=False)
        diag = diagnose_failure(rep, [Outcome(word="w")], 2)
        self.assertEqual(diag.action, RETRY)
        self.assertEqual(diag.failed_gate, "G4")
        rep = GateReport(success=False, failed_gate="G1", g1_anchor_replay=False)
        self.assertEqual(diagnose_failure(rep, [], 1).action, DOWNGRADE)
        rep = GateReport(success=False, failed_gate="G3")
        self.assertEqual(diagnose_failure(rep, [], 3).action, ABORT)
        rep = GateReport(success=False, failed_gate="G4")
        self.assertEqual(diagnose_failure(rep, [], 0).action, ABORT)


# ------------------------------------------------------- metacognition
class TestMetacognition(unittest.TestCase):
    @staticmethod
    def _meta():
        from nlcl.autonomy.research import MetacognitiveMemory
        return MetacognitiveMemory(
            Path(tempfile.mkdtemp(prefix="meta_mem_")) / "meta.json")

    def test_reliability_learning_and_ordering(self):
        meta = self._meta()
        for _ in range(5):
            meta.record_ask("embedded", "wikipedia")
            meta.record_hit("embedded", "wikipedia")
        for _ in range(5):
            meta.record_ask("embedded", "dictionaryapi")   # asked, never hit
        self.assertGreater(meta.reliability("embedded", "wikipedia"),
                           meta.reliability("embedded", "dictionaryapi"))
        ordered = meta.order_sources("embedded", ["dictionaryapi", "wikipedia"])
        self.assertEqual(ordered[0], "wikipedia")          # route the winner first

    def test_negative_cache_strikes_ttl_and_forget(self):
        meta = self._meta()
        w = "zzzqqqxyzzy"
        self.assertFalse(meta.is_known_negative(w))
        for _ in range(3):
            meta.log_negative(w, "no source answered")
        self.assertTrue(meta.is_known_negative(w))
        # expired TTL re-opens research
        rec = meta.data["negative_cache"][w]
        rec["until"] = 0
        self.assertFalse(meta.is_known_negative(w))
        # :forget clears every trace
        meta.forget(w)
        self.assertNotIn(w, meta.data["negative_cache"])


# --------------------------------------------- the full 4-ring loop
class TestTheLoop(_GrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics = _stack()

    def _growth(self):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="research_loop_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        return ctrl, growth

    def test_ring4_replans_after_g4_and_commits(self):
        """Wrong POS hypothesis -> G4 refusal -> reflexive retry -> commit.

        'drone' the NOUN does not parse "drone every shop" (G4); Ring 4
        diagnoses the wrong POS hypothesis, Ring 1 re-plans (verb: 'kill' ->
        DELETE), the verb growth parses the sentence, G1-G4 pass and the
        word is committed.  The trailing op itself is then still gated (the
        guardrail blocks the quantified BEHAVIOR) — growth through the gate
        never bypasses the gate.
        """
        from nlcl.lexicon import GROWN
        ctrl, growth = self._growth()
        ctrl.start(["create a python service called shop"])   # pre-exists, not in S
        # seed the memory so the NOUN hypothesis is tried first (otherwise
        # the sentence-initial context cue already picks the verb)
        growth.loop.meta.fail_hypothesis("drone", "verb", "seeded_for_test")
        rows = ctrl.handle_line(1, "drone every shop")
        self.assertNotEqual(rows[-1]["decision"], "no_op")   # an op WAS produced
        self.assertIn("drone", ctrl.growth_words)
        # the reflexive loop actually re-planned
        self.assertGreaterEqual(growth.stats["retries"], 1)
        self.assertGreaterEqual(growth.stats["reflexive"], 1)
        # and remembered the noun failure
        self.assertTrue(any("noun_hypothesis_failed" in f
                            for f in growth.loop.meta.failed_for("drone")))
        # the audit trail recorded research + commit phases
        entries = growth.loop.audit.entries("drone", limit=10)
        self.assertTrue(entries)
        self.assertTrue(any(e.get("outcome") == "committed" for e in entries))
        # both attempts are in the audit trail (re-plan visible in hypotheses)
        self.assertTrue(any("noun" in (e.get("hypotheses") or []) for e in entries))
        self.assertTrue(any("verb" in (e.get("hypotheses") or []) for e in entries))
        # nothing leaked: the live rows are the committed ones only
        self.assertTrue(any(a == ["drones"] for a, _b in GROWN))
        self.assertIn("drone", growth.ledger.data["words"])
        self.assertEqual(growth.stats["refusals"], 0)

    def test_shadow_stack_rolls_back_on_g4(self):
        from nlcl.lexicon import GROWN
        ctrl, growth = self._growth()
        before = list(GROWN)
        grew, lines, words, _rew = growth.grow(["crimson"], "zzz qqq xxx yyy")
        self.assertFalse(grew)
        self.assertTrue(any("G4" in ln for ln in lines))
        self.assertEqual(list(GROWN), before)           # live state untouched
        self.assertNotIn("crimson", growth.ledger.data["words"])
        self.assertEqual(growth.stats["refusals"], 1)
        # a strike was logged for the unlearnable word
        self.assertEqual(growth.loop.meta.negative_strikes("crimson"), 1)

    def test_sandbox_blocks_the_commit_but_runs_the_gates(self):
        from nlcl.lexicon import GROWN
        ctrl, growth = self._growth()
        growth.sandbox = True
        before = list(GROWN)
        grew, lines, words, _rew = growth.grow(
            ["quadcopter"], "create a quadcopter called scout", force=True)
        self.assertFalse(grew)                          # nothing committed
        self.assertTrue(any("SANDBOX" in ln for ln in lines))
        self.assertEqual(growth.stats["sandbox_blocks"], 1)
        self.assertEqual(list(GROWN), before)           # live rows untouched
        self.assertNotIn("quadcopter", growth.ledger.data["words"])
        # ... but the gates were fully exercised and logged
        entries = growth.loop.audit.entries("quadcopter", limit=5)
        self.assertTrue(any(e.get("outcome") == "sandbox_blocked" for e in entries))
        # and the same word commits normally once the sandbox lifts
        growth.sandbox = False
        grew, lines, words, _rew = growth.grow(
            ["quadcopter"], "create a quadcopter called scout", force=True)
        self.assertTrue(grew)
        self.assertIn("quadcopter", growth.ledger.data["words"])

    def test_negative_sample_skips_research(self):
        ctrl, growth = self._growth()
        w = "zzzqqqxyzzy"
        for _ in range(3):                              # three failed sessions
            growth.grow([w], f"create a {w} called x")
        self.assertTrue(growth.loop.meta.is_known_negative(w))
        grew, lines, words, _rew = growth.grow([w], f"create a {w} called x")
        self.assertFalse(grew)
        self.assertTrue(any("negative sample" in ln for ln in lines))
        # no refusal spam: the skip is not counted as a gate refusal
        self.assertEqual(growth.stats["refusals"], 3)   # 3 + 0, not 3 + 1

    def test_provenance_and_gate_results_in_ledger(self):
        ctrl, growth = self._growth()
        ctrl.handle_line(1, "create a quadcopter called scout")
        rec = growth.ledger.data["words"]["quadcopter"]
        prov = rec.get("provenance") or {}
        self.assertIn(prov.get("grade"), ("E1", "E2", "E3"))
        self.assertTrue(prov.get("extracted_definition"))
        gates = prov.get("gate_results") or {}
        self.assertTrue(all(gates.get(k) for k in
                            ("G1_anchor_replay", "G2_model_integrity",
                             "G3_locked_rules", "G4_utility")))


if __name__ == "__main__":
    unittest.main()
