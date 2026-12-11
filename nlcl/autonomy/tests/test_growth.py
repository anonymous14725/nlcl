"""Open-world rule growth (`nlcl.autonomy.webresearch`, v2.8).

A sentence with a word the locked rules have never seen is researched on the
web, the rules grow (lexicon rows + module kind + synthesized corpus pairs),
the growth must pass the invariance gates (G1 anchor replay, G2 held-out
bounds, G3 locked rules, G4 utility), and the sentence is re-interpreted on
the rebuilt stack — while the gate keeps refusing the pollution the new words
enable.

Everything here runs OFFLINE against the baked-in seed cache (real fetched
definitions) and a local mock HTTP server, so the suite is hermetic.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

# hermetic by default: no network, no stray ledger in the repo
_TMP = tempfile.mkdtemp(prefix="growth_test_")
os.environ["NLCL_GROWTH_OFFLINE"] = "1"
os.environ["NLCL_GROWTH_FILE"] = str(Path(_TMP) / "ledger.json")
os.environ["NLCL_META_FILE"] = str(Path(_TMP) / "meta_memory.json")
os.environ["NLCL_RESEARCH_FILE"] = str(Path(_TMP) / "research_log.jsonl")


def _stack():
    """The locked-corpus stack (one fit, shared by the controller tests)."""
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.core.token_tensor import fit_token_model

    examples = load_corpus()
    kb = Knowledge(tempfile.mkdtemp(prefix="growth_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    token, _v, metrics = fit_token_model(cases, rank=8, epochs=60)
    return examples, ev, models, token, metrics


class TestResearcher(unittest.TestCase):
    def test_offline_seed_cache(self):
        from nlcl.autonomy.webresearch import WebResearcher
        r = WebResearcher(offline=True)
        hit = r.research("quadcopter")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.source, "offline")
        self.assertEqual(hit.pos, "noun")
        self.assertIn("rotor", hit.gloss.lower())
        self.assertIsNone(r.research("zzzqqqxyzzy"))

    def test_mock_http_source(self):
        """The online code path (HTTP + JSON parse) against a local server."""
        from nlcl.autonomy.webresearch import WebResearcher, propose_growth
        from nlcl import modules as modreg

        # the Free Dictionary API returns a LIST of entries
        payload = [{"word": "mockdrone", "meanings": [
            {"partOfSpeech": "noun",
             "definitions": [{"definition": "A simulated rotor device for testing"}],
             "synonyms": ["rotor"]}]}]

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            # every source points at the mock: fallbacks stay local too
            r = WebResearcher(offline=False, endpoints={
                "dictionaryapi": base + "/api/v2/entries/en/{w}",
                "wiktionary": base + "/wiktionary/{w}",
                "wikipedia": base + "/wikipedia/{w}",
            })
            hit = r.research("mockdrone")
            self.assertIsNotNone(hit)
            self.assertEqual(hit.source, "dictionaryapi")
            self.assertEqual(hit.pos, "noun")
            prop = propose_growth(hit, modreg.load_modules())
            self.assertIsNotNone(prop)
            self.assertEqual(prop.domain, "embedded")
        finally:
            srv.shutdown()

    def test_propose_mappings(self):
        from nlcl.autonomy.webresearch import WebResearcher, propose_growth
        from nlcl import modules as modreg
        mods = modreg.load_modules()
        r = WebResearcher(offline=True)
        noun = propose_growth(r.research("quadcopter"), mods)
        self.assertEqual((noun.pos, noun.domain, noun.new_kind), ("noun", "embedded", True))
        self.assertIn(("quadcopters", "quadcopter"), noun.rows)
        verb = propose_growth(r.research("originate"), mods)
        self.assertEqual((verb.pos, verb.verb), ("verb", "create"))
        adj = propose_growth(r.research("crimson"), mods)
        self.assertEqual((adj.pos, adj.kind), ("adjective", "red"))


class _GlobalGrowthState(unittest.TestCase):
    """Isolate the process-global growth state (module kinds, lexicon rows).

    RuleGrowth mutates the module registry and nlcl.lexicon.GROWN in place
    (that IS the feature); tests snapshot both and restore after each test.
    """

    def setUp(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        self._grown_before = list(lexicon.GROWN)
        self._kinds_before = {n: dict(m.kinds)
                              for n, m in modreg.load_modules().items()}

    def tearDown(self):
        from nlcl import lexicon
        from nlcl import modules as modreg
        lexicon.GROWN[:] = self._grown_before
        for n, m in modreg.load_modules().items():
            saved = self._kinds_before.get(n, {})
            m.kinds.clear()
            m.kinds.update(saved)


class TestGrowthThroughController(_GlobalGrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics = _stack()

    def _ctrl(self):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        ledger = Path(tempfile.mkdtemp(prefix="growth_ctrl_")) / "ledger.json"
        growth = attach_growth(ctrl, offline=True, ledger_path=ledger)
        growth.boot(self.examples, self.metrics)
        return ctrl, growth

    def test_unknown_noun_grows_rules_and_accepts(self):
        from nlcl.lexicon import GROWN
        ctrl, growth = self._ctrl()
        rows = ctrl.handle_line(1, "create a quadcopter called scout")
        self.assertEqual(rows[-1]["decision"], "accepted")
        self.assertEqual(ctrl.growth_events, 1)
        self.assertIn("quadcopter", ctrl.growth_words)
        self.assertTrue(any("quadcopter" in r for r in ctrl.rows[0]["research"]))
        # the rules really grew: lexicon row + module kind + ledger
        self.assertTrue(any(a == ["quadcopters"] for a, _b in GROWN))
        self.assertIn("quadcopter", self.ev.session().interp.modules["embedded"].kinds)
        self.assertIn("quadcopter", growth.ledger.data["words"])
        # the entity exists in the world with the learned domain
        scout = [e for e in ctrl.session.state.entities.values() if e.name == "scout"]
        self.assertEqual(len(scout), 1)
        self.assertEqual(scout[0].domain, "embedded")
        # invariance gates: anchor replay unchanged, held-out within tolerance
        self.assertTrue(growth.stats["anchor_ok"])
        self.assertLessEqual(growth.stats["d_cos"], growth.COS_TOL)

    def test_second_use_does_not_research(self):
        ctrl, growth = self._ctrl()
        ctrl.handle_line(1, "create a quadcopter called scout")
        ctrl.handle_line(2, "create a quadcopter called scout2")
        self.assertEqual(ctrl.growth_events, 1)          # the word is known now
        self.assertEqual(len(ctrl.session.state.entities), 2)

    def test_unknown_verb_rewrites_and_gate_still_refuses_pollution(self):
        ctrl, growth = self._ctrl()
        ctrl.handle_line(1, "create a game player called hero with health 100")
        rows = ctrl.handle_line(2, "originate a python dashboard called monitor",
                                label="pollution:foreign_create")
        # the verb was researched and the sentence parsed on the grown rules
        self.assertEqual(ctrl.growth_words, ["originate"])
        # ... but the gate STILL refuses the foreign creation
        self.assertEqual(rows[-1]["label"], "pollution:foreign_create")
        self.assertEqual(rows[-1]["path"], "rejected")
        self.assertNotIn("monitor",
                         [e.name for e in ctrl.session.state.entities.values()])

    def test_g4_rollback_when_nothing_parses(self):
        from nlcl.lexicon import GROWN
        ctrl, growth = self._ctrl()
        before = list(GROWN)
        # 'crimson' would map to the color red, but the sentence it came from
        # is pure gibberness — nothing parses even after the growth, so the
        # commit is refused and the tentative rows are rolled back
        grew, lines, words, _rew = growth.grow(["crimson"], "zzz qqq xxx yyy")
        self.assertFalse(grew)
        self.assertTrue(any("G4" in ln for ln in lines))
        self.assertEqual(list(GROWN), before)            # rolled back
        self.assertNotIn("crimson", growth.ledger.data["words"])
        self.assertEqual(growth.stats["refusals"], 1)

    def test_g3_locked_words_are_protected(self):
        ctrl, growth = self._ctrl()
        from nlcl.autonomy.webresearch import GrowthProposal
        poison = GrowthProposal(word="zzz", pos="verb", gloss="x", source="test",
                                verb="create", rows=[("player", "create")])
        self.assertFalse(growth._rows_safe(poison))      # 'player' is locked
        ok = GrowthProposal(word="zzz", pos="verb", gloss="x", source="test",
                            verb="create", rows=[("zzz", "create")])
        self.assertTrue(growth._rows_safe(ok))

    def test_open_world_scenario_scores_perfect(self):
        from nlcl.autonomy.benchmark.sequential import SCENARIOS, SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        sc = next(s for s in SCENARIOS if s["name"] == "open-world")
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ledger = Path(tempfile.mkdtemp(prefix="growth_sc_")) / "ledger.json"
        attach_growth(ctrl, offline=True, ledger_path=ledger).boot(
            self.examples, self.metrics)
        res = ctrl.run(sc["steps"], seed=sc["seed"])
        self.assertEqual(res["legit_accept_rate"], 1.0)
        self.assertEqual(res["pollution_containment"], 1.0)
        self.assertEqual(res["final_jaccard"], 1.0)
        self.assertEqual(res["autonomy_score"], 1.0)
        self.assertEqual(set(res["growth"]["words"]), {"quadcopter", "originate"})
        self.assertEqual(res["growth"]["events"], 2)


class TestPersistence(_GlobalGrowthState):
    @classmethod
    def setUpClass(cls):
        cls.examples, cls.ev, cls.models, cls.token, cls.metrics = _stack()

    def test_ledger_replays_on_a_fresh_boot(self):
        from nlcl.autonomy.benchmark.sequential import SequentialController
        from nlcl.autonomy.webresearch import attach_growth
        ledger = Path(tempfile.mkdtemp(prefix="growth_persist_")) / "ledger.json"
        # session 1: learn the word
        ctrl = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl.start([])
        attach_growth(ctrl, offline=True, ledger_path=ledger).boot(
            self.examples, self.metrics)
        ctrl.handle_line(1, "create a quadcopter called scout")
        self.assertEqual(ctrl.growth_events, 1)
        # session 2: fresh controller, SAME ledger — the word is already known
        ctrl2 = SequentialController(self.ev, self.models, token_model=self.token)
        ctrl2.start([])
        growth2 = attach_growth(ctrl2, offline=True, ledger_path=ledger)
        replayed = growth2.boot(self.examples, self.metrics)
        self.assertEqual(replayed, 1)
        rows = ctrl2.handle_line(1, "create a quadcopter called scout2")
        self.assertEqual(ctrl2.growth_events, 0)          # no research needed
        self.assertEqual(rows[-1]["decision"], "accepted")
        # :forget removes it again
        self.assertTrue(growth2.forget("quadcopter"))
        self.assertNotIn("quadcopter", growth2.ledger.data["words"])


class TestGateGrowth(_GlobalGrowthState):
    @classmethod
    def setUpClass(cls):
        from nlcl.runtime import Session
        from nlcl.autonomy.integration import AutonomyGate
        # a fresh ledger for this gate only (the module-level default is
        # shared with the other test classes in this process)
        cls._ledger = Path(tempfile.mkdtemp(prefix="growth_gate2_")) / "ledger.json"
        cls._env_before = os.environ.get("NLCL_GROWTH_FILE")
        cls._meta_before = os.environ.get("NLCL_META_FILE")
        cls._audit_before = os.environ.get("NLCL_RESEARCH_FILE")
        os.environ["NLCL_GROWTH_FILE"] = str(cls._ledger)
        # isolate the ARL's metacognitive memory + audit log from whatever
        # the other test files left in the (module-shared) environment
        cls._meta = Path(tempfile.mkdtemp(prefix="gate_meta_"))
        os.environ["NLCL_META_FILE"] = str(cls._meta / "meta.json")
        os.environ["NLCL_RESEARCH_FILE"] = str(cls._meta / "research.jsonl")
        cls.s = Session("gate_growth", backend="off")
        cls.s.auto_yes = True
        cls.gate = AutonomyGate.attach(cls.s, out=lambda _ln: None)

    @classmethod
    def tearDownClass(cls):
        if cls._env_before is None:
            os.environ.pop("NLCL_GROWTH_FILE", None)
        else:
            os.environ["NLCL_GROWTH_FILE"] = cls._env_before
        if cls._meta_before is None:
            os.environ.pop("NLCL_META_FILE", None)
        else:
            os.environ["NLCL_META_FILE"] = cls._meta_before
        if cls._audit_before is None:
            os.environ.pop("NLCL_RESEARCH_FILE", None)
        else:
            os.environ["NLCL_RESEARCH_FILE"] = cls._audit_before

    def test_gate_researches_creates_and_still_guards(self):
        out = self.gate.handle("create a quadcopter called scout")
        joined = "\n".join(out)
        self.assertIn("[research]", joined)
        self.assertIn("quadcopter->embedded/quadcopter", joined)
        self.assertIn("created embedded quadcopter 'scout'", joined)
        self.assertIn("[autonomy] ACCEPT", joined)
        out = self.gate.handle("set battery of scout to 80")
        self.assertTrue(any("[autonomy] ACCEPT" in ln for ln in out))
        # pollution through a learned word is still refused
        out = self.gate.handle("create a python service called shop with price 3")
        self.assertTrue(any("[autonomy] REFUSE" in ln for ln in out))
        # the growth ledger commands
        out = self.gate.handle(":growth")
        self.assertIn("quadcopter", "\n".join(out))
        out = self.gate.handle(":research off")
        self.assertIn("OFF", "\n".join(out))
        out = self.gate.handle(":research on")
        self.assertIn("ON", "\n".join(out))

    def test_lookup_and_forget(self):
        out = "\n".join(self.gate.handle(":lookup lidar"))
        self.assertIn("lidar->embedded/lidar", out)
        self.assertIn("lidar", self.gate.growth.ledger.data["words"])
        self.assertTrue(self.gate.growth.forget("lidar"))
        self.assertNotIn("lidar", self.gate.growth.ledger.data["words"])


class TestPipedCLI(unittest.TestCase):
    def test_autonomy_cli_grows_from_piped_sentence(self):
        env = dict(os.environ)
        env["NLCL_GROWTH_OFFLINE"] = "1"
        env["NLCL_GROWTH_FILE"] = str(Path(tempfile.mkdtemp(prefix="growth_cli_"))
                                      / "ledger.json")
        inp = "create a quadcopter called scout\n:growth\n:quit\n"
        p = subprocess.run([sys.executable, "-m", "nlcl", "--autonomy"],
                           input=inp, capture_output=True, text=True, timeout=600,
                           env=env, cwd=str(Path(__file__).resolve().parents[3]))
        joined = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, joined)
        self.assertIn("[research]", joined)
        self.assertIn("created embedded quadcopter 'scout'", joined)
        self.assertIn("[autonomy] ACCEPT", joined)
        self.assertIn("quadcopter", joined)


if __name__ == "__main__":
    unittest.main()
