"""User modules: written in English, trained, gated, then enabled - and never trusted before that."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from nlcl import lexicon
from nlcl import modules as modreg
from nlcl import usermod as um
from nlcl.runtime import Session

SENTENCES = [
    "a kind called valve with properties pressure and open",
    "valve is also called tap, faucet",
    "property pressure is also called psi",
    'for each valve write file valves/{ident}.json with "{props_json}"',
    'test "create a valves valve called v1 with pressure 5" expects v1.kind=valve, v1.pressure=5',
    'test "make a faucet called v2 in valves" expects v2.kind=valve',
    'test "create a valves valve called v3" expects v3.exists',
    'test "set the psi of v1 to 9" after "create a valves valve called v1" expects v1.pressure=9',
]


def session():
    s = Session("t", backend="off")
    s.interactive = False
    s.auto_yes = True
    return s


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="nlmods_")
        os.environ["NLCL_MODULES_DIR"] = self.dir

    def tearDown(self):
        um.PARAMS.clear()
        um.WORDS.clear()
        for n in list(lexicon.USER):
            um.deactivate(n)
        modreg._REGISTRY.pop("valves", None)
        os.environ.pop("NLCL_MODULES_DIR", None)
        shutil.rmtree(self.dir, ignore_errors=True)

    def spec(self) -> um.Spec:
        sp = um.Spec(name="valves", title="Valves")
        for s in SENTENCES:
            um.say(sp, s)
        return sp


class Authoring(Base):
    def test_sentences_build_the_spec(self):
        sp = self.spec()
        self.assertEqual(sp.kinds, {"valve": {"pressure": 0, "open": 0}})
        self.assertEqual(sp.kind_synonyms, {"valve": ["tap", "faucet"]})
        self.assertEqual(sp.prop_synonyms, {"pressure": ["psi"]})
        self.assertEqual(sp.outputs[0]["each"], "valve")
        self.assertEqual(len(sp.tests), 4)
        self.assertEqual(sp.tests[3]["context"], ["create a valves valve called v1"])

    def test_spec_is_a_readable_file_that_round_trips(self):
        sp = self.spec()
        again = um.Spec.from_toml(sp.to_toml())
        self.assertEqual(again.digest(), sp.digest())
        self.assertIn("[kinds.valve]", sp.to_toml())

    def test_unknown_sentence_explains_what_is_understood(self):
        with self.assertRaises(um.SpecError) as cm:
            um.say(self.spec(), "make it nicer")
        self.assertIn("a kind called", str(cm.exception))

    def test_valid_spec_has_no_errors(self):
        errs, _ = um.validate(self.spec())
        self.assertEqual(errs, [])


class Safety(Base):
    def test_cannot_redefine_words_nlcl_already_knows(self):
        sp = self.spec()
        sp.kind_synonyms["valve"].append("start")          # the lesson: start -> run broke "when started"
        sp.kind_synonyms["valve"].append("enemy")          # a kind of the game module
        errs, _ = um.validate(sp)
        self.assertTrue(any("'start'" in e for e in errs))
        self.assertTrue(any("'enemy'" in e for e in errs))

    def test_cannot_take_a_builtin_module_name(self):
        sp = self.spec()
        sp.name = "game"
        self.assertTrue(any("built-in" in e for e in um.validate(sp)[0]))

    def test_output_paths_and_templates_are_confined(self):
        for bad in ("../x.txt", "/etc/passwd", "a/../b", "C:\\x", "~/x", "a\\b"):
            sp = self.spec()
            sp.outputs = [{"path": bad, "each": "valve", "template": "x"}]
            self.assertTrue(any("output path" in e for e in um.validate(sp)[0]), bad)
        sp = self.spec()
        sp.outputs = [{"path": "ok.txt", "each": "valve", "template": "{__import__}"}]
        self.assertTrue(any("placeholder" in e for e in um.validate(sp)[0]))

    def test_a_hostile_entity_name_cannot_escape_the_output_folder(self):
        sp = self.spec()
        mod = um.DataModule(sp)
        from nlcl.ir import Entity
        from nlcl.modules.base import BuildContext
        e = Entity(id="e1", name="../../etc/passwd", domain="valves", kind="valve")
        ctx = BuildContext(system=None, domain="valves", entities=[e], channels=[], outdir=Path("."), project="p")
        paths = list(mod.generate(ctx))
        self.assertTrue(paths)
        for p in paths:
            self.assertNotIn("..", p.split("/"))
            self.assertFalse(p.startswith("/"))

    def test_templates_are_data_not_code(self):
        sp = self.spec()
        sp.outputs = [{"path": "x.txt", "each": "valve", "template": "{name} {__class__} __import__('os').system('x')"}]
        mod = um.DataModule(sp)
        from nlcl.ir import Entity
        from nlcl.modules.base import BuildContext
        e = Entity(id="e1", name="v1", domain="valves", kind="valve")
        out = mod.generate(BuildContext(system=None, domain="valves", entities=[e], channels=[], outdir=Path("."), project="p"))
        self.assertEqual(out["x.txt"], "v1 {__class__} __import__('os').system('x')")      # printed, never run


class Corpus(Base):
    def test_unique_deterministic_and_streaming(self):
        sp = self.spec()
        a = [r["text"] for r in um.corpus(sp, 3000, seed=5)]
        b = [r["text"] for r in um.corpus(sp, 3000, seed=5)]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3000)
        self.assertEqual(len({(r["text"], tuple(r["context"])) for r in um.corpus(sp, 3000, seed=5)}), 3000)

    def test_test_split_uses_phrasings_training_never_sees(self):
        sp = self.spec()
        rows = list(um.corpus(sp, 4000, seed=3))
        tr = {r["text"].split(" called ")[0].split(" ", 1)[0] for r in rows if r["split"] == "train"}
        self.assertTrue({r["split"] for r in rows} == {"train", "test"})
        self.assertFalse({r["text"] for r in rows if r["split"] == "train"} & {r["text"] for r in rows if r["split"] == "test"})
        self.assertTrue(tr)

    def test_one_million_sentences_become_tokens(self):
        from nlcl.tokens import Vocabulary
        sp = self.spec()
        with um.installed(sp):
            v = Vocabulary()
            v.register_domains(modreg.load_modules())
            st = um.tokenize_corpus(sp, 20_000, v)
        self.assertEqual(st["sentences"], 20_000)
        self.assertGreater(st["tokens"], 100_000)
        self.assertIn("NUMBER", st["token_classes"])


class WeightParameters(Base):
    """Regression: training used to keep only rewrite rules - the fitted weighting parameters were lost."""

    def test_module_params_apply_only_to_sentences_about_the_module(self):
        um.PARAMS["valves"] = {"coverage": 9.0}
        um.WORDS["valves"] = um.module_words(self.spec())
        base = {"coverage": 1.0, "other": 2.0}
        self.assertEqual(um.params_for("create a valves valve called a", base), {"coverage": 9.0, "other": 2.0})
        self.assertEqual(um.params_for("make a tap called b", base)["coverage"], 9.0)          # synonym word
        self.assertEqual(um.params_for("create a game enemy called e", base), base)           # not about the module
        from nlcl.ir import Entity, SystemState
        st = SystemState()
        st.entities["v1"] = Entity(id="v1", name="v1", domain="valves", kind="valve")
        self.assertEqual(um.params_for("make v1 bigger", base, st)["coverage"], 9.0)          # entity of the module

    def test_training_writes_params_and_the_gate_uses_them(self):
        s = session()
        s.handle(":module new valves")
        for sentence in SENTENCES:
            s.handle(":module say " + sentence)
        out = "\n".join(s.handle(":module train valves sentences=150 epochs=2 tokenize=1000 dev=100 noearly"))
        self.assertIn("weight parameters", out)
        f = um.module_path("valves") / "params.json"
        self.assertTrue(f.exists())
        overlay = json.loads(f.read_text())
        self.assertIsInstance(overlay, dict)
        res = um.gate(um.load_spec("valves"), um.module_path("valves"), dev_sentences=100)
        self.assertEqual(res["checks"]["params"]["overlay_keys"], len(overlay))


class Lifecycle(Base):
    def test_nothing_runs_before_training_testing_and_enabling(self):
        s = session()
        out = "\n".join(s.handle(":module new valves"))
        self.assertIn("created", out)
        for sentence in SENTENCES:
            s.handle(":module say " + sentence)
        self.assertIn("cannot be enabled", "\n".join(s.handle(":module enable valves")))
        self.assertIn("train first", "\n".join(s.handle(":module test valves")))
        self.assertNotIn("valves", modreg.load_modules())

    def test_full_cycle_then_edit_invalidates(self):
        s = session()
        s.handle(":module new valves")
        for sentence in SENTENCES:
            s.handle(":module say " + sentence)
        out = "\n".join(s.handle(":module train valves sentences=150 epochs=2 tokenize=2000 dev=150 noearly"))
        self.assertIn("epoch  2", out)
        self.assertIn("tokenized 2,000 sentences", out)
        out = "\n".join(s.handle(":module test valves"))
        self.assertIn("PASSED", out, out)
        self.assertIn("user tests      4/4", out)
        s.handle(":module enable valves")
        self.assertIn("valves", modreg.load_modules())
        out = "\n".join(s.handle("create a faucet called main in valves"))
        self.assertIn("created valves valve 'main'", out)
        s.handle("set the psi of main to 55")
        self.assertEqual(s.state.resolve("main").props["pressure"], 55)
        s.handle(":build")
        self.assertTrue(any(p.name == "main.json" for p in s.build_dir.rglob("main.json")))
        # a new process / session sees the enabled module (loaded from disk, spec hash checked)
        for n in list(lexicon.USER):
            um.deactivate(n)
        modreg._REGISTRY.clear()                 # what a fresh process starts with
        self.assertIn("valves", modreg.load_modules())
        # editing the spec after the pass makes the module stale and it is no longer loaded
        sp = um.load_spec("valves")
        sp.kinds["valve"]["flow"] = 0
        um.save_spec(sp)
        self.assertEqual(um.current_status(sp), "stale")
        modreg._REGISTRY.pop("valves", None)
        lexicon.USER.pop("valves", None)
        self.assertEqual(um.load_enabled(), [])
        self.assertNotIn("valves", modreg._REGISTRY)

    def test_gate_rejects_a_module_whose_tests_fail(self):
        sp = self.spec()
        sp.tests.append({"say": "create a valves valve called v9 with pressure 5", "context": [], "expect": ["v9.pressure=999"]})
        um.save_spec(sp)
        res = um.gate(sp, um.module_path("valves"), dev_sentences=100)
        self.assertFalse(res["passed"])
        self.assertTrue(any("v9.pressure" in r for r in res["reasons"]))

    def test_gate_rejects_too_few_tests(self):
        sp = self.spec()
        sp.tests = sp.tests[:1]
        um.save_spec(sp)
        res = um.gate(sp, um.module_path("valves"), dev_sentences=100)
        self.assertFalse(res["passed"])
        self.assertTrue(any("fewer than" in r for r in res["reasons"]))


if __name__ == "__main__":
    unittest.main()
