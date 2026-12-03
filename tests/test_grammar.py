"""Grammar-graph layer tests: bench/GRAMMAR_HOLDOUT.md + generalization + controls.

The holdout sentences were fixed BEFORE the grammar rules were written
(pre-registered); the generalization sentences were NOT - they check that the
rules really are over word classes, not over the holdout wording.
Grammar-off controls prove the pattern layer's behaviour is unchanged.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlcl import grammar  # noqa: E402
from nlcl.ir import SystemState  # noqa: E402
from nlcl.parser import RuleParser  # noqa: E402
from nlcl.runtime import Session  # noqa: E402
from nlcl.shell import ShellParser  # noqa: E402
from nlcl.tokens import Vocabulary  # noqa: E402
from nlcl.interpreter import Interpreter  # noqa: E402


def parser_with_state(*create_lines):
    p = RuleParser(Vocabulary(None), __import__("nlcl.modules", fromlist=["load_modules"]).load_modules())
    st = SystemState()
    interp = Interpreter(st)
    for ln in create_lines:
        for op in p.parse(ln, st).ops:
            interp.apply(op)
    return p, st


class GrammarLayerOn(unittest.TestCase):
    """bench/GRAMMAR_HOLDOUT.md: every holdout sentence parses to its expected IR."""

    def setUp(self):
        grammar.ENABLED = True
        self.p, self.st = parser_with_state(
            "create a hero called knight with health 10 speed 5",
            "create a lamp called lamp",
            "create a tank called t1 with armor 4",
        )

    def tearDown(self):
        grammar.ENABLED = True

    def one(self, text):
        r = self.p.parse(text, self.st)
        self.assertFalse(r.errors, f"{text}: {r.errors}")
        self.assertTrue(r.ops, f"{text}: no ops")
        return r.ops

    def test_h1_modal_adj(self):
        op, = self.one("knight wants to be fast")
        self.assertEqual((op.action, op.target), ("SET", "knight"))
        self.assertEqual(op.props["__fuzzy__"], [["fast", None, None]])

    def test_h2_modal_adj_hedge(self):
        op, = self.one("the lamp wants to be a bit brighter")
        self.assertEqual((op.action, op.target), ("SET", "lamp"))
        self.assertEqual(op.props["__relative__"], [["brighter", "a bit", None, None]])

    def test_h3_modal_comparative(self):
        op, = self.one("knight needs to become stronger")
        self.assertEqual(op.props["__relative__"], [["stronger", None, None, None]])

    def test_h4_possessive_modal(self):
        op, = self.one("knight's health wants to be 5")
        self.assertEqual((op.action, op.target, op.props), ("SET", "knight", {"health": 5}))

    def test_h5_possessive_modal_equal(self):
        op, = self.one("knight's speed needs to equal 7")
        self.assertEqual((op.action, op.target, op.props), ("SET", "knight", {"speed": 7}))

    def test_h6_of_modal(self):
        op, = self.one("the speed of knight needs to be 6")
        self.assertEqual((op.action, op.target, op.props), ("SET", "knight", {"speed": 6}))

    def test_h6b_of_modal_reach(self):
        op, = self.one("the armor of t1 needs to reach 9")
        self.assertEqual((op.action, op.target, op.props), ("SET", "t1", {"armor": 9}))

    def test_h7_dub(self):
        op, = self.one("dub it knight")
        self.assertEqual((op.action, op.target, op.name), ("RENAME", None, "knight"))

    def test_h8_known_as(self):
        op, = self.one("knight is known as sir")
        self.assertEqual((op.action, op.target, op.name), ("RENAME", "knight", "sir"))

    def test_h9_boost(self):
        op, = self.one("boost knight health by 5")
        self.assertEqual(op.props["__act__"], {"op": "add", "prop": "health", "value": "5"})

    def test_h10_cut(self):
        op, = self.one("cut knight health by 5")
        self.assertEqual(op.props["__act__"], {"op": "add", "prop": "health", "value": "-5"})

    def test_h11_h14_condition_motion(self):
        for sent, cond in [("when health falls under 2, destroy it", "health < 2"),
                           ("when health dips below 2, destroy it", "health < 2"),
                           ("when health goes under 3, destroy it", "health < 3"),
                           ("when health sinks below 1, destroy it", "health < 1")]:
            op, = self.one(sent)
            self.assertEqual(op.action, "BEHAVIOR", sent)
            self.assertEqual(op.behavior["if"], cond, sent)
            self.assertEqual(op.behavior["do"], [{"op": "destroy"}], sent)

    def test_action_slow_down(self):
        op, = self.one("when speed climbs above 8, slow it down")
        self.assertEqual(op.behavior["if"], "speed > 8")
        self.assertEqual(op.behavior["do"][0]["prop"], "speed")
        self.assertEqual(op.behavior["do"][0]["value"], "-20")

    def test_rename_via_goes_by(self):
        op, = self.one("knight goes by the name of paladin")
        self.assertEqual((op.action, op.name), ("RENAME", "paladin"))


class GrammarGeneralization(unittest.TestCase):
    """Sentences NOT in the holdout: same word classes, different words.

    If these fail, the rules memorised the holdout wording instead of the classes."""

    def setUp(self):
        grammar.ENABLED = True
        self.p, self.st = parser_with_state(
            "create a hero called knight with health 10 speed 5",
            "create a fan called fan with speed 3",
            "create a tank called t1 with armor 4",
        )

    def tearDown(self):
        grammar.ENABLED = True

    def one(self, text):
        r = self.p.parse(text, self.st)
        self.assertFalse(r.errors, f"{text}: {r.errors}")
        self.assertTrue(r.ops, f"{text}: no ops")
        return r.ops

    def test_unseen_hedge(self):
        op, = self.one("the fan wants to be a wee bit quieter")
        self.assertEqual(op.props["__relative__"], [["quieter", "a bit", None, None]])

    def test_unseen_modal_be(self):
        op, = self.one("knight must stay very strong")
        self.assertEqual(op.props["__fuzzy__"], [["strong", "very", None]])
        op, = self.one("knight ought to get slightly faster")
        self.assertEqual(op.props["__relative__"], [["faster", "slightly", None, None]])
        op, = self.one("fan needs to remain slow")
        self.assertEqual(op.props["__fuzzy__"], [["slow", None, None]])

    def test_unseen_possessive(self):
        op, = self.one("t1's armor wants to become 12")
        self.assertEqual((op.target, op.props), ("t1", {"armor": 12}))

    def test_unseen_arithmetic(self):
        op, = self.one("bump t1 armor by 2")
        self.assertEqual(op.props["__act__"], {"op": "add", "prop": "armor", "value": "2"})
        op, = self.one("slash knight speed by 2")
        self.assertEqual(op.props["__act__"], {"op": "add", "prop": "speed", "value": "-2"})
        op, = self.one("trim the fan speed by 30")
        self.assertEqual((op.target, op.props["__act__"]["prop"]), ("fan", "speed"))

    def test_unseen_condition(self):
        op, = self.one("when armor sinks under 2, destroy it")
        self.assertEqual(op.behavior["if"], "armor < 2")
        op, = self.one("when speed climbs above 8, speed it up")
        self.assertEqual(op.behavior["if"], "speed > 8")
        self.assertEqual(op.behavior["do"][0]["value"], "20")


class GrammarControls(unittest.TestCase):
    """Zero-regression: the pattern layer's own readings are untouched.

    Parsed with the grammar on and off, ops must be identical (and none of the
    holdout mis-parses may appear)."""

    CONTROLS = [
        "make knight fast",
        "set knight health to 5",
        "rename knight to sir",
        "add 5 to knight health",
        "increase knight health by 5",
        "decrease knight health by 2",
        "knight needs to be fast",
        "knight has to be very strong",
        "when health drops below 2, destroy it",
        "when health is below 3, destroy it",
        "make the lamp a bit brighter",
        "make a tank called t9",
        "set the color of knight to red",
    ]

    def setUp(self):
        self.p, self.st = parser_with_state("create a hero called knight with health 10 speed 5",
                                            "create a lamp called lamp")

    def _ops(self, text):
        r = self.p.parse(text, self.st)
        return [(o.action, o.target, o.name, o.parent, dict(o.props or {}),
                 getattr(o, "behavior", None)) for o in r.ops]

    def test_identical_with_and_without_grammar(self):
        for text in self.CONTROLS:
            grammar.ENABLED = False
            without = self._ops(text)
            grammar.ENABLED = True
            with_g = self._ops(text)
            self.assertEqual(without, with_g, f"grammar changed the reading of '{text}'")

    def test_gap_reproduced_without_grammar(self):
        """The documented gap is real: with the grammar off, the holdout family
        mis-parses (fake 'wants' property). This is why the layer exists."""
        grammar.ENABLED = False
        try:
            r = self.p.parse("knight wants to be fast", self.st)
            op = r.ops[0]
            self.assertEqual(op.action, "SET")
            self.assertIn("wants", op.props)            # the fake-property mis-parse
            r = self.p.parse("knight's health wants to be 5", self.st)
            self.assertIn("health_wants", r.ops[0].props)
            r = self.p.parse("when health falls under 2, destroy it", self.st)
            self.assertEqual(r.ops[0].behavior["if"], "health_falls < 2")
        finally:
            grammar.ENABLED = True


class GrammarShell(unittest.TestCase):
    def setUp(self):
        grammar.ENABLED = True
        self.sp = ShellParser()

    def tearDown(self):
        grammar.ENABLED = True

    def test_novel_create_verbs(self):
        for sent, intent, path in [("produce a folder called logs", "make_dir", "logs"),
                                   ("generate a file called out.txt", "make_file", "out.txt"),
                                   ("establish a directory named data", "make_dir", "data")]:
            r = self.sp.parse(sent)
            self.assertIsNotNone(r, sent)
            self.assertEqual((r[0].props["intent"], r[0].props["path"]), (intent, path), sent)

    def test_control_unchanged(self):
        for sent, intent in [("make a folder called logs", "make_dir"), ("make a file called x.txt", "make_file")]:
            grammar.ENABLED = False
            without = self.sp.parse(sent)[0].props
            grammar.ENABLED = True
            with_g = self.sp.parse(sent)[0].props
            self.assertEqual(without, with_g, sent)
            self.assertEqual(without["intent"], intent)

    def test_non_create_verb_still_rejected(self):
        self.assertIsNone(self.sp.parse("produce a sandwich called lunch"))


class GrammarUnits(unittest.TestCase):
    def test_wordish_key(self):
        for k in ("wants", "health_wants", "boost_health_by", "known", "dub", "speed_needs", "boost", "trim"):
            self.assertTrue(grammar.wordish_key(k), k)
        for k in ("health", "speed", "knight_fast", "armor", "threshold", "fan_speed"):
            self.assertFalse(grammar.wordish_key(k), k)

    def test_modal_value(self):
        self.assertTrue(grammar.modal_value("needs to reach 9"))
        self.assertTrue(grammar.modal_value("wants to be fast"))
        self.assertFalse(grammar.modal_value("needs to reach 9", ) if False else grammar.modal_value("Go"))
        self.assertFalse(grammar.modal_value(10))

    def test_cond_motion_requires_comparator_value(self):
        self.assertEqual(grammar.cond_motion(" the hero goes under a bridge "), " the hero goes under a bridge ")
        self.assertEqual(grammar.cond_motion(" health falls under 2 "), " health under 2 ")

    def test_constrain_learning(self):
        ok, refused = grammar.constrain([(["silence"], ["delete"]), (["slay"], ["destroy"]),
                                         (["quicker"], ["fast"]), (["hp"], ["health"]),
                                         (["make it go away"], ["delete it"]),          # sentence fragment
                                         (["thing"], ["health", "value"])])              # multi-word target
        self.assertEqual(ok, [(["silence"], ["delete"]), (["slay"], ["destroy"]),
                              (["quicker"], ["fast"]), (["hp"], ["health"])])
        self.assertEqual(refused, [(["make it go away"], ["delete it"]), (["thing"], ["health", "value"])])


class GrammarCrossDomain(unittest.TestCase):
    """The same grammar reading flows into python / app code generation."""

    def _session(self, name):
        tmp = tempfile.mkdtemp(prefix="nlcl_gtest_")
        return Session(name, backend="off", vocab_path=os.path.join(tmp, "vocab.json"),
                       outdir=os.path.join(tmp, "build"))

    def test_python_value(self):
        s = self._session("py")
        for ln in ["use python", "create a counter called counter with value 0",
                   "the value of counter wants to be 10", "build and run it"]:
            s.handle(ln)
        self.assertEqual(s.state.resolve("counter").props["value"], 10)

    def test_app_text(self):
        s = self._session("app")
        for ln in ["use app", "create a button called button", "the button text needs to become 'Go'", "build it"]:
            s.handle(ln)
        self.assertEqual(s.state.resolve("button").props["text"], "Go")


if __name__ == "__main__":
    unittest.main()
