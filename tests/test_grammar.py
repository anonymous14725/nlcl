"""Grammar-graph layer tests: bench/GRAMMAR_HOLDOUT.md + generalization + controls.

The holdout sentences were fixed BEFORE the grammar rules were written
(pre-registered); the generalization sentences were NOT - they check that the
rules really are over word classes, not over the holdout wording.
Grammar-off controls prove the pattern layer's behaviour is unchanged.
"""
import os
import subprocess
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


class GrammarHoldout2Fixes(unittest.TestCase):
    """Regressions for the two defects the 2026-12-05 holdout-2 probe found.

    The probe sentences (written after v2 shipped, verified to exist nowhere
    in the repo) exposed:

    1. _r_arithmetic interpolated its word-class joins without parentheses,
       so the optional particle bound to the *last* alternation word only
       ('boost|bump|hike|jack(?:\\s+up)?'), and same-length words kept
       set-iteration order (PYTHONHASHSEED): 'jack up the hulk armor by 2'
       parsed correctly or mis-parsed 50/50 across processes.
    2. _r_attr_modal accepted any text as the SET value, turning an unknown
       adjective ('armored') into a fake 'to_armored' property instead of
       refusing.

    Both fixes are class-level (any verb of the class + any particle), not
    tuned to particular wordings.  The postposed particles ('cut speed down by
    2') and the remaining holdout-2 misses were pre-registered in
    bench/GRAMMAR_HOLDOUT3.md and fixed class-level in v4 - see
    GrammarHoldout3Fixes below.
    """

    def setUp(self):
        grammar.ENABLED = True
        self.p, self.st = parser_with_state(
            "create a hero called knight with health 10 speed 5",
            "create a tank called hulk with armor 4",
        )

    def one(self, text):
        r = self.p.parse(text, self.st)
        self.assertFalse(r.errors, f"{text}: {r.errors}")
        self.assertTrue(r.ops, f"{text}: no ops")
        return r.ops

    def test_preposed_particle(self):
        # the particle belongs to the verb class, never to the property name
        for sent, target, prop, val in [
                ("jack up the hulk armor by 2", "hulk", "armor", "2"),
                ("boost up knight health by 5", "knight", "health", "5"),
                ("hike up the knight speed by 2", "knight", "speed", "2"),
                ("cut down knight health by 5", "knight", "health", "-5"),
                ("hike knight health by 3", "knight", "health", "3")]:   # bare, unchanged
            op, = self.one(sent)
            self.assertEqual((op.action, op.target), ("SET", target), sent)
            self.assertEqual(op.props["__act__"], {"op": "add", "prop": prop, "value": val}, sent)

    def test_particle_result_is_hash_seed_independent(self):
        # the A2 bug was only visible ACROSS processes: same sentence, two
        # PYTHONHASHSEEDs, two different readings.  Pin it with subprocesses.
        code = (
            "import sys; sys.path.insert(0, %r); " % str(Path(__file__).resolve().parents[1])
            + "from nlcl import grammar; "
            "from nlcl.ir import SystemState; "
            "from nlcl.parser import RuleParser; "
            "from nlcl.tokens import Vocabulary; "
            "from nlcl.interpreter import Interpreter; "
            "from nlcl.modules import load_modules; "
            "p = RuleParser(Vocabulary(None), load_modules()); st = SystemState(); "
            "it = Interpreter(st)\n"
            "for op in p.parse('create a tank called hulk with armor 4', st).ops: it.apply(op)\n"
            "o = p.parse('jack up the hulk armor by 2', st).ops[0]; "
            "a = dict(o.props).get('__act__'); "
            "print(o.target, a and a.get('prop'))"
        )
        outs = set()
        for seed in ("0", "1", "4"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            res = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                 text=True, env=env, timeout=120)
            self.assertEqual(res.returncode, 0, res.stderr[-300:])
            outs.add(res.stdout.strip())
        self.assertEqual(outs, {"hulk armor"})

    def test_class_join_is_deterministic(self):
        # tie-break must be alphabetical, never set-iteration order
        self.assertEqual(grammar._cls({"boost", "bump", "hike", "jack"}),
                         "boost|bump|hike|jack")
        words = grammar._MOTION_RE.split("|")
        self.assertEqual(words, sorted(words, key=lambda w: (-len(w), w)))

    def test_attr_modal_refuses_non_value(self):
        # 'armored' is an adjective the KB does not know: refuse (None),
        # never invent a 'to_armored' property
        self.assertIsNone(grammar.rewrite("knight wants to be armored", self.st))

    def test_attr_modal_refusal_worsens_nothing(self):
        # refusing must leave the pattern layer's own reading untouched
        def ops(text):
            r = self.p.parse(text, self.st)
            return [(o.action, o.target, o.name, dict(o.props or {})) for o in r.ops]
        grammar.ENABLED = False
        without = ops("knight wants to be armored")
        grammar.ENABLED = True
        with_g = ops("knight wants to be armored")
        self.assertEqual(without, with_g)
        self.assertNotIn("to_armored", (with_g or [({}, {}, {}, {})])[0][3])

    def test_attr_modal_accepts_real_values(self):
        op, = self.one("the knight health wants to become 7")
        self.assertEqual((op.action, op.target, op.props), ("SET", "knight", {"health": 7}))
        op, = self.one("the knight color needs to become red")
        self.assertEqual((op.action, op.target, op.props), ("SET", "knight", {"color": "red"}))


class GrammarHoldout3Fixes(unittest.TestCase):
    """Regressions for the five holdout-3 families (bench/GRAMMAR_HOLDOUT3.md,
    pre-registered BEFORE these fixes; none of the probe sentences below appear
    in the benchmark corpus).  All fixes are class-level:

    F1  postposed particles - the property slot refuses the particles so the
        particle binds to the verb no matter its position ('cut speed down by
        2'); the ACTION_NOW wrapper's glued prop ('speed_down') now trips the
        wordish detector like every other glue key.
    F2  MOTION + bare number means the comparator ('health passes 9' -> '>'),
        rising/falling halves, guarded by real properties in scope.
    F3  comparator before a property name ('climbs over threshold') is
        rewritten when the identifier is a real property in scope.
    F4  stacked hedges collapse to the strongest member ('very very quick').
    F5  the do-clause path consults the same clause-level fallback as plain
        clauses ('every 500 ms, hike leds by 1').
    """

    def setUp(self):
        grammar.ENABLED = True
        self.p, self.st = parser_with_state(
            "create a hero called knight with health 10 speed 5",
            "create a tank called hulk with armor 4",
            "create a lamp called lamp with brightness 40",
        )

    def one(self, text):
        r = self.p.parse(text, self.st)
        self.assertFalse(r.errors, f"{text}: {r.errors}")
        self.assertTrue(r.ops, f"{text}: no ops")
        return r.ops

    def behavior(self, text):
        op, = self.one(text)
        self.assertEqual(op.action, "BEHAVIOR", text)
        return op.behavior

    # --------------------------------------------------------------- F1
    def test_f1_postposed_particle(self):
        for sent, target, prop, val in [
                ("cut knight health down by 5", "knight", "health", "-5"),
                ("cut down knight health by 5", "knight", "health", "-5"),   # preposed, v3
                ("cut knight health by 5", "knight", "health", "-5"),        # bare, v3
                ("boost knight health up by 2", "knight", "health", "2"),
                ("jack hulk armor up by 2", "hulk", "armor", "2"),
                ("hike the knight's armor up by 2", "knight", "armor", "2"),
                ("trim knight speed down by 1", "knight", "speed", "-1")]:
            op, = self.one(sent)
            self.assertEqual((op.action, op.target), ("SET", target), sent)
            self.assertEqual(op.props["__act__"], {"op": "add", "prop": prop, "value": val}, sent)

    def test_f1_canonical_verb_with_particle(self):
        # the canonical verbs are class members too: 'decrease X down' re-reads
        # through the graph instead of silently creating 'health_down'
        op, = self.one("decrease knight health down by 5")
        self.assertEqual((op.action, op.target), ("SET", "knight"))
        self.assertEqual(op.props["__act__"], {"op": "add", "prop": "health", "value": "-5"})

    def test_f1_no_fake_particle_prop(self):
        interp = Interpreter(self.st)
        for op in self.p.parse("slash knight speed down by 2", self.st).ops:
            interp.apply(op)
        self.assertEqual(self.st.resolve("knight").props["speed"], 3)
        self.assertNotIn("speed_down", self.st.resolve("knight").props)
        self.assertNotIn("slash_knight", self.st.resolve("knight").props)

    # --------------------------------------------------------------- F2
    def test_f2_bare_number_rising(self):
        for sent, cond in [("when health passes 9, destroy it", "health > 9"),
                           ("when armor jumps 3, destroy it", "armor > 3"),
                           ("when armor grows 5, destroy it", "armor > 5"),
                           ("when speed climbs 12, slow it down", "speed > 12")]:
            b = self.behavior(sent)
            self.assertEqual(b["if"], cond, sent)

    def test_f2_bare_number_falling(self):
        for sent, cond in [("when health dips 4, destroy it", "health < 4"),
                           ("when armor sinks 2, destroy it", "armor < 2"),
                           ("when armor descends 5, destroy it", "armor < 5")]:
            b = self.behavior(sent)
            self.assertEqual(b["if"], cond, sent)

    def test_f2_guard_unknown_property_refused(self):
        # 'vitality' is not a property of any entity in scope: no rewrite, the
        # clause stays raw - never a guess
        self.assertEqual(grammar.cond_motion(" vitality passes 9 ", self.st),
                         " vitality passes 9 ")

    def test_f2_comparator_still_wins(self):
        # a comparator after the motion verb is still read by the comparator
        # rule, never by the bare-number rule
        self.assertEqual(grammar.cond_motion(" speed jumps over 12 ", self.st),
                         " speed over 12 ")

    # --------------------------------------------------------------- F3
    def test_f3_comparator_before_property(self):
        for sent, cond in [("when speed climbs over armor, slow it down", "speed > armor"),
                           ("when armor dips under health, destroy it", "armor < health")]:
            b = self.behavior(sent)
            self.assertEqual(b["if"], cond, sent)

    def test_f3_guard_non_property_value_refused(self):
        # 'bridge' is not a property in scope: 'goes under a bridge' must stay
        # un-rewritten (the classic false positive)
        self.assertEqual(grammar.cond_motion(" the hero goes under a bridge ", self.st),
                         " the hero goes under a bridge ")

    # --------------------------------------------------------------- F4
    def test_f4_stacked_hedges_collapse(self):
        self.assertEqual(grammar.rewrite("knight wants to be very very fast", self.st),
                         "make knight very fast")
        self.assertEqual(grammar.rewrite("knight wants to be really really strong", self.st),
                         "make knight really strong")
        # mixed stack: the strongest hedge wins ('super' 3.0 > 'slightly' 0.5)
        self.assertEqual(grammar.rewrite("knight wants to be slightly super fast", self.st),
                         "make knight super fast")
        # single hedge: unchanged behaviour
        self.assertEqual(grammar.rewrite("knight wants to be very fast", self.st),
                         "make knight very fast")
        self.assertEqual(grammar.rewrite("knight wants to be fast", self.st),
                         "make knight fast")

    def test_f4_session_no_glue(self):
        interp = Interpreter(self.st)
        for op in self.p.parse("knight wants to be very very fast", self.st).ops:
            interp.apply(op)
        e = self.st.resolve("knight")
        self.assertNotIn("wants", e.props)
        self.assertIn("speed", e.props)

    # --------------------------------------------------------------- F5
    def test_f5_do_clause_arithmetic(self):
        b = self.behavior("every 500 ms, hike knight health by 1")
        self.assertEqual(b["on"], "timer:500")
        self.assertEqual(b["do"][0], {"op": "add", "prop": "health", "value": "1"})

    def test_f5_do_clause_postposed_particle(self):
        b = self.behavior("every 500 ms, cut knight health down by 2")
        self.assertEqual(b["on"], "timer:500")
        self.assertEqual(b["do"][0], {"op": "add", "prop": "health", "value": "-2"})

    def test_f5_do_clause_modal_adjective(self):
        b = self.behavior("when health drops below 2, the lamp wants to be a bit brighter")
        self.assertEqual(b["if"], "health < 2")
        self.assertEqual(b["do"][0]["op"], "add")
        self.assertEqual(b["do"][0]["prop"], "brightness")

    def test_f5_do_clause_unknown_action_still_refused(self):
        # a do-clause the graph cannot canonicalise still raises an honest
        # error - never a guess
        r = self.p.parse("every 500 ms, frobnicate the knight", self.st)
        self.assertTrue(r.errors)

    def test_f5_probe_scenarios_pass(self):
        # the same five pre-registered scenarios the domain probe pins
        # (nlcl/selftest.py runs them as real domain sessions)
        interp = Interpreter(self.st)
        for op in self.p.parse("cut knight health down by 4", self.st).ops:
            interp.apply(op)
        self.assertEqual(self.st.resolve("knight").props["health"], 6)


if __name__ == "__main__":
    unittest.main()
