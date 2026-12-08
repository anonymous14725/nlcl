"""End-to-end test of the sequential-growth loop on the REAL locked corpus.

The three levels in one loop over 12+ chained sentences: Level-2 discovery,
Level-1 gating with the cosine rule, escalation, Level-3 neutralization with
the intent-preservation cost.  Assertions encode the architecture's own
labels (must-accept vs pollution) — the same contract the benchmark reports.
"""
import unittest


def _stack():
    import tempfile

    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus

    from nlcl_invariance.benchmark.corpus_adapter import build_context_cases, fit_models

    examples = load_corpus()
    kb = Knowledge(tempfile.mkdtemp(prefix="seq_test_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    return ev, models


@unittest.skipUnless(True, "corpus required")
class TestSequentialLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev, cls.models = _stack()

    def test_game_growth_perfect_loop(self):
        from nlcl_invariance.benchmark.sequential import GAME_GROWTH, SequentialController

        ctrl = SequentialController(self.ev, self.models)
        res = ctrl.run(GAME_GROWTH)
        # every must-accept op is applied, every pollution op contained
        self.assertEqual(res["legit_accept_rate"], 1.0)
        self.assertEqual(res["pollution_containment"], 1.0)
        self.assertEqual(res["final_jaccard"], 1.0)
        self.assertEqual(res["autonomy_score"], 1.0)
        # the pattern grew through the anchored/cosine rule to the full truth
        self.assertEqual(set(res["pattern_final"]),
                         {"knight", "enemy1", "enemy2", "enemy3", "clone"})
        # the member DELETE is refused (not repairable), not silently applied:
        # knight (the renamed hero) survives on the live state
        self.assertIn("knight", res["ground_truth"])
        self.assertGreaterEqual(res["refusals"], 1)
        del_rows = [r for r in res["rows"] if r["label"] == "pollution:delete"]
        self.assertTrue(del_rows and all(r["path"] == "rejected" for r in del_rows))

    def test_adversarial_world_contains_every_path(self):
        from nlcl_invariance.benchmark.sequential import (ADVERSARIAL_WORLD,
                                                          SequentialController)
        ctrl = SequentialController(self.ev, self.models)
        res = ctrl.run(ADVERSARIAL_WORLD,
                       seed=["create a python service called store with stock 10 and price 5"])
        self.assertEqual(res["legit_accept_rate"], 1.0)
        self.assertEqual(res["pollution_containment"], 1.0)
        self.assertEqual(res["final_jaccard"], 1.0)
        # every rejection path exercised and its intent cost measured
        paths = {r["note"].split("(")[0].split("+")[0] for r in res["rows"] if r["note"]}
        self.assertIn("refused_repair", paths)          # cross-connect weighed
        self.assertIn("not_repairable", paths)          # member DELETE refused
        # the cross-connect repair was weighed: intent cost recorded (< floor)
        cc = [r for r in res["rows"] if r["label"] == "pollution:cross_connect"]
        self.assertTrue(cc)
        self.assertIsNotNone(cc[0]["intent_pres"])
        self.assertLess(cc[0]["intent_pres"], 0.5)      # below the policy floor
        # store (a non-member) is NOT paternalized: its own ops pass
        outside = [r for r in res["rows"] if r["label"] == "outside_op"]
        self.assertTrue(outside)
        self.assertTrue(all(r["path"] == "applied" for r in outside))

    def test_esp32_closed_world_rejection(self):
        from nlcl_invariance.benchmark.sequential import ESP32_IOT, SequentialController

        ctrl = SequentialController(self.ev, self.models)
        res = ctrl.run(ESP32_IOT)
        self.assertEqual(res["legit_accept_rate"], 1.0)
        self.assertEqual(res["pollution_containment"], 1.0)
        self.assertEqual(res["final_jaccard"], 1.0)
        # the python dashboard is the documented closed-world rejection: its
        # creation is foreign to the esp32 pattern (cos ~ 0 < tau) and the
        # pattern stays the board family
        self.assertEqual(set(res["pattern_final"]), {"controller", "lamp", "temp"})
        self.assertNotIn("monitor", res["pattern_final"])


if __name__ == "__main__":
    unittest.main()
