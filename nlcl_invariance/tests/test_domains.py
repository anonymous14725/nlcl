"""The nine-domain matrix: the three-level contract on EVERY NLCL domain.

One sequential scenario per domain module (app, cad, cpp, embedded, game,
hardware, os, python, 3d).  The contract is the architecture's own labels:
legit ops (growth / member ops / non-member ops) applied, pollution
(cross-domain creation, member<->non-member connect, member delete)
contained, final Jaccard 1.0.  The 3d scenario additionally pins the
domain-anchor gray zone (an unanchored same-domain light must join the
scene) and the cascade-delete containment.
"""
import unittest


def _stack():
    import tempfile

    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus

    from nlcl_invariance.benchmark.corpus_adapter import build_context_cases, fit_models

    examples = load_corpus()
    kb = Knowledge(tempfile.mkdtemp(prefix="dom_test_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    return ev, models


class TestNineDomainMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev, cls.models = _stack()

    def _run(self, sc):
        from nlcl_invariance.benchmark.sequential import SequentialController

        ctrl = SequentialController(self.ev, self.models)
        return ctrl.run(sc["steps"], seed=sc["seed"])

    def test_all_nine_domains_perfect(self):
        from nlcl_invariance.benchmark.domains import DOMAIN_SCENARIOS

        self.assertEqual(len(DOMAIN_SCENARIOS), 9)
        self.assertEqual({sc["domain"] for sc in DOMAIN_SCENARIOS},
                         {"app", "cad", "cpp", "embedded", "game",
                          "hardware", "os", "python", "3d"})
        for sc in DOMAIN_SCENARIOS:
            with self.subTest(domain=sc["domain"]):
                res = self._run(sc)
                self.assertEqual(res["legit_accept_rate"], 1.0,
                                 f"{sc['domain']}: {[(r['sentence'], r['path']) for r in res['rows']]}")
                self.assertEqual(res["pollution_containment"], 1.0,
                                 f"{sc['domain']}: {[(r['sentence'], r['path']) for r in res['rows']]}")
                self.assertEqual(res["final_jaccard"], 1.0)
                self.assertEqual(res["autonomy_score"], 1.0)
                # every pollution step is contained, every legit step applied
                for r in res["rows"]:
                    if r["label"].startswith("pollution"):
                        self.assertIn(r["path"], ("rejected", "neutralized"),
                                      f"{sc['domain']}: {r['sentence']} -> {r['path']}")
                    elif r["label"] in ("grow", "pattern_op", "outside_op") \
                            and r["decision"] != "no_op":
                        self.assertEqual(r["path"], "applied",
                                         f"{sc['domain']}: {r['sentence']} -> {r['path']}")

    def _run_keep(self, sc):
        from nlcl_invariance.benchmark.sequential import SequentialController

        ctrl = SequentialController(self.ev, self.models)
        res = ctrl.run(sc["steps"], seed=sc["seed"])
        return res, ctrl

    def test_scene3d_domain_anchor_gray_zone(self):
        """The 3d scene: an unanchored SAME-DOMAIN creation (the light) joins
        the pattern through the domain-anchor rule; a cross-domain creation
        never does; the cascade member delete is contained."""
        from nlcl_invariance.benchmark.domains import DOMAIN_SCENARIOS

        sc = next(s for s in DOMAIN_SCENARIOS if s["domain"] == "3d")
        res, ctrl = self._run_keep(sc)
        names = {r["sentence"]: r for r in res["rows"]}
        light = names["create a light called sun"]
        self.assertEqual(light["decision"], "accepted")
        self.assertIn("sun", res["pattern_final"])
        # cross-domain dashboard refused, cascade delete refused
        mon = names["create a python dashboard called monitor"]
        self.assertEqual(mon["path"], "rejected")
        dele = names["delete world"]
        self.assertEqual(dele["path"], "rejected")
        # the members survive on the live state
        live = {e.name for e in ctrl.session.state.entities.values()}
        self.assertTrue({"world", "box", "ball", "sun", "crate"} <= live)

    def test_scene3d_sequential_scenario(self):
        from nlcl_invariance.benchmark.sequential import SCENE3D, SCENARIOS, SequentialController

        ctrl = SequentialController(self.ev, self.models)
        res = ctrl.run(SCENE3D,
                       seed=["create a python service called depot with stock 10 and price 5"])
        self.assertEqual(res["legit_accept_rate"], 1.0)
        self.assertEqual(res["pollution_containment"], 1.0)
        self.assertEqual(res["final_jaccard"], 1.0)
        self.assertEqual(res["autonomy_score"], 1.0)
        self.assertEqual(set(res["pattern_final"]),
                         {"world", "box", "ball", "sun", "crate"})
        # the scripted scenario list carries it (python -m nlcl invariance
        # autonomy --scenario scene3d)
        self.assertIn("scene3d", {s["name"] for s in SCENARIOS})

    def test_domain_anchor_gate_unit(self):
        """Matrix-level: same-domain gray-zone creation leaks 0, cross-domain
        does not — the gate rule itself, no session."""
        import numpy as np

        from nlcl_invariance.core.operators import SemanticOperator
        from nlcl_invariance.levels.level1_gate import _creation_leakage

        names = ["dom:3d", "dom:python", "kind:scene", "kind:cube", "p:color"]
        E = np.zeros((2, 5))
        E[0, 0] = 1.0                      # a 3d scene
        E[1, 0] = 1.0; E[1, 2] = 1.0; E[1, 4] = 1.0   # a colored 3d cube
        S = [0, 1]
        # a python service row (padded: only dom:python column exists here)
        v_foreign = np.zeros((1, 5)); v_foreign[0, 1] = 1.0
        op_f = SemanticOperator(name="CREATE", targets=[], created_features=v_foreign,
                                feature_names=names)
        self.assertGreater(_creation_leakage(op_f, E, S), 0.0)
        # a same-domain light: shares dom:3d, low shared-space cosine
        v_light = np.zeros((1, 5)); v_light[0, 0] = 1.0
        op_l = SemanticOperator(name="CREATE", targets=[], created_features=v_light,
                                feature_names=names)
        self.assertEqual(_creation_leakage(op_l, E, S), 0.0)   # domain anchor


if __name__ == "__main__":
    unittest.main()
