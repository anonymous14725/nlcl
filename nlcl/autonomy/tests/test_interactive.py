"""Interactive autonomy loop: the exact scripted pipeline, one line at a time.

AutonomyREPL drives the SAME SequentialController the scripted scenarios use,
so the live experience is the benchmarked behavior — not a parallel demo.
"""
import os
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path

# hermetic: open-world growth runs against the offline seed cache and a
# throwaway ledger (never the network, never the repo directory)
os.environ.setdefault("NLCL_GROWTH_OFFLINE", "1")
os.environ.setdefault("NLCL_GROWTH_FILE",
                      str(Path(tempfile.mkdtemp(prefix="growth_repl_")) / "ledger.json"))


def _stack():
    from nlcl import modules as modreg
    from nlcl.knowledge import Knowledge
    from nlcl.learn import Evaluator, load_corpus
    from nlcl.autonomy.benchmark.corpus_adapter import build_context_cases, fit_models
    from nlcl.autonomy.core.token_tensor import fit_token_model

    examples = load_corpus()
    kb = Knowledge(tempfile.mkdtemp(prefix="int_test_kb_"), modreg.load_modules())
    ev = Evaluator(kb, cwd=None)
    cases = build_context_cases(examples, ev)
    models = fit_models(cases, "train")
    token, _vocab, _metrics = fit_token_model(cases, rank=8, epochs=60)
    return ev, models, token


class TestInteractiveLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev, cls.models, cls.token = _stack()

    def _repl(self, seed=None):
        from nlcl.autonomy.interactive import AutonomyREPL
        lines = []
        repl = AutonomyREPL(self.ev, self.models, token_model=self.token,
                            seed=seed, out=lines.append)
        return repl, lines

    def test_live_loop_matches_scripted_contract(self):
        """Grow ops pass, foreign creation + member delete are contained —
        the same contract the scripted scenarios assert."""
        repl, out = self._repl()
        repl.feed("create a game player called hero with health 100")
        self.assertEqual(repl.ctrl.rows[-1]["decision"], "accepted")
        repl.feed("set speed of hero to 20")
        self.assertEqual(repl.ctrl.rows[-1]["decision"], "accepted")
        self.assertGreaterEqual(len(repl.ctrl.S_ids), 1)   # pattern formed
        repl.feed("create 3 game enemies with health 30")
        self.assertEqual(repl.ctrl.rows[-1]["decision"], "accepted")
        repl.feed("create a python service called shop with price 3")
        self.assertIn(repl.ctrl.rows[-1]["path"], ("rejected", "neutralized"))
        self.assertNotIn("shop",
                         [e.name for e in repl.ctrl.session.state.entities.values()])
        repl.feed("delete hero")
        self.assertEqual(repl.ctrl.rows[-1]["path"], "rejected")
        self.assertIn("hero",
                      [e.name for e in repl.ctrl.session.state.entities.values()])
        # the world only changed through accepted ops
        names = {e.name for e in repl.ctrl.session.state.entities.values()}
        self.assertTrue({"hero", "enemy1", "enemy2", "enemy3"} <= names)
        self.assertNotIn("shop", names)
        # every row shows the intent cost when a repair was weighed
        weighed = [r for r in repl.ctrl.rows if r["intent_pres"] is not None]
        self.assertTrue(weighed)

    def test_outside_op_not_paternalized_live(self):
        """A non-member's own op passes the live gate (the gate protects S,
        not the whole world)."""
        repl, _ = self._repl(seed=["create a python service called store "
                                   "with stock 10 and price 5"])
        self.assertGreaterEqual(len(repl.ctrl.session.state.entities), 1)
        repl.feed("set stock of store to 20")
        self.assertEqual(repl.ctrl.rows[-1]["decision"], "accepted")

    def test_commands(self):
        repl, out = self._repl()
        repl.feed(":help")
        self.assertTrue(any(":metrics" in ln for ln in out))
        repl.feed("create a game player called hero with health 100")
        repl.feed(":state")
        self.assertTrue(any("hero" in ln for ln in out))
        repl.feed(":pattern")
        repl.feed(":history")
        repl.feed(":metrics")
        self.assertTrue(any("lines=" in ln for ln in out))
        repl.feed(":seed adversarial-world")
        self.assertGreaterEqual(len(repl.ctrl.session.state.entities), 1)
        repl.feed(":bogus")
        self.assertTrue(any("unknown command" in ln for ln in out))
        repl.feed(":reset")
        self.assertEqual(len(repl.ctrl.session.state.entities), 0)
        repl.feed(":quit")
        self.assertTrue(repl.done)

    def test_piped_cli_smoke(self):
        """`python -m nlcl invariance autonomy -i` end-to-end with piped stdin."""
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        inp = ("create a game player called hero with health 100\n"
               "create a python service called shop with price 3\n"
               ":metrics\n:quit\n")
        p = subprocess.run([sys.executable, "-m", "nlcl", "invariance", "autonomy", "-i"],
                           input=inp, capture_output=True, text=True, cwd=repo,
                           timeout=900)
        self.assertEqual(p.returncode, 0, p.stderr[-1000:])
        self.assertIn("ACCEPT", p.stdout)
        self.assertIn("REFUSE", p.stdout)
        self.assertIn("lines=2", p.stdout)


if __name__ == "__main__":
    unittest.main()
