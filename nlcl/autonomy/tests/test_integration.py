"""The three-level gate inside the MAIN nlcl session (`python -m nlcl --autonomy`).

AutonomyGate wraps the user's own Session: state-changing ops go through the
same SequentialController the benchmark scores; everything else (meta ops,
`:` commands) falls through to native handling.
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
                      str(Path(tempfile.mkdtemp(prefix="growth_gate_")) / "ledger.json"))


def _session():
    from nlcl.runtime import Session
    s = Session("gate_test", backend="off")
    s.auto_yes = True
    return s


def _gate(session):
    from nlcl.autonomy.integration import AutonomyGate
    lines = []
    return AutonomyGate.attach(session, out=lines.append), lines


class TestAutonomyGateInSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = _session()
        cls.gate, cls.boot = _gate(cls.s)

    def test_accepted_ops_show_native_output_and_verdict(self):
        out = self.gate.handle("create a game player called hero with health 100")
        self.assertTrue(any("created game player 'hero'" in ln for ln in out))
        self.assertTrue(any("[autonomy] ACCEPT" in ln for ln in out))
        out = self.gate.handle("set speed of hero to 20")
        self.assertTrue(any("speed" in ln for ln in out))

    def test_pollution_refused_world_unchanged(self):
        out = self.gate.handle("create a python service called shop with price 3")
        self.assertTrue(any("[autonomy] REFUSE" in ln for ln in out))
        self.assertIn("refused_repair", " ".join(out))
        self.assertNotIn("shop", self.s.state.entities and
                         [e.name for e in self.s.state.entities.values()])
        out = self.gate.handle("delete hero")
        self.assertTrue(any("[autonomy] REFUSE" in ln for ln in out))
        self.assertIn("hero", [e.name for e in self.s.state.entities.values()])

    def test_meta_and_commands_fall_through_natively(self):
        # SHOW is not a state action: native path, no verdict line
        out = self.gate.handle("show the state")
        joined = " ".join(out)
        self.assertIn("hero", joined)
        self.assertNotIn("[autonomy]", joined)
        # gate's own commands
        self.assertTrue(any("|S|=" in ln for ln in self.gate.handle(":pattern")))
        self.assertTrue(any("lines=" in ln for ln in self.gate.handle(":metrics")))
        # native session commands still work
        out = self.gate.handle(":state")
        self.assertTrue(any("hero" in ln for ln in out))

    def test_pattern_grows_through_the_gate(self):
        self.gate.handle("create 3 game enemies with health 30")
        names = {e.name for e in self.s.state.entities.values()}
        self.assertTrue({"hero", "enemy1", "enemy2", "enemy3"} <= names)
        self.assertGreaterEqual(len(self.gate.ctrl.S_ids), 4)

    def test_quit_raises_eof(self):
        with self.assertRaises(EOFError):
            self.gate.handle(":quit")


class TestCLIAutonomyFlag(unittest.TestCase):
    def test_piped_cli(self):
        """`python -m nlcl --autonomy` end-to-end: native output + gate verdicts."""
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        inp = ("create a game player called hero with health 100\n"
               "create a python service called shop with price 3\n"
               ":metrics\n:quit\n")
        p = subprocess.run([sys.executable, "-m", "nlcl", "--autonomy"],
                           input=inp, capture_output=True, text=True, cwd=repo,
                           timeout=900)
        self.assertEqual(p.returncode, 0, p.stderr[-1000:])
        self.assertIn("created game player 'hero'", p.stdout)
        self.assertIn("[autonomy] ACCEPT", p.stdout)
        self.assertIn("[autonomy] REFUSE", p.stdout)
        self.assertNotIn("'shop'", p.stdout.replace("called shop", ""))


if __name__ == "__main__":
    unittest.main()
