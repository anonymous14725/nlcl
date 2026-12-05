"""SOLVE action tests: the array layer (APL subset), the logic layer (Prolog)
and the mixed route.  Offline, stdlib unittest only.

    python -m unittest tests.test_solve
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlcl import minipl                                   # noqa: E402
from nlcl import solver as solvermod                       # noqa: E402
from nlcl.ir import Op                                    # noqa: E402
from nlcl.parser import RuleParser                        # noqa: E402
from nlcl.runtime import Session                          # noqa: E402
from nlcl.tokens import Vocabulary                        # noqa: E402


def session():
    tmp = tempfile.mkdtemp(prefix="nlcl_test_")
    return Session("t", backend="off", vocab_path=os.path.join(tmp, "vocab.json"),
                   outdir=os.path.join(tmp, "build"))


def run(s, *lines):
    out = []
    for ln in lines:
        out += s.handle(ln)
    return "\n".join(out)


class MiniAPLTests(unittest.TestCase):
    """The array kernel itself."""

    def _t(self, src, want):
        got = minipl.evaluate(src)
        self.assertEqual(got, want, f"{src}: got {got!r}, want {want!r}")

    def test_kernel_basics(self):
        self._t("⍳5", [1, 2, 3, 4, 5])
        self._t("10+1 2 3", [11, 12, 13])
        self._t("2×3+4", 14)                       # right-to-left, no precedence
        self._t("+/(⍳10)*2", 385)
        self._t("×/3 4 5", 60)
        self._t("(+/3 5 8)÷⍴3 5 8", [16 / 3])
        self._t("2 3⍴⍳6", [[1, 2, 3], [4, 5, 6]])
        self._t("+/2 3⍴⍳6", [5, 7, 9])
        self._t("7|19", 5)

    def test_bad_input(self):
        for bad in ("", "(2+3", "2 3 +", "⍳-1", "1 2 + 3 4 5"):
            with self.assertRaises(ValueError):
                minipl.evaluate(bad)


class QuestionParseTests(unittest.TestCase):
    """English question frames -> SOLVE ops."""

    def _op(self, text):
        s = session()
        pr = s.rules.parse(text, s.state)
        return pr.ops[0] if pr.ops else None

    def test_array_frames(self):
        op = self._op("what is the sum of the first 10 squares")
        self.assertEqual((op.action, op.kind, op.text), ("SOLVE", "array", "+/(⍳10)*2"))
        op = self._op("what is the average of 2 4 6 8")
        self.assertEqual(op.text, "(+/2 4 6 8)÷⍴2 4 6 8")
        op = self._op("what is the product of 3 4 5")
        self.assertEqual(op.text, "×/3 4 5")

    def test_arithmetic_compiles_with_english_order(self):
        op = self._op("what is 12 times 8 plus 4")
        self.assertEqual(op.text, "((12×8)+4)")     # parens keep English order
        self.assertEqual(minipl.evaluate(op.text), 100)

    def test_equation_frame(self):
        op = self._op("if x plus 3 equals 10, what is x")
        self.assertEqual(op.action, "SOLVE")
        self.assertEqual(op.kind, "logic")
        self.assertIn("=:= 10", op.text)

    def test_fact_frames(self):
        op = self._op("ali is 41 years old")
        self.assertEqual((op.action, op.kind, op.text), ("SOLVE", "fact", "age(ali,41)"))
        op = self._op("ali is older than sara")
        self.assertEqual(op.text, "older(ali,sara)")

    def test_normal_commands_not_hijacked(self):
        """The SOLVE branch must not steal ordinary command sentences."""
        for text in ("create an object with the sum of 3 4 5",
                     "create a game object called hero with 100 health",
                     "when hero touches gold, increase hero score by 10",
                     "destroy the enemy"):
            s = session()
            pr = s.rules.parse(text, s.state)
            if not pr.ops:
                continue                            # 'create an object' asks for a domain: fine
            self.assertNotIn("SOLVE", [o.action for o in pr.ops],
                             f"hijacked: {text!r} -> {[o.action for o in pr.ops]}")


class SolverSessionTests(unittest.TestCase):
    """SOLVE through the real session pipeline (parse -> weight -> execute)."""

    def test_questions_answered_end_to_end(self):
        s = session()
        out = run(s, "what is the sum of the first 10 squares",
                  "if x plus 3 equals 10, what is x",
                  "if x times 3 equals 12, what is x")
        self.assertIn("385", out)
        self.assertIn("X = 7", out)
        self.assertIn("X = 4", out)

    def test_facts_oldest_and_mixed_route(self):
        s = session()
        out = run(s, "ali is 41 years old", "sara is 38 years old", "nima is 45 years old",
                  "ali is older than sara", "sara is older than nima",
                  "who is the oldest",
                  "the average age of ali sara and nima")
        self.assertIn("P = ali", out)                       # transitive logic
        self.assertIn("(+/41 38 45)÷⍴41 38 45", out)        # Prolog feeds APL
        self.assertIn("41.3333", out)

    def test_teach_with_dry_run(self):
        s = session()
        out = run(s, ":teach total means +/v",
                  "what is the total of 3 5 8",
                  ":teach broken means (+/v)÷0",
                  "what is the broken of 3 5 8")
        self.assertIn("dry run on v=⍳5", out)               # validated before accept
        self.assertIn("= 16", out)                          # 3+5+8
        self.assertIn("rejected 'broken'", out)             # division by zero -> refused
        self.assertIn("nothing was learned", out)

    def test_solve_status(self):
        s = session()
        out = run(s, "ali is 41 years old", ":solve")
        self.assertIn("age: ali=41", out)

    def test_farming_word_problem(self):
        s = session()
        out = run(s, "3 farms each have 4 pens and each pen has 5 sheep, how many sheep in total")
        self.assertIn("×/3 4 5", out)
        self.assertIn("= 60", out)


if __name__ == "__main__":
    unittest.main()
