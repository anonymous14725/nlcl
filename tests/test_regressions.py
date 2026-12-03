"""Regression tests for the 2026-12 audit of this repository.

Two failures were found after numbers had been published:

1. ``kb/lexicon/verb.tsv`` rewrites ``drops -> drop`` BEFORE the parser runs, so
   "when health drops below 1" no longer matched the comparison rule
   ``\\b(drops|falls|goes)\\s+below\\b`` and was read as a made-up property
   ``health_drop < 1`` - the game example then destroyed the hero at t=0.
   The comparison patterns now accept inflected AND base forms
   (drop/drops/dropped, fall/falls/fell, go/goes/went, rise/rises/rose/risen).

2. The autopilot gated itself on the corpus *test* split - the exact split the
   benchmark reports - so every rule it accepted inflated the published number.
   ``autopilot.core_rows`` now refuses 'test' and ``bench/lockbox.txt`` pins the
   test sentences (checked by ``python -m nlcl.bench`` on every run).

These tests keep both failures from coming back, and smoke-test every file in
examples/ through the real parser (the game regression shipped because no test
ever ran the examples).
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlcl.runtime import Session  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def session():
    tmp = tempfile.mkdtemp(prefix="nlcl_reg_")
    return Session("t", backend="off", vocab_path=os.path.join(tmp, "v.json"), outdir=os.path.join(tmp, "b"))


def run(s, *lines):
    out = []
    for ln in lines:
        out += s.handle(ln)
    return "\n".join(out)


def beh(s, name, i=-1):
    return s.state.resolve(name).behaviors[i]


class ComparisonInflections(unittest.TestCase):
    """'X drops/dropped/falls/went below N' must be a comparison, never a property."""

    CASES = [
        ("when health drops below 1, destroy it", "health < 1"),
        ("when score dropped below 5, log low", "score < 5"),
        ("when temp falls below 3, log cold", "temp < 3"),
        ("when pressure goes below 9, log low", "pressure < 9"),
        ("when pressure went below 9, log low", "pressure < 9"),
        ("when heat rises above 7, log hot", "heat > 7"),
        ("when heat rose above 7, log hot", "heat > 7"),
    ]

    def test_conditions_are_comparisons(self):
        for sentence, want in self.CASES:
            with self.subTest(sentence=sentence):
                s = session()
                run(s, "use python", "create a service called svc")
                out = run(s, sentence)
                cond = beh(s, "svc")["if"]
                self.assertEqual(cond, want, f"{sentence!r} -> {cond!r} (output: {out!r})")
                self.assertNotIn("_drop", cond)
                self.assertNotIn("_fell", cond)
                self.assertNotIn("_went", cond)
                self.assertNotIn("_rise", cond)


class GameExample(unittest.TestCase):
    """The published game example must survive its own simulation trigger."""

    def _load(self, path):
        s = session()
        for ln in path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                s.handle(ln)
        return s

    def test_hero_destroy_rule_is_health_lt_1(self):
        s = self._load(EXAMPLES / "game.nl")
        hero = s.state.resolve("hero")
        conds = [b.get("if") for b in hero.behaviors if b.get("on") == "update"]
        self.assertIn("health < 1", conds)
        self.assertFalse(any(c and "health_drop" in c for c in conds),
                         f"health_drop regression is back: {conds}")

    def test_every_example_parses_without_error(self):
        """Smoke test: every examples/*.nl runs through the parser cleanly.

        This is the guard that was missing when the game example broke: the
        suite was green while the flagship example destroyed its hero at t=0.
        """
        for path in sorted(EXAMPLES.glob("*.nl")):
            with self.subTest(example=path.name):
                s = self._load(path)
                self.assertTrue(s.state.entities, "no entities created")
                for e in s.state.entities.values():
                    for b in e.behaviors:
                        cond = b.get("if")
                        if cond:
                            self.assertNotRegex(cond, r"\w_(drop|fell|went|rise)\b",
                                                f"made-up property in a condition: {cond!r}")


class OsExampleSteps(unittest.TestCase):
    """Every step of the OS examples must be understood (else the script stops)."""

    def test_os_examples_all_steps_understood(self):
        from nlcl.modules.os_mod import parse_steps
        from nlcl.runtime import Session as S

        for path in sorted(EXAMPLES.glob("os_*.nl")):
            with self.subTest(example=path.name):
                s = session()
                for ln in path.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if ln and not ln.startswith("#"):
                        s.handle(ln)
                scripts = [e for e in s.state.entities.values() if e.domain == "os"]
                self.assertTrue(scripts, "no os script created")
                for e in scripts:
                    steps = parse_steps(str(e.props.get("steps", "")))
                    self.assertTrue(steps)
                    for sentence, op in steps:
                        self.assertIsNotNone(op, f"step not understood: {sentence!r}")


class LockboxAndAutopilot(unittest.TestCase):
    """The reported test split must stay locked away from the optimiser."""

    def test_lockbox_pinned_and_matching(self):
        from nlcl.bench.lockbox import check, pinned_digest, test_digest
        self.assertTrue(pinned_digest(), "bench/lockbox.txt is missing - pin it (python -m nlcl.bench lockbox)")
        self.assertEqual(pinned_digest(), test_digest(), "test split was edited after pinning")

    def test_check_raises_on_edited_test_split(self):
        from nlcl.bench.lockbox import check, test_digest
        from nlcl.learn import load_corpus
        ex = load_corpus()
        for e in ex:
            if e.split == "test":
                e.text = e.text + " (edited)"
                break
        self.assertNotEqual(test_digest(ex), test_digest())
        with self.assertRaises(RuntimeError):
            check(ex, log=lambda *a: None)

    def test_autopilot_refuses_test_split(self):
        from nlcl import autopilot
        with self.assertRaises(ValueError):
            autopilot.core_rows("test")

    def test_autopilot_dev_rows_exist(self):
        from nlcl import autopilot
        rows = autopilot.core_rows("train")
        self.assertTrue(rows, "no development rows for the autopilot gates")
        for r in rows:
            self.assertNotEqual(r.get("split"), "test")


if __name__ == "__main__":
    unittest.main()
