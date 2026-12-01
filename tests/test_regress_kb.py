"""Regression tests: pieces that the public repo referenced but did not define."""
import unittest

from nlcl.bench.corpus import build_examples
from nlcl.knowledge import Knowledge
from nlcl.learn import Example


class KbCompleteness(unittest.TestCase):
    def test_knowledge_has_synonyms(self):
        kb = Knowledge()
        syn = kb.synonyms()
        self.assertTrue(syn)
        self.assertIn((["fsm"], ["state", "machine"], 1), syn)

    def test_fuzzy_tables_present(self):
        kb = Knowledge()
        for q in ("vague(fast, P, T)", "comparative(slower, P, D)", "hedge(very, E)",
                  "amount(a_bit, A)", "range_for(none, game, speed, L, H)"):
            self.assertTrue(kb.query(q, limit=1), q)

    def test_example_holdout_field(self):
        self.assertFalse(Example(id="x", text="t", split="train").holdout)
        ex = build_examples()
        self.assertTrue(any(e.holdout for e in ex))
        self.assertFalse(any(e.holdout and e.split == "train" for e in ex))


if __name__ == "__main__":
    unittest.main()
