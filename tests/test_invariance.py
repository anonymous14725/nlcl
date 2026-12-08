"""Thin bridge: run the nlcl_invariance unit tests inside the main suite.

The full package tests live in nlcl_invariance/tests (they need numpy/scipy);
this file keeps the repository's `python -m unittest discover -s tests` green
when numpy/scipy are absent by skipping, and runs the three-level self-check
when they are present.
"""
import unittest


class TestInvarianceLayer(unittest.TestCase):
    def test_three_level_selftest(self):
        try:
            from nlcl_invariance.demos import selftest
        except ImportError as e:                       # numpy/scipy missing
            self.skipTest(f"nlcl_invariance unavailable: {e}")
        self.assertEqual(selftest(), 0)

    def test_gate_on_real_ir_fixture(self):
        try:
            from nlcl_invariance.tests.test_real_ir import TestOnRealIR
        except ImportError as e:
            self.skipTest(f"nlcl_invariance unavailable: {e}")
        suite = unittest.TestLoader().loadTestsFromTestCase(TestOnRealIR)
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual([], result.failures + result.errors)


if __name__ == "__main__":
    unittest.main()
