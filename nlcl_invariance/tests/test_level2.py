"""Unit tests for Level 2 (ordered Schur + Krylov discovery)."""
import unittest

import numpy as np

from nlcl_invariance.core.operators import SemanticOperator, compose_operators
from nlcl_invariance.levels.level2_restructure import (krylov_subspace, pattern_entities,
                                                       rearrange, self_restructure,
                                                       discover_pattern)


class TestSchur(unittest.TestCase):
    def test_block_diagonal_stable_block_found(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((2, 2)) * 0.3            # stable block
        B = rng.standard_normal((2, 2)) * 3.0            # unstable block
        T = np.zeros((4, 4))
        T[:2, :2], T[2:, 2:] = A, B
        U, res = self_restructure(np.eye(4), np.zeros((4, 4)), [T])
        self.assertIsNotNone(U)
        self.assertEqual(U.shape[1], 2)
        self.assertLess(res, 1e-8)
        # the discovered subspace must contain the stable block's span
        P = U @ U.conj().T
        e1 = np.array([1.0, 0, 0, 0])[:4]
        self.assertAlmostEqual(float(np.linalg.norm((np.eye(4) - P) @ e1)), 0.0, places=6)

    def test_all_unstable_returns_none(self):
        T = np.diag([2.0, 3.0, 4.0])                     # every |lambda| > 1
        U, res = self_restructure(np.eye(3), np.zeros((3, 3)), [T])
        self.assertIsNone(U)

    def test_max_k_compactness_constraint(self):
        rng = np.random.default_rng(2)
        T = rng.standard_normal((5, 5)) * 0.2            # everything stable
        U, res = self_restructure(np.eye(5), np.zeros((5, 5)), [T], max_k=3)
        self.assertIsNotNone(U)
        self.assertLessEqual(U.shape[1], 3)

    def test_compose_operators_application_order(self):
        a = SemanticOperator(name="SET", targets=[0], alpha=0.5)
        b = SemanticOperator(name="SET", targets=[1], alpha=0.25)
        M = compose_operators([a, b], 2)
        self.assertAlmostEqual(M[0, 0], 0.5)
        self.assertAlmostEqual(M[1, 1], 0.25)
        with self.assertRaises(ValueError):
            compose_operators([np.eye(3)], 2)


class TestKrylov(unittest.TestCase):
    def test_recovers_invariant_pair(self):
        T = np.array([[0.9, 0.4, 0.0],
                      [0.3, 0.8, 0.0],
                      [0.0, 0.0, 0.5]])
        Q, res = krylov_subspace(T, np.array([1.0, 0.0, 0.0]))
        self.assertEqual(Q.shape[1], 2)                  # span{e1, e2}
        self.assertLess(res, 1e-8)
        # the third entity is NOT in the discovered pattern
        P = Q @ Q.conj().T
        self.assertAlmostEqual(float(np.linalg.norm(P @ np.array([0, 0, 1.0]))), 0.0, places=6)

    def test_diagonal_dynamics_stop_at_core(self):
        T = np.diag([0.9, 0.8, 0.7])
        Q, res = krylov_subspace(T, np.array([0.0, 1.0, 0.0]))
        self.assertEqual(Q.shape[1], 1)

    def test_pattern_entities_and_rearrange(self):
        U = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
        rows, w = pattern_entities(U, threshold=0.5)
        self.assertEqual(rows, [0, 1, 2])
        rows2, _ = pattern_entities(U, threshold=0.95)
        self.assertEqual(rows2, [0, 2])
        self.assertEqual(rearrange(U)[0], 0)


class TestDiscoverPattern(unittest.TestCase):
    def test_coupled_pair_discovered_on_krylov_fallback(self):
        # diagonal (trivial for Schur) + one coupled pair via beta
        ops = [SemanticOperator(name="CONNECT", targets=[0], coupling=[(1, 0)], beta=0.4)]
        E = np.eye(4)
        C = np.zeros((4, 4))
        C[0, 1] = C[1, 0] = 1.0
        pat = discover_pattern(E, C, ops, ["temp", "monitor", "x", "y"])
        pat.pop("basis", None)
        self.assertIn(pat["method"], ("schur", "krylov"))
        self.assertLess(pat["k"], 4)
        self.assertIn("temp", pat["core_entities"])

    def test_empty_state(self):
        pat = discover_pattern(np.zeros((0, 0)), np.zeros((0, 0)), [], [])
        pat.pop("basis", None)
        self.assertEqual(pat["method"], None)


if __name__ == "__main__":
    unittest.main()
