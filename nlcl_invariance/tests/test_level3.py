"""Unit tests for Level 3 (constrained operator self-modification)."""
import unittest

import numpy as np

from nlcl_invariance.core.operators import SemanticOperator
from nlcl_invariance.levels.level3_modify import (OpParams, build_operator,
                                                  intent_preservation,
                                                  invariant_residual_with_params,
                                                  neutralize_operator,
                                                  project_onto_invariance_constraint,
                                                  self_modify_operator, task_gradient,
                                                  task_loss)


class TestProjection(unittest.TestCase):
    def test_projection_is_exact(self):
        E = np.eye(4)
        # (i, j) means row i RECEIVES from row j; a leak needs the SOURCE
        # inside S and the RECEIVER outside S.
        theta = OpParams(alpha=1.0, beta=0.5,
                         coupling=[(2, 1), (1, 2), (0, 3), (3, 0)],
                         E=E, name="CONNECT")
        self.assertGreater(invariant_residual_with_params(theta, [0, 1]), 0.0)
        proj = project_onto_invariance_constraint(theta, [0, 1])
        self.assertLess(invariant_residual_with_params(proj, [0, 1]), 1e-9)
        # couplings inside S survive; source-in-S receivers-out are removed;
        # receiver-in-S source-out ((0, 3)) is harmless and kept
        self.assertIn((1, 2), proj.coupling)
        self.assertNotIn((2, 1), proj.coupling)
        self.assertNotIn((3, 0), proj.coupling)
        self.assertIn((0, 3), proj.coupling)

    def test_empty_pattern_needs_no_projection(self):
        theta = OpParams(beta=0.5, coupling=[(2, 1)], E=np.eye(3), name="CONNECT")
        proj = project_onto_invariance_constraint(theta, [])
        self.assertEqual(proj.coupling, theta.coupling)


class TestOptimization(unittest.TestCase):
    def _task(self):
        rng = np.random.default_rng(3)
        W_true = np.array([[1.0, 0.2], [0.0, 0.9]])
        X = rng.standard_normal((40, 3))
        X[:, 2] = 1.0
        Y = X[:, :2] @ W_true.T + np.array([0.3, -0.1])
        return [X, Y], W_true

    def test_gd_reduces_task_loss(self):
        (X, Y), _ = self._task()
        start = SemanticOperator(name="SET", W=np.zeros((2, 2)), b=np.zeros(2), E_ref=np.eye(3)[:3, :3])
        res = self_modify_operator(start, [], [X, Y], epsilon=1e-6,
                                   max_steps=300, lr=0.05, constrained=True)
        self.assertLess(res["task_loss"], 1e-3)
        self.assertTrue(res["feasible"])

    def test_constraint_holds_under_projected_gd(self):
        (X, Y), _ = self._task()
        # an operator whose coupling crosses the pattern S=[0]
        E = np.eye(4)
        start = SemanticOperator(name="SET", W=np.zeros((3, 3)), b=np.zeros(3),
                                 coupling=[(1, 0)], beta=0.5, E_ref=E)
        res = self_modify_operator(start, [0], [np.hstack([X, np.ones((len(X), 1))]),
                                               np.hstack([Y, np.ones((len(Y), 1))])],
                                   epsilon=1e-6, max_steps=200, lr=0.05, constrained=True)
        self.assertTrue(res["feasible"])
        self.assertLessEqual(res["residual"], 1e-6)

    def test_task_gradient_direction(self):
        (X, Y), _ = self._task()
        theta = OpParams(W=np.zeros((2, 2)), b=np.zeros(2), name="SET")
        g = task_gradient(theta, [X, Y])
        self.assertEqual(g.W.shape, (2, 2))
        self.assertGreater(task_loss(theta, [X, Y]), 0.0)


if __name__ == "__main__":
    unittest.main()


class TestNeutralization(unittest.TestCase):
    """v2 — Level-3 repair of rejected ops + the intent-preservation cost."""

    def setUp(self):
        # S = rows {0, 1}; rows 2, 3 outside
        self.E = np.eye(4) * 2.0

    def _op(self, **kw):
        kw.setdefault("alpha", 1.0)
        kw.setdefault("beta", 0.0)
        return SemanticOperator(name=kw.pop("name", "CONNECT"), **kw)

    def test_cross_coupling_repaired_with_cost(self):
        # (2, 1): row 2 (outside) receives from row 1 (inside S) -> leaking
        op = self._op(targets=[1], coupling=[(2, 1), (1, 2)], beta=0.5)
        repaired, info = neutralize_operator(op, self.E, [0, 1])
        self.assertIsNotNone(repaired)
        self.assertTrue(info["repairable"])
        self.assertIn((1, 2), repaired.coupling)          # in-pattern kept
        self.assertNotIn((2, 1), repaired.coupling)       # crossing dropped
        self.assertLessEqual(info["residual_after"], 1e-9)
        # the intent was partly cross-boundary: the repair has a real cost
        self.assertLess(info["intent_preservation"], 1.0)
        self.assertGreater(info["intent_preservation"], 0.0)

    def test_delete_of_member_not_repairable(self):
        op = self._op(name="DELETE", targets=[0], alpha=0.0)
        repaired, info = neutralize_operator(op, self.E, [0, 1])
        self.assertIsNone(repaired)
        self.assertFalse(info["repairable"])
        self.assertEqual(info["intent_preservation"], 0.0)

    def test_feasible_op_returned_unchanged(self):
        op = self._op(targets=[0], coupling=[(1, 0)], beta=0.4)
        repaired, info = neutralize_operator(op, self.E, [0, 1])
        self.assertIs(repaired, op)
        self.assertEqual(info["reason"], "already_feasible")
        self.assertEqual(info["intent_preservation"], 1.0)

    def test_foreign_creation_drop_is_full_neutralization(self):
        # creation whose features are invisible in E's vocabulary (padded to
        # zero) with real foreign mass: dropping it = intent fully lost
        v = np.zeros((1, 4))
        op = self._op(name="CREATE", targets=[2], created_features=v,
                      created_foreign_norms=[3.0])
        repaired, info = neutralize_operator(op, self.E, [0, 1])
        self.assertIsNotNone(repaired)
        self.assertIsNone(repaired.created_features)
        self.assertEqual(info["intent_preservation"], 0.0)

    def test_intent_preservation_bounds(self):
        a = self._op(targets=[0], coupling=[(1, 0)], beta=0.4)
        b = self._op(targets=[0], coupling=[(1, 0)], beta=0.4)
        self.assertEqual(intent_preservation(a, b, self.E), 1.0)   # identical
        noop = self._op(targets=[], alpha=1.0, beta=0.0)
        self.assertEqual(intent_preservation(noop, a, self.E), 1.0)  # nothing to lose
        wiped = self._op(targets=[0], alpha=1.0, beta=0.0)
        self.assertEqual(intent_preservation(a, wiped, self.E), 0.0)  # effect erased
