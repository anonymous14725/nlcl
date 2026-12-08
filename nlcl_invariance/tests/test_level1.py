"""Unit tests for Level 1 (gate) and the guardrail on a synthetic IR."""
import unittest

import numpy as np

from nlcl_invariance.core.operators import SemanticOperator
from nlcl_invariance.core.residual import invariance_residual, retention
from nlcl_invariance.core.semantic_tensor import build_projection
from nlcl_invariance.guardrail.signatures import OPERATOR_SIGNATURES, ROLES, op_instance_roles
from nlcl_invariance.guardrail.syntactic_guard import SyntacticGuardrail
from nlcl_invariance.levels.level1_gate import self_maintaining_gate


def _op(name, **kw):
    kw.setdefault("alpha", 1.0)
    kw.setdefault("beta", 0.0)
    return SemanticOperator(name=name, **kw)


class TestGuardrail(unittest.TestCase):
    def setUp(self):
        self.guard = SyntacticGuardrail()

    def test_signatures_cover_all_roles(self):
        for sig in OPERATOR_SIGNATURES.values():
            for r in sig["admissible_roles"] | set(sig["requires"]):
                self.assertIn(r, ROLES)

    def test_unknown_operator_rejected(self):
        self.assertFalse(self.guard.permits(_op("FOO"), [0]))

    def test_projection_blocks_no_role(self):
        self.assertFalse(self.guard.projection(_op("FOO")).any())
        self.assertTrue(self.guard.blocked(_op("FOO")))

    def test_projection_shape_and_idempotence(self):
        Pi = self.guard.projection(_op("CONNECT"))
        self.assertEqual(Pi.shape, (len(ROLES), len(ROLES)))
        np.testing.assert_allclose(Pi @ Pi, Pi)

    def test_combined_operator_zero_when_blocked(self):
        T = np.eye(3)
        Z = self.guard.combined_operator(T, _op("FOO"))
        self.assertEqual(Z.shape, (3 * len(ROLES), 3 * len(ROLES)))
        self.assertFalse(Z.any())

    def test_instance_roles_from_nlcl_op(self):
        class FakeOp:
            action, target, dst, props, behavior, via = "CONNECT", "a", "b", {}, None, "http"
        roles = op_instance_roles(FakeOp())
        self.assertIn("subject", roles)
        self.assertIn("object", roles)
        self.assertIn("connection", roles)


class _Tensor:
    """Minimal tensor double for the guardrail's role lookup."""

    def __init__(self, roles):
        self.roles = [frozenset(r) for r in roles]

    def roles_of(self, rows):
        out = set()
        for i in rows:
            out |= set(self.roles[i])
        return frozenset(out)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.guard = SyntacticGuardrail()
        self.E = np.eye(4) * 2.0          # 4 entities, orthogonal-ish features
        self.tensor = _Tensor([
            {"subject", "property"},      # 0: hero-like
            {"subject", "property", "behavior"},
            {"subject", "object", "connection"},
            {"subject"},
        ])

    def test_closed_op_accepted(self):
        # an op whose mass stays inside S: alpha 1 on the target row plus an
        # in-pattern coupling (row 1 receives from row 0, both members)
        op = _op("SET", targets=[0], coupling=[(1, 0)], alpha=1.0, beta=0.3)
        op.tensor_ref = self.tensor
        ok, info = self_maintaining_gate(self.E, [0, 1], [op], self.guard, 1e-6)
        self.assertTrue(ok)
        self.assertEqual(info["decision"], "accepted")
        self.assertEqual(info["reason"], "invariant")
        self.assertEqual(info["residual"], 0.0)

    def test_retention_floor_rejects_shrink(self):
        # v2: a SET that scales a member's mass down 20% keeps zero leakage
        # but collapses retention (0.906 < 0.95 floor) -> the gate's own reject
        op = _op("SET", targets=[0], alpha=0.8)
        op.tensor_ref = self.tensor
        ok, info = self_maintaining_gate(self.E, [0, 1], [op], self.guard, 1e-6)
        self.assertFalse(ok)
        self.assertEqual(info["decision"], "rejected")
        self.assertEqual(info["reason"], "retention_collapse")
        self.assertLess(info["retention"], 0.95)

    def test_cross_boundary_connect_rejected(self):
        # row 2 (outside S) receives beta-mass from row 1 (inside S=[0,1])
        op = _op("CONNECT", targets=[1], coupling=[(2, 1)], beta=0.5)
        op.tensor_ref = self.tensor
        op.roles = frozenset({"subject", "object", "connection"})
        ok, info = self_maintaining_gate(self.E, [0, 1], [op], self.guard, 1e-6)
        self.assertFalse(ok)
        self.assertEqual(info["reason"], "invariance_violated")
        self.assertGreater(info["residual"], 0.0)
        # the same op with rows 1,2 both inside S is fine
        ok2, info2 = self_maintaining_gate(self.E, [0, 1, 2], [op], self.guard, 1e-6)
        self.assertTrue(ok2)

    def test_no_admissible_ops_blocked(self):
        # v2 three-state: nothing admissible -> BLOCKED (not applied, and no
        # longer reported as accepted the way v1.0's vacuous-true did)
        ok, info = self_maintaining_gate(self.E, [0], [_op("DELETE", targets=[0], alpha=0.0)],
                                         SyntacticGuardrail({"DELETE": {
                                             "requires": ["connection"],
                                             "produces": [], "admissible_roles": {"subject"}}}),
                                         1e-6)
        self.assertFalse(ok)
        self.assertEqual(info["decision"], "blocked")
        self.assertEqual(info["reason"], "no_admissible_ops")
        self.assertEqual(info["S_next"], [0])

    def test_creation_leakage_counts(self):
        v = np.zeros((1, self.E.shape[1]))
        v[0, 3] = 1.0                                   # foreign feature
        op = _op("CREATE", created_features=v)
        op.roles = frozenset()
        ok, info = self_maintaining_gate(self.E, [0, 1], [op], self.guard, 1e-6)
        self.assertFalse(ok)
        self.assertGreater(info["creation_leakage"], 0.0)

    def test_retention_flags_delete(self):
        op = _op("DELETE", targets=[0], alpha=0.0)
        ret = retention(self.E, [0, 1], [op])
        self.assertLess(ret, 1.0)
        self.assertEqual(invariance_residual(self.E, [0, 1], [op]), 0.0)


if __name__ == "__main__":
    unittest.main()


class TestCosineRule(unittest.TestCase):
    """v2 — the cosine rule for non-anchored CREATE (§2.2 + module docstring)."""

    def setUp(self):
        self.guard = SyntacticGuardrail()
        # S spans rows 0,1 over features f0,f1; rows 2,3 are foreign entities
        self.E = np.eye(4) * 2.0
        self.tensor = _Tensor([
            {"subject", "property"}, {"subject", "property"},
            {"subject", "object", "connection"}, {"subject"},
        ])

    def _create(self, features, targets=None, foreign=None):
        op = _op("CREATE", targets=targets or [], created_features=features,
                 created_foreign_norms=foreign)
        op.tensor_ref = self.tensor
        op.roles = frozenset({"subject"})
        return op

    def test_anchored_create_zero_leakage(self):
        # parent inside S -> anchored growth: no leakage regardless of features
        v = np.array([[0.0, 0.0, 5.0, 0.0]])            # foreign-ish profile
        ok, info = self_maintaining_gate(self.E, [0, 1], [self._create(v, targets=[0])],
                                         self.guard, 1e-6)
        self.assertEqual(info["creation_leakage"], 0.0)

    def test_similar_create_is_in_pattern_growth(self):
        # non-anchored but cos = 1.0 with row 0 -> in-pattern growth
        v = np.array([[2.0, 0.0, 0.0, 0.0]])
        ok, info = self_maintaining_gate(self.E, [0, 1], [self._create(v)],
                                         self.guard, 1e-6)
        self.assertEqual(info["creation_leakage"], 0.0)
        self.assertEqual(info["decision"], "accepted")

    def test_foreign_create_rejected_by_cosine(self):
        # orthogonal to the span (cos 0 < 0.45) -> full mass leaks
        v = np.array([[0.0, 0.0, 2.0, 0.0]])
        ok, info = self_maintaining_gate(self.E, [0, 1], [self._create(v)],
                                         self.guard, 1e-6)
        self.assertFalse(ok)
        self.assertGreater(info["creation_leakage"], 0.0)
        self.assertEqual(info["decision"], "rejected")

    def test_padded_zero_creation_caught_by_foreign_norms(self):
        # v2: features padded to zero on the current vocabulary would slip
        # through as a no-op; the true foreign mass must still leak
        v = np.zeros((1, 4))
        ok, info = self_maintaining_gate(
            self.E, [0, 1], [self._create(v, foreign=[3.0])], self.guard, 1e-6)
        self.assertFalse(ok)
        self.assertGreater(info["creation_leakage"], 0.0)

    def test_threshold_sits_in_the_measured_gap(self):
        from nlcl_invariance.levels.level1_gate import CREATE_COSINE_THRESHOLD
        # measured separation: foreign <= 0.290, in-pattern >= 0.552
        self.assertLess(0.290, CREATE_COSINE_THRESHOLD)
        self.assertLess(CREATE_COSINE_THRESHOLD, 0.552)
