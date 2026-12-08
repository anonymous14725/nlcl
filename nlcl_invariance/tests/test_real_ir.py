"""End-to-end tests on a real NLCL IR fixture (tests/fixtures/sample_ir.json)."""
import json
import unittest
from pathlib import Path

import numpy as np

from nlcl_invariance.core.operators import SemanticOperator
from nlcl_invariance.guardrail.syntactic_guard import SyntacticGuardrail

FIXTURE = Path(__file__).parent / "fixtures" / "sample_ir.json"


def load_state():
    from nlcl.ir import SystemState
    return SystemState.from_dict(json.loads(FIXTURE.read_text(encoding="utf-8")))


@unittest.skipUnless(FIXTURE.exists(), "fixture missing")
class TestOnRealIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nlcl_invariance.core.semantic_tensor import from_state
        cls.state = load_state()
        cls.tensor = from_state(cls.state)
        # assert the fixture is the BOARD+dashboard context with a temp->monitor link
        assert {"board", "temp", "monitor"} <= set(cls.tensor.names)

    def test_tensor_shape_and_determinism(self):
        from nlcl_invariance.core.semantic_tensor import from_state
        t2 = from_state(load_state())
        self.assertEqual(self.tensor.E.shape, t2.E.shape)
        np.testing.assert_allclose(self.tensor.E, t2.E)
        self.assertEqual(self.tensor.C.shape, (self.tensor.n, self.tensor.n))
        self.assertEqual(self.tensor.C.sum(), 2.0)          # temp <-> monitor (undirected)

    def test_roles_and_features(self):
        i = self.tensor.names.index("temp")
        self.assertIn("connection", self.tensor.roles[i])
        self.assertTrue(any(f.startswith("p:temperature") for f in self.tensor.feature_names))

    def test_discovery_finds_the_linked_pattern(self):
        from nlcl_invariance.core.operators import SemanticOperator
        from nlcl_invariance.levels.level2_restructure import discover_pattern
        ti = self.tensor.names.index("temp")
        mi = self.tensor.names.index("monitor")
        ops = [SemanticOperator(name="CONNECT", targets=[ti],
                                coupling=[(ti, mi), (mi, ti)], beta=0.5)]
        pat = discover_pattern(self.tensor.E, self.tensor.C, ops, self.tensor.names)
        pat.pop("basis", None)
        self.assertLess(pat["k"], self.tensor.n)
        self.assertTrue({"temp", "monitor"} <= set(pat["core_entities"]))

    def test_transparency_matrix_closed_vs_broken(self):
        from nlcl_invariance.transparency.matrix import invariance_transparency_matrix
        ti, mi = (self.tensor.names.index(x) for x in ("temp", "monitor"))
        roles = frozenset({"subject", "object", "connection"})
        inside = SemanticOperator(name="CONNECT", targets=[ti, mi],
                                  coupling=[(ti, mi), (mi, ti)], beta=0.5,
                                  tensor_ref=self.tensor, roles=roles)
        crossing = SemanticOperator(name="CONNECT", targets=[ti],
                                    coupling=[(0, ti)], beta=0.5,   # board -> temp
                                    tensor_ref=self.tensor, roles=roles)
        M = invariance_transparency_matrix([[ti, mi]], [inside, crossing],
                                           self.tensor.E, epsilon=1e-6,
                                           syntactic_guard=SyntacticGuardrail())
        self.assertEqual(M[0, 0], 1.0)                        # closed
        self.assertEqual(M[0, 1], 0.0)                        # broken


if __name__ == "__main__":
    unittest.main()
