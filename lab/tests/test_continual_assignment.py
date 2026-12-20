import unittest

import numpy as np

from lab.continual import assignment, balanced, demo
from lab.continual.generalize import make_body


class AssignmentTests(unittest.TestCase):
    def test_interventions_consult_only_gains_and_retain_totals(self):
        for mode in assignment.MODES:
            probe = assignment.Assignment(mode, lambda past, n: (past[:, :1], None))
            for shift in range(3):
                values = np.array([0.3, 0.1, 1.8, 1.9]) - 0.03 * shift
                assigned = probe(values[:, None], len(values))[0][:, 0]
                if mode == "first":
                    np.testing.assert_array_equal(assigned, probe.applied[0])
                else:
                    self.assertAlmostEqual(values.sum(), assigned.sum())
                    if mode == "rotated":
                        np.testing.assert_array_equal(assigned, np.roll(values, 1))
                    if mode == "mean":
                        self.assertEqual(len(set(assigned)), 1)
            with self.assertRaises(ValueError):
                probe(np.zeros((1, 8, 6)), 4)
        with self.assertRaises(ValueError):
            assignment.Assignment("oracle", lambda *args: None)

    def test_evaluator_decodes_only_after_actions_and_requires_strict_ordering(self):
        for name in assignment.BODIES:
            body = make_body(name, 99001)
            n = len(body.observation)
            aligned = np.array([1.0] * (n - 2) + [2.0, 2.0])[body._order]
            row = assignment.groups([aligned, np.ones(n)], body)
            self.assertEqual(row, {"offset": 1.5, "other": 1.0, "both": 0.5})
        with self.assertRaises(ValueError):
            body = make_body("cartpole", 99001)
            assignment.groups([np.ones(len(body.observation))], body)

    def test_unmodified_gains_reproduce_the_same_tracker_visit(self):
        net = demo.load(centered=True)
        weights = [w.copy() for w in net.weights]
        original = balanced.visit(net, make_body("tracker", 99887), 99887)
        visits = assignment.trial(net, "tracker", 99887)["cases"]
        self.assertEqual(set(visits), set(assignment.MODES))
        for key in original:
            self.assertEqual(original[key], visits["aligned"][key])
        self.assertEqual(visits["mean"]["gain"]["span"], 0)
        self.assertEqual({r["gain"]["plans"] for r in visits.values()}, {original["gain"]["plans"]})
        for before, after in zip(weights, net.weights, strict=True):
            np.testing.assert_array_equal(before, after)
