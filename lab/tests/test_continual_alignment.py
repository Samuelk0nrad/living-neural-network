import unittest

import numpy as np

from lab.continual.alignment import Intervention, ScrambledBody, trial
from lab.continual.channels import MaskedBody
from lab.continual.context import ContextPredictor


class AlignmentTests(unittest.TestCase):
    def test_only_visible_order_and_units_change(self):
        reference = MaskedBody("slide", 12000, 5, 3)
        normal = ScrambledBody("slide", 12000, 1.0)
        changed = ScrambledBody("slide", 12000, 0.25)
        np.testing.assert_array_equal(normal.order, changed.order)
        self.assertNotEqual(list(normal.order), list(range(5)))
        commands = np.random.default_rng(42).uniform(-1, 1, (200, 3))
        for action in commands:
            expected = reference.step(action)
            self.assertEqual(normal.step(action), expected)
            self.assertEqual(changed.step(action), expected)
            np.testing.assert_array_equal(normal.observation, reference.observation[normal.order])
            scaled = reference.observation * [1, 1, 0.25, 0.25, 0.25]
            np.testing.assert_array_equal(changed.observation, scaled[changed.order])

    def test_interventions_change_only_gain_assignment(self):
        rng = np.random.default_rng(9)
        net = Intervention(0, weighted=True)
        other = ContextPredictor(0, weighted=True)
        net.importance[2][:] = other.importance[2][:] = rng.normal(size=24)
        past = rng.normal(size=(8, 8))
        memory = rng.normal(size=(8, 7))
        memory[:, -1] = 1
        for a, b in zip(net.adjust(memory, past), other.adjust(memory, past), strict=True):
            np.testing.assert_array_equal(a, b)
        gains = net.adjust(memory, past)[-1]
        self.assertGreater(np.ptp(gains), 0.01)
        net.mode = "mean"
        np.testing.assert_array_equal(net.adjust(memory, past)[-1], np.full_like(gains, gains.mean()))
        net.mode = "rotated"
        np.testing.assert_array_equal(net.adjust(memory, past)[-1], np.roll(gains, 1, axis=0))
        with self.assertRaises(ValueError):
            net._gain(past[None], 5)

    def test_frozen_interventions_agree_when_gains_are_equal(self):
        net = Intervention(0, weighted=True)
        saved = [w.copy() for w in net.weights]
        rows = [trial(net, "contact", 12001, 1, mode) for mode in ("aligned", "mean", "rotated")]
        self.assertEqual(len({r["late"] for r in rows}), 1)
        for actual, expected in zip(net.weights, saved, strict=True):
            np.testing.assert_array_equal(actual, expected)
