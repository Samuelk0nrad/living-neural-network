import copy
import unittest

import numpy as np

from lab.continual.core import Temporal
from lab.continual.plasticity import Plasticity
from lab.continual.timescales import TIMESCALE_METHODS, Timescales


class ScalarModel:
    def __init__(self):
        self.weights = [np.array([0.0])]

    def loss_and_gradients(self, past, actions, delta):
        target = float(np.mean(delta))
        error = self.weights[0][0] - target
        return error**2, [np.array([2 * error])]


class TimescaleTests(unittest.TestCase):
    def test_recent_fit_and_fast_only_decay(self):
        model = ScalarModel()
        update = Timescales(model, "fast_only", 2, rate=0.1)
        for _ in range(12):
            update.observe(np.zeros(2), np.zeros(1), np.ones(1))
        learned = float(model.weights[0][0])
        self.assertGreater(learned, 0.1)
        for _ in range(100):
            update.observe(np.zeros(2), np.zeros(1), np.zeros(1))
        self.assertLess(float(model.weights[0][0]), learned)
        self.assertEqual(float(update.slow[0][0]), 0.0)

    def test_consolidation_is_deterministic_and_shape_changes_are_retained(self):
        results = []
        for _ in range(2):
            model = ScalarModel()
            update = Timescales(model, "consolidation", 9, rate=0.1)
            update.observe(np.zeros(2), np.zeros(1), np.ones(1))
            update.observe(np.zeros((2, 1)), np.zeros(1), np.ones(1))
            results.append((model.weights[0].copy(), update.slow[0].copy(), len(update.rows)))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        self.assertEqual(results[0][2], 2)

    def test_inputs_are_copied_and_no_future_transition_is_used(self):
        model = ScalarModel()
        update = Timescales(model, "fast_only", 4, rate=0.01)
        past, action, delta = np.ones(2), np.zeros(1), np.ones(1)
        update.observe(past, action, delta)
        past[:] = 99
        action[:] = 99
        delta[:] = 99
        np.testing.assert_array_equal(update.rows[0][0], np.ones(2))
        np.testing.assert_array_equal(update.rows[0][2], np.ones(1))
        self.assertEqual(update.seen, 1)
        self.assertEqual(set(TIMESCALE_METHODS), {"fast_only", "consolidation"})

    def test_first_update_matches_slow_adam_and_deepcopy_keeps_fast_references(self):
        source = Temporal(21)
        slow_model = copy.deepcopy(source)
        timescale_model = copy.deepcopy(source)
        slow = Plasticity(slow_model, "slow", 1)
        timescale = Timescales(timescale_model, "fast_only", 1)
        past = np.zeros((8, 4))
        action = np.array([0.2, -0.3])
        delta = np.array([0.1, -0.2])
        slow.observe(past, action, delta)
        timescale.observe(past, action, delta)
        for expected, actual in zip(slow_model.weights, timescale_model.weights, strict=True):
            np.testing.assert_array_equal(expected, actual)
        duplicate = copy.deepcopy(timescale)
        self.assertIs(duplicate.optimizer.model.weights, duplicate.fast)
        before = timescale.fast[0].copy()
        duplicate.observe(past, action, delta)
        np.testing.assert_array_equal(timescale.fast[0], before)


if __name__ == "__main__":
    unittest.main()
