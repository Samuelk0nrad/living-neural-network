import unittest

import numpy as np

from lab.continual.plasticity import METHODS, Plasticity
from lab.transfer.model import Learner, Predictor


class PlasticityTests(unittest.TestCase):
    def transitions(self, count=40):
        rng = np.random.default_rng(71)
        return [(rng.normal(size=32), rng.uniform(-1, 1, 2), rng.normal(scale=0.03, size=2)) for _ in range(count)]

    def test_online_matches_pilot_adam_window(self):
        a, b = Predictor(19), Predictor(19)
        pilot = Learner(a)
        plasticity = Plasticity(b, "online", seed=9)
        for past, action, delta in self.transitions():
            pilot.past[:] = past
            pilot.observe(action, delta)
            plasticity.observe(past, action, delta)
        for x, y in zip(a.weights, b.weights, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_frozen_is_unchanged_and_inputs_are_not_retained_by_reference(self):
        model = Predictor(4)
        before = [w.copy() for w in model.weights]
        p = Plasticity(model, "frozen", seed=0)
        past, action, delta = self.transitions(1)[0]
        p.observe(past, action, delta)
        past[:] = action[:] = delta[:] = 0
        self.assertEqual(p.seen, 1)
        for w, old in zip(model.weights, before, strict=True):
            np.testing.assert_array_equal(w, old)
        q = Plasticity(Predictor(5), "online", seed=0)
        inputs = self.transitions(1)[0]
        q.observe(*inputs)
        retained = tuple(x.copy() for x in q.rows[0])
        for value in inputs:
            value[:] = 0
        for stored, expected in zip(q.rows[0], retained, strict=True):
            np.testing.assert_array_equal(stored, expected)

    def test_methods_are_finite_and_replay_is_bounded(self):
        self.assertEqual(set(METHODS), {"online", "frozen", "slow", "replay", "anchored", "adaptive"})
        for method in METHODS:
            model = Predictor(23)
            p = Plasticity(model, method, seed=3)
            for row in self.transitions(300):
                p.observe(*row)
            self.assertLessEqual(len(p.rows), p.MEMORY if method == "replay" else p.WINDOW)
            self.assertTrue(all(np.isfinite(w).all() for w in model.weights), method)

    def test_unknown_method_and_shape_drift_rejected(self):
        with self.assertRaises(ValueError):
            Plasticity(Predictor(0), "magic", 0)
        with self.assertRaises(ValueError):
            Plasticity(Predictor(0), "online", 0, rate=-1)

    def test_two_dimensional_past_is_flattened_causally(self):
        class ShapeModel:
            def __init__(self):
                self.weights = [np.zeros(1)]
                self.batch_shape = None

            def loss_and_gradients(self, past, action, delta):
                self.batch_shape = past.shape
                return 0.0, [np.zeros(1)]

        model = ShapeModel()
        p = Plasticity(model, "online", 0, rate=0)
        frame = np.ones((8, 4))
        p.observe(frame, np.zeros(2), np.zeros(2))
        self.assertEqual(p.rows[0][0].shape, (8, 4))
        self.assertEqual(model.batch_shape, (1, 8, 4))

    def test_replay_preserves_multiple_shape_groups(self):
        class ShapeModel:
            def __init__(self):
                self.weights = [np.zeros(1)]

            def loss_and_gradients(self, past, action, delta):
                return 0.0, [np.zeros(1)]

        p = Plasticity(ShapeModel(), "replay", seed=2)
        for index in range(80):
            size = 2 if index % 2 else 3
            p.observe(np.full(size, index), np.zeros(1), np.zeros(1))
        self.assertEqual(len(p.rows), 80)
        self.assertEqual({row[0].shape for row in p.rows}, {(2,), (3,)})


if __name__ == "__main__":
    unittest.main()
