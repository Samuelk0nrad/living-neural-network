import unittest

import numpy as np

from lab.continual.meta import META_METHODS, MetaPlasticity


class TinyPredictor:
    """One-parameter predictor that accepts changing sensor and motor counts."""

    def __init__(self):
        self.weights = [np.array([0.0])]

    def loss_and_gradients(self, past, actions, change):
        prediction = self.weights[0][0] * actions.sum(axis=1, keepdims=True)
        error = prediction - change[:, :1]
        return float(np.mean(error**2) / 2), [np.mean(error * actions.sum(axis=1, keepdims=True)).reshape(1)]


def sample(past_width=2, motor_width=1, target=1.0):
    return np.zeros(past_width), np.ones(motor_width), np.full(1, target)


class MetaPlasticityTests(unittest.TestCase):
    def test_methods_and_first_observation_are_causal(self):
        self.assertEqual(set(META_METHODS), {"hyper", "gate"})
        for method in META_METHODS:
            with self.subTest(method=method):
                model = TinyPredictor()
                learner = MetaPlasticity(model, method, 4)
                before = model.weights[0].copy()
                learner.observe(*sample(target=0.0))
                self.assertEqual(learner.seen, 1)
                self.assertEqual(learner.last_feedback, 0.0)
                self.assertTrue(np.isfinite(model.weights[0]).all())
                np.testing.assert_array_equal(before, model.weights[0])

    def test_hyper_rate_moves_with_next_transition_alignment(self):
        learner = MetaPlasticity(TinyPredictor(), "hyper", 7, rate=0.001)
        learner.observe(*sample(target=1.0))
        old_rate = learner.rate
        learner.observe(*sample(target=1.0))
        self.assertGreater(learner.last_feedback, 0)
        self.assertGreater(learner.rate, old_rate)
        old_rate = learner.rate
        learner.observe(*sample(target=-1.0))
        self.assertLess(learner.last_feedback, 0)
        self.assertLess(learner.rate, old_rate)

    def test_gate_learns_and_handles_port_shape_changes(self):
        model = TinyPredictor()
        learner = MetaPlasticity(model, "gate", 8)
        for i in range(12):
            learner.observe(*sample(past_width=2 + i % 2, motor_width=1 + i % 2, target=1.0))
        self.assertEqual(learner.seen, 12)
        self.assertTrue(np.isfinite(model.weights[0]).all())
        self.assertTrue(np.isfinite(learner.theta).all())
        self.assertTrue(np.any(learner.theta != 0))
        self.assertGreater(learner.theta[0], 0)
        self.assertGreater(learner.last_gate, 0)
        self.assertLess(learner.last_gate, 1)

    def test_repeatable_learning_reduces_prediction_error(self):
        def train():
            model = TinyPredictor()
            learner = MetaPlasticity(model, "gate", 11, rate=0.003)
            losses = []
            for _ in range(24):
                past, action, change = sample(target=1.0)
                losses.append((model.weights[0][0] * action.sum() - change[0]) ** 2)
                learner.observe(past, action, change)
            return losses, model.weights[0].copy()

        losses_a, weights_a = train()
        losses_b, weights_b = train()
        np.testing.assert_array_equal(weights_a, weights_b)
        np.testing.assert_array_equal(losses_a, losses_b)
        self.assertLess(np.mean(losses_a[-5:]), np.mean(losses_a[:5]))

    def test_invalid_values_rejected_and_finite_rate_bounds(self):
        learner = MetaPlasticity(TinyPredictor(), "hyper", 0, rate=0.01)
        learner.observe(*sample(target=1.0))
        learner.observe(*sample(target=1.0))
        self.assertLessEqual(learner.rate, learner.RATE_MAX)
        bad = sample()
        bad[1][0] = np.nan
        with self.assertRaises(ValueError):
            learner.observe(*bad)
