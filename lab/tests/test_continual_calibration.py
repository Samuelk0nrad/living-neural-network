import unittest
from functools import partial

import numpy as np

from lab.continual.calibration import Calibrated, _query_rate_gradient, fit_rates
from lab.continual.core import Agent, Temporal, transitions


def episode_data(seed=3, episodes=5, steps=8):
    rng = np.random.default_rng(seed)
    actions = rng.normal(size=(episodes, steps, 2))
    observations = np.zeros((episodes, steps + 1, 2))
    for t in range(steps):
        observations[:, t + 1] = observations[:, t] + 0.1 * actions[:, t] + rng.normal(0, 0.03, (episodes, 2))
    return observations, actions


class CalibrationTests(unittest.TestCase):
    def test_analytic_log_rate_gradient_matches_finite_difference(self):
        model = Temporal(4, history=2, width=5)
        data = episode_data(5, 1, 8)
        past, action, delta = transitions(*data, 2)
        support = tuple(x[:3] for x in (past, action, delta))
        query = tuple(x[4:] for x in (past, action, delta))
        rates = np.full(len(model.weights), 0.001)
        _, analytic = _query_rate_gradient(model, support, query, rates)
        i = 1
        eps = 1e-5
        plus, minus = rates.copy(), rates.copy()
        plus[i] *= np.exp(eps)
        minus[i] *= np.exp(-eps)
        lp = _query_rate_gradient(model, support, query, plus)[0]
        lm = _query_rate_gradient(model, support, query, minus)[0]
        self.assertAlmostEqual(analytic[i], (lp - lm) / (2 * eps), places=6)

    def test_fit_is_repeatable_bounded_and_does_not_change_base(self):
        model = Temporal(2, history=2, width=4)
        training = episode_data()
        before = [w.copy() for w in model.weights]
        tensor = fit_rates(model, training, 8, per_tensor=True)
        tensor_again = fit_rates(model, training, 8, per_tensor=True)
        scalar = fit_rates(model, training, 8, per_tensor=False)
        np.testing.assert_array_equal(tensor, tensor_again)
        self.assertTrue(np.all((tensor >= 1e-6) & (tensor <= 1e-2)))
        self.assertTrue(np.all(scalar == scalar[0]))
        self.assertFalse(np.all(tensor == tensor[0]))
        for expected, actual in zip(before, model.weights, strict=True):
            np.testing.assert_array_equal(expected, actual)

    def test_calibrated_agent_updates_and_copies_rates(self):
        model = Temporal(3, history=2, width=4)
        rates = np.full(len(model.weights), 0.002)
        agent = Agent(model, "learned_tensor", 4, update=partial(Calibrated, rates=rates))
        agent.connect(2, 2)
        original = [w.copy() for w in model.weights]
        for i in range(3):
            agent.observe(np.array([0.4, 0.3]), np.array([0.03, -0.02]))
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(original, model.weights, strict=True)))
        np.testing.assert_array_equal(agent.learning.rates, rates)
        rates[:] = 0.009
        np.testing.assert_array_equal(agent.learning.rates, np.full(len(model.weights), 0.002))
        self.assertEqual(len(agent.learning.rows), 3)

    def test_first_live_update_matches_meta_inner_step(self):
        model = Temporal(31, history=2, width=4)
        rates = np.full(len(model.weights), 1e-4)
        past = np.zeros((1, model.history, 4))
        action = np.array([[0.4, -0.3]])
        change = np.array([[0.02, -0.01]])
        initial = [w.copy() for w in model.weights]
        _, gradients = model.loss_and_gradients(past, action, change)
        adam_epsilon = 1e-8 / np.sqrt(1 - 0.999)
        expected = [
            w - rate * g / (np.abs(g) + adam_epsilon) for w, g, rate in zip(initial, gradients, rates, strict=True)
        ]
        learner = Calibrated(model, "learned_tensor", 0, rates=rates)
        learner.observe(past[0], action[0], change[0])
        for want, actual in zip(expected, model.weights, strict=True):
            np.testing.assert_allclose(actual, want, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
