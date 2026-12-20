import unittest

import numpy as np

from lab.continual.recurrent import RecurrentAgent, RecurrentModel, fit, rmse


class RecurrentTests(unittest.TestCase):
    def test_finite_difference_all_parameter_groups(self):
        model = RecurrentModel(4, 2)
        actions = np.full((2, 3, 2), 0.2)
        delta = np.full_like(actions, 0.03)
        _, gradients = model.loss_and_gradients(actions, delta)
        # Input recurrence, hidden-to-hidden recurrence, both biases, and readout.
        for weight_index, index in enumerate(((1, 0), (0, 1), (0,), (1, 2), (3,))):
            weight = model.weights[weight_index]
            original, eps = weight[index], 1e-5
            weight[index] = original + eps
            plus = model.loss_and_gradients(actions, delta)[0]
            weight[index] = original - eps
            minus = model.loss_and_gradients(actions, delta)[0]
            weight[index] = original
            numeric = (plus - minus) / (2 * eps)
            self.assertAlmostEqual(gradients[weight_index][index], numeric, delta=1e-7)

    def test_persistent_memory_and_planning_is_pure(self):
        model = RecurrentModel(2, 4)
        agent = RecurrentAgent(model, "frozen", 2)
        agent.connect(2, 2)
        agent.observe(np.array([0.2, -0.1]), np.array([0.04, 0.03]))
        before = agent.hidden.copy()
        weights = [x.copy() for x in model.weights]
        agent.choose(np.zeros(2), np.array([[0.0, 0.0], [1.0, 0.0]]), horizon=3)
        np.testing.assert_array_equal(before, agent.hidden)
        for actual, expected in zip(weights, model.weights):
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.any(before != 0))

    def test_causality_and_fit_smoke(self):
        rng = np.random.default_rng(9)
        actions = rng.uniform(-1, 1, (8, 32, 2))
        obs = rng.normal(0, 0.1, (8, 33, 2))
        model = fit(obs, actions, 8, epochs=1, width=8)
        self.assertTrue(np.isfinite(rmse(model, obs, actions)))
        delta = np.diff(obs, axis=1)
        before, _, _ = model.predict_sequence(actions, delta)
        changed = delta.copy()
        changed[:, 20:] += 10
        after, _, _ = model.predict_sequence(actions, changed)
        np.testing.assert_array_equal(before[:, :20], after[:, :20])


if __name__ == "__main__":
    unittest.main()
