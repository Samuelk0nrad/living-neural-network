import unittest

import numpy as np

from lab.continual.gated import GatedModel, RecurrentAgent, fit, rmse


class GatedTests(unittest.TestCase):
    def test_random_direction_gradients_for_every_matrix(self):
        model = GatedModel(3, 3)
        rng = np.random.default_rng(4)
        actions = rng.normal(0, 0.1, (2, 4, 2))
        delta = rng.normal(0, 0.02, actions.shape)
        _, gradients = model.loss_and_gradients(actions, delta)
        eps = 1e-5
        for index, weight in enumerate(model.weights):
            direction = rng.normal(size=weight.shape)
            direction /= np.linalg.norm(direction)
            original = weight.copy()
            weight[:] = original + eps * direction
            plus = model.loss_and_gradients(actions, delta)[0]
            weight[:] = original - eps * direction
            minus = model.loss_and_gradients(actions, delta)[0]
            weight[:] = original
            analytic = float(np.sum(gradients[index] * direction))
            self.assertAlmostEqual(analytic, (plus - minus) / (2 * eps), delta=2e-7)

    def test_state_update_zero_state_and_memory(self):
        model = GatedModel(7, 4)
        zero = np.zeros((1, 4))
        changed = model.update_state(zero, np.array([[0.5, -0.5]]), np.array([[0.03, -0.02]]))
        self.assertTrue(np.all(np.isfinite(changed)))
        self.assertFalse(np.array_equal(zero, changed))
        agent = RecurrentAgent(model, "frozen", 1)
        agent.connect(2, 2)
        np.testing.assert_array_equal(agent.hidden, zero)
        agent.observe(np.array([0.2, 0.1]), np.array([0.03, -0.02]))
        self.assertFalse(np.array_equal(agent.hidden, zero))
        old_hidden = agent.hidden.copy()
        old_weights = [weight.copy() for weight in model.weights]
        agent.choose(np.zeros(2), np.array([[0.0, 0.0], [1.0, -1.0]]), horizon=2)
        np.testing.assert_array_equal(agent.hidden, old_hidden)
        for actual, expected in zip(model.weights, old_weights):
            np.testing.assert_array_equal(actual, expected)

    def test_causality_and_small_fit(self):
        rng = np.random.default_rng(11)
        actions = rng.uniform(-1, 1, (8, 8, 2))
        observations = rng.normal(0, 0.1, (8, 9, 2))
        model = fit(observations, actions, 12, epochs=1, width=4)
        self.assertEqual(len(model.weights), 11)
        self.assertEqual(sum(weight.size for weight in model.weights), 3 * (4 * 4 + 4 * 4 + 4) + 4 * 6 + 6)
        self.assertTrue(np.isfinite(rmse(model, observations, actions)))
        delta = np.diff(observations, axis=1)
        before, _, _ = model.predict_sequence(actions, delta)
        delta[:, 5:] += 5
        after, _, _ = model.predict_sequence(actions, delta)
        np.testing.assert_array_equal(before[:, :5], after[:, :5])


if __name__ == "__main__":
    unittest.main()
