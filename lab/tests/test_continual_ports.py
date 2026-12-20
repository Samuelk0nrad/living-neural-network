import unittest

import numpy as np

from lab.continual.ports import PortPredictor
from lab.transfer.model import Adam, SCALE


class PortPredictorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(16)
        self.model = PortPredictor(3, history=4, width=12)

    def data(self, motors, sensors, batch=6):
        past = self.rng.uniform(-1, 1, (batch, self.model.history, motors + sensors))
        actions = self.rng.uniform(-1, 1, (batch, motors))
        delta = self.rng.normal(0, 0.1, (batch, sensors))
        return past, actions, delta

    def test_every_gradient_against_finite_differences_of_public_predictions(self):
        model = PortPredictor(17, history=4, width=3)
        past, actions, delta = self.data(2, 3)
        delta[0, 0] = 2.0  # also exercise the robust loss far from zero

        def loss():
            residual = (model.predict(past, actions) - delta) / SCALE
            return np.mean(np.sqrt(1 + residual**2) - 1)

        value, gradients = model.loss_and_gradients(past, actions, delta)
        self.assertAlmostEqual(value, loss())
        epsilon = 1e-5
        for weight, grad in zip(model.weights, gradients, strict=True):
            numeric = np.empty_like(weight)
            for index in np.ndindex(weight.shape):
                initial = weight[index]
                weight[index] = initial + epsilon
                high = loss()
                weight[index] = initial - epsilon
                low = loss()
                weight[index] = initial
                numeric[index] = (high - low) / (2 * epsilon)
            np.testing.assert_allclose(grad, numeric, atol=1e-9, rtol=1e-6)

    def test_independent_motor_and_sensor_relabeling_preserves_the_update(self):
        model = self.model
        for m, s in ((1, 1), (2, 8), (3, 5), (11, 4), (4, 17)):
            with self.subTest(motors=m, sensors=s):
                past, actions, delta = self.data(m, s)
                motors = self.rng.permutation(m)
                sensors = self.rng.permutation(s)
                renamed = past[..., np.r_[motors, m + sensors]], actions[:, motors]
                actual = model.predict(*renamed)
                expected = model.predict(past, actions)[:, sensors]
                self.assertEqual(actual.shape, (len(actions), s))
                np.testing.assert_allclose(actual, expected, atol=1e-14)
                value, gradients = model.loss_and_gradients(past, actions, delta)
                other, reordered = model.loss_and_gradients(*renamed, delta[:, sensors])
                self.assertAlmostEqual(value, other)
                for a, b in zip(gradients, reordered, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-14)

    def test_motor_history_stays_paired_with_its_nonlinear_command(self):
        past, _, _ = self.data(2, 3)
        actions = np.array([[-1.0, 0.5], [0.0, 0.5], [1.0, 0.5]])
        changes = self.model.predict(past[0], actions)
        self.assertFalse(np.allclose(changes[0] + changes[2], 2 * changes[1]))
        self.assertFalse(np.allclose(changes, self.model.predict(past[0], actions[:, ::-1])))
        symmetric = self.model.predict(np.zeros_like(past[0]), actions)
        np.testing.assert_allclose(symmetric, self.model.predict(np.zeros_like(past[0]), actions[:, ::-1]))
        np.testing.assert_allclose(symmetric[:, 0], symmetric[:, 1])

    def test_private_rollouts_match_one_candidate_at_a_time_including_clipping(self):
        model = self.model
        model.weights[-1][:] = 6.0  # force an out-of-range predicted change
        histories, _, _ = self.data(3, 2)
        commands = self.rng.uniform(-1, 1, (len(histories), 7, 3))
        initial_weights = [w.copy() for w in model.weights]
        initial_histories = histories.copy()
        for past in (histories[0], histories):
            predictions = model.rollout(past, commands)
            self.assertEqual(predictions.shape, (len(commands), 7, 2))
            for i, sequence in enumerate(commands):
                history = past if past.ndim == 2 else past[i]
                for t, action in enumerate(sequence):
                    expected = model.predict(history, action[None])[0]
                    np.testing.assert_allclose(predictions[i, t], expected, atol=1e-14)
                    row = np.r_[action, np.clip(expected / SCALE, -4, 4)]
                    history = np.vstack((history[1:], row))
        np.testing.assert_array_equal(histories, initial_histories)
        for a, b in zip(initial_weights, model.weights, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_learns_fresh_hidden_connections_and_predicts_an_unseen_shape(self):
        model = PortPredictor(3, history=4, width=24)
        initial = [w.copy() for w in model.weights]
        optimizer = Adam(model, 0.008)

        def examples(batch, motors, sensors):
            # A different hidden, signed coupling for each example. Only
            # observed responses to past actions can reveal the signs.
            actions = self.rng.uniform(-1, 1, (batch, model.history + 1, motors))
            coupling = self.rng.choice([-1.0, 1.0], (batch, motors, sensors)) / np.sqrt(motors)
            response = np.tanh(2 * actions) @ coupling
            past = np.concatenate((actions[:, :-1], response[:, :-1]), axis=2)
            return past, actions[:, -1], SCALE * response[:, -1]

        for step in range(100):
            optimizer.update(*examples(48, 1 + step % 2, 1 + step % 3))
        past, actions, target = examples(256, 3, 4)
        mse = np.mean((model.predict(past, actions) - target) ** 2)
        self.assertLess(mse, 0.65 * np.mean(target**2))
        for a, b in zip(initial, model.weights, strict=True):
            self.assertFalse(np.array_equal(a, b))

    def test_invalid_shapes_cannot_silently_broadcast_the_target(self):
        past, commands, delta = self.data(2, 3)
        for x, a in (
            (past[:, 1:], commands),
            (past[:, :, :2], commands),
            (past[:3], commands),
            (past, commands[:, :0]),
            (past, commands[0]),
        ):
            with self.assertRaises(ValueError):
                self.model.predict(x, a)
        with self.assertRaises(ValueError):
            self.model.loss_and_gradients(past, commands, delta[:, :1])
        with self.assertRaises(ValueError):
            self.model.rollout(past, commands[:, None, :][:, :0])
