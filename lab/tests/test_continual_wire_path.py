"""Independently verify the multi-step objective on the actual flexible learner."""

import unittest

import numpy as np

from lab.continual import joint, wire_path
from lab.continual.core import train
from lab.continual.data import SHAPES, datasets
from lab.continual.wire_memory import WireMemory
from lab.continual.worlds import generate
from lab.transfer.model import SCALE


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.model = WireMemory(7, history=5, width=8)
        self.model.readout[4][:] = self.rng.normal(0, 0.2, self.model.readout[4].shape)
        self.model.readout[2][:] = self.rng.normal(0, 0.25, self.model.readout[2].shape)
        raw = generate(self.rng, 2, 8, family="slide", sensors=3, motors=2)
        self.rows = joint.sequences(0, False)(*raw, 5)

    def test_exact_single_step_reduction(self):
        expected, gradients = self.model.loss_and_gradients(*self.rows)
        loss, actual = wire_path.path_loss(self.model, *self.rows, depth=1)
        self.assertAlmostEqual(expected, loss, places=14)
        for a, b in zip(gradients, actual, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-15)

    def test_motion_and_reward_losses_follow_deployed_rollouts(self):
        readings, actions, targets = self.rows
        motions, rewards = [], []
        for b in range(len(readings)):
            real = np.zeros((self.model.history, 5))
            for t, action in enumerate(actions[b]):
                if t % 4 == 0:
                    x = readings[b, t].copy()
                    imaginary = real.copy()
                delta, score = self.model.forecast(imaginary, x, action[None])
                x += delta[0]
                motions.append((x - readings[b, t] - targets[b, t, :-1]) / SCALE)
                rewards.append(score[0] - targets[b, t, -1])
                real = self.model.advance(real, action, targets[b, t, :-1])
                imaginary = self.model.advance(imaginary, action, delta[0])
        loss = np.mean(np.hypot(motions, 1) - 1) + 0.5 * np.mean(np.square(rewards))
        self.assertAlmostEqual(loss, wire_path.path_loss(self.model, *self.rows)[0], places=14)
        # Within each block later measurements are never inputs to an imagined trajectory.
        changed = readings.copy()
        changed[:, np.arange(8) % 4 != 0] += 100
        self.assertAlmostEqual(loss, wire_path.path_loss(self.model, changed, actions, targets)[0], places=14)

    def test_every_weight_group_by_finite_differences(self):
        for bias in (0.0, 4.3):
            self.model.dynamics.weights[-1][:] = bias
            _, grads = wire_path.path_loss(self.model, *self.rows)
            for w, g in zip(self.model.weights, grads, strict=True):
                direction = self.rng.normal(size=w.shape)
                original = w.copy()
                w[:] = original + 1e-6 * direction
                high = wire_path.path_loss(self.model, *self.rows)[0]
                w[:] = original - 1e-6 * direction
                low = wire_path.path_loss(self.model, *self.rows)[0]
                w[:] = original
                self.assertAlmostEqual(np.sum(g * direction), (high - low) / 2e-6, delta=3e-8)

    def test_data_splices_are_between_blocks_and_the_baseline_is_unchanged(self):
        data = datasets(2, 128, shapes=SHAPES, prepare=joint.sequences(2, True, block=4))
        for x, _, y in data:
            within = np.arange(x.shape[1] - 1) % 4 != 3
            np.testing.assert_allclose(np.diff(x, axis=1)[:, within], y[:, :-1, :-1][:, within], atol=1e-15)
        reference = WireMemory(2)
        steps = train(reference, data, 2, epochs=2, batch=4)
        actual, updates = wire_path.fit(2, "teacher", episodes=128, epochs=2)
        self.assertEqual(steps, updates)
        for expected, w in zip(reference.weights, actual.weights, strict=True):
            np.testing.assert_array_equal(w, expected)
        with self.assertRaises(ValueError):
            joint.sequences(2, True, block=3)
        with self.assertRaises(ValueError):
            wire_path.path_loss(self.model, *self.rows, depth=3)
