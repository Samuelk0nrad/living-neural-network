import unittest
from copy import deepcopy

import numpy as np

from lab.continual.context import ContextAgent, ContextPredictor, examples, with_memory
from lab.continual.data import with_reward
from lab.continual.value import ValuePredictor, pack
from lab.continual.worlds import generate


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.obs, self.u, self.r = generate(np.random.default_rng(42), 4, 12, family="contact", sensors=5, motors=3)
        self.data = examples(self.obs, self.u, self.r, 8)

    def test_derivatives_through_regression_and_dynamics(self):
        model = ContextPredictor(17, width=8, features=7)
        rng = np.random.default_rng(91)
        _, grads = model.loss_and_gradients(*self.data)
        for w, g in zip(model.weights, grads, strict=True):
            direction = rng.normal(size=w.shape)
            initial = w.copy()
            eps = 1e-6
            w[:] = initial + eps * direction
            high, _ = model.loss_and_gradients(*self.data)
            w[:] = initial - eps * direction
            low, _ = model.loss_and_gradients(*self.data)
            w[:] = initial
            self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=2e-8)

    def test_same_weights_and_cold_predictions_as_absolute(self):
        base, adjusted = ValuePredictor(17), ContextPredictor(17)
        for w, v in zip(base.weights, adjusted.weights, strict=True):
            np.testing.assert_array_equal(w, v)
        obs = self.obs[:, 0]
        zero = adjusted.adjust(np.zeros((8, 7)))
        np.testing.assert_array_equal(adjusted.score(obs, zero), base._value(obs, None)[0])
        with self.assertRaises(ValueError):
            ContextPredictor(4, penalty=0)

    def test_context_is_causal_at_birth_and_after_wraparound(self):
        frames = with_reward(self.obs, self.r)[0]
        agent = ContextAgent(ContextPredictor(8), "slow", 1)
        agent.connect(6, 3)
        packed, _, target = self.data
        for t, command in enumerate(self.u[0]):
            before = frames[t]
            np.testing.assert_allclose(with_memory(pack(agent.past, before[:-1]), agent.memory), packed[t], atol=1e-14)
            agent.observe(command, frames[t + 1] - before, before=before)
            np.testing.assert_allclose(agent.learning.rows[-1][-1], target[t])
        saved = deepcopy(agent)
        agent.choose(frames[-1], self.u[0], horizon=4)
        np.testing.assert_array_equal(agent.memory, saved.memory)
        np.testing.assert_array_equal(agent.past, saved.past)
        self.assertEqual(agent.learning.seen, len(self.u[0]))
        agent.connect(6, 3)
        np.testing.assert_array_equal(agent.memory, saved.memory)
        agent.connect(2, 1)
        self.assertTrue(np.all(agent.memory == 0))
        agent.observe(np.ones(1), np.array([0.3, 0.5]), before=np.zeros(2))
        self.assertEqual(agent.learning.optimizer.steps, 13)

    def test_permutation_and_real_labels_affect_scores(self):
        net = ContextPredictor(0)
        memory = self.data[0][9, :-1, 8:]
        now = self.obs[0]
        values = net.score(now, net.adjust(memory))
        perm = [4, 3, 0, 2, 1]
        permuted = net.score(now[:, perm], net.adjust(memory[:, perm + [5, 6]]))
        np.testing.assert_allclose(values, permuted, atol=1e-12)
        negated = memory.copy()
        negated[:, -2] *= -1
        self.assertGreater(np.max(np.abs(values - net.score(now, net.adjust(negated)))), 0.1)

    def test_forecast_inspection_uses_the_same_adjustment_as_control(self):
        agent = ContextAgent(ContextPredictor(3, weighted=True), "frozen", 11)
        agent.connect(6, 3)
        agent.model.importance[-1][:] = np.linspace(-0.2, 0.2, 24)
        readings = with_reward(self.obs, self.r)[0]
        for i in range(8):
            agent.observe(self.u[0, i], readings[i + 1] - readings[i], before=readings[i])
        commands = self.u[1]
        scores = agent.forecasts(readings[8], commands, horizon=2)
        self.assertEqual(scores.shape, (len(commands), 2))
        changes = agent.model.dynamics.predict(agent.past, commands)
        adjustment = agent.model.adjust(agent.memory, agent.past)
        expected = agent.model.score(readings[8, :-1] + changes, adjustment)
        np.testing.assert_array_equal(scores[:, 0], expected)
        np.testing.assert_array_equal(agent.choose(readings[8], commands, horizon=2), commands[scores.sum(1).argmax()])
        agent.memory[:, -2] *= -1
        self.assertFalse(np.allclose(scores, agent.forecasts(readings[8], commands, horizon=2)))

    def test_training_and_inference_scores_agree(self):
        net = ContextPredictor(1)
        packed, actions, targets = self.data
        predicted, scores = [], []
        for record, action in zip(packed, actions, strict=True):
            past, memory = record[:-1, :8], record[:-1, 8:]
            delta = net.dynamics.predict(past, action[None])
            predicted.append(delta[0])
            scores.append(net.score(delta + record[-1, 3:8], net.adjust(memory))[0])
        delta_error = np.array(predicted) / 0.1 - targets[:, :-1] / 0.1
        expected = np.mean(np.hypot(1, delta_error) - 1) + 0.5 * np.mean((scores - targets[:, -1]) ** 2)
        self.assertAlmostEqual(net.loss_and_gradients(*self.data)[0], expected, places=12)

    def test_learned_gain_starts_equal_and_differentiates_with_real_memory(self):
        net = ContextPredictor(1, width=8, features=7, weighted=True)
        reference = ContextPredictor(1, width=8, features=7)
        expected, base_grads = reference.loss_and_gradients(*self.data)
        actual, grads = net.loss_and_gradients(*self.data)
        self.assertEqual(expected, actual)
        for a, b in zip(base_grads, grads[:-3], strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(np.linalg.norm(grads[-1]), 0)
        rng = np.random.default_rng(42)
        net.importance[2][:] = rng.normal(0, 0.2, 7)
        _, grads = net.loss_and_gradients(*self.data)
        for w, g in zip(net.weights, grads, strict=True):
            direction = rng.normal(size=w.shape)
            initial = w.copy()
            eps = 1e-6
            w[:] = initial + eps * direction
            high, _ = net.loss_and_gradients(*self.data)
            w[:] = initial - eps * direction
            low, _ = net.loss_and_gradients(*self.data)
            w[:] = initial
            self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=2e-8)

    def test_learned_channel_scores_follow_permutations(self):
        net = ContextPredictor(1, weighted=True)
        net.importance[2][:] = np.random.default_rng(51).normal(0, 0.5, 24)
        packed, _, _ = self.data
        past, memory = packed[9, :-1, :8], packed[9, :-1, 8:]
        now = self.obs[0]
        values = net.score(now, net.adjust(memory, past))
        perm = [4, 3, 0, 2, 1]
        perm_past = np.hstack((past[:, :3], past[:, 3:][:, perm]))
        permuted = net.score(now[:, perm], net.adjust(memory[:, perm + [5, 6]], perm_past))
        np.testing.assert_allclose(values, permuted, atol=1e-12)
        self.assertFalse(np.allclose(values, net.score(now, net.adjust(memory, np.zeros_like(past)))))
