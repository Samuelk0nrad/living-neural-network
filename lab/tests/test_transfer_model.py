import copy
import unittest

import numpy as np

from lab.transfer.generate import generate
from lab.transfer.model import GRID, Learner, Predictor, examples
from lab.transfer.train import pretrain


class TransferModelTests(unittest.TestCase):
    def setUp(self):
        self.obs, self.commands = generate(np.random.default_rng(128), 3, 42)
        self.data = examples(self.obs, self.commands)

    def test_batch_windows_are_causal_and_match_each_fresh_life(self):
        windows, actions, delta = self.data
        for index, commands in enumerate(self.commands):
            agent = Learner(Predictor(0), frozen=True)
            for t, command in enumerate(commands):
                row = index * len(commands) + t
                np.testing.assert_array_equal(agent.past, windows[row])
                np.testing.assert_array_equal(command, actions[row])
                change = self.obs[index, t + 1] - self.obs[index, t]
                np.testing.assert_array_equal(change, delta[row])
                agent.observe(command, change)

    def test_gradients_for_all_parameter_arrays(self):
        model = Predictor(4)
        _, gradients = model.loss_and_gradients(*self.data)
        rng = np.random.default_rng(8)
        epsilon = 1e-6
        for weight, grad in zip(model.weights, gradients, strict=True):
            direction = rng.normal(size=weight.shape)
            original = weight.copy()
            weight[:] = original + epsilon * direction
            high, _ = model.loss_and_gradients(*self.data)
            weight[:] = original - epsilon * direction
            low, _ = model.loss_and_gradients(*self.data)
            weight[:] = original
            self.assertAlmostEqual((high - low) / (2 * epsilon), np.sum(grad * direction), places=7)

    def test_longer_planning_uses_private_histories_and_never_learns_from_imagination(self):
        agent = Learner(Predictor(4), horizon=2)
        agent.observe(self.commands[0, 0], self.obs[0, 1] - self.obs[0, 0])
        past = agent.past.copy()
        scores = []
        for action in GRID:
            branch = copy.deepcopy(agent)
            branch.optimizer = None
            forecast = self.obs[0, 1].copy()
            for _ in range(2):
                change = branch.model.predict(branch.past, action[None])[0]
                forecast += change
                branch.observe(action, change)
            scores.append(forecast @ forecast)
        np.testing.assert_array_equal(agent.choose(self.obs[0, 1]), GRID[np.argmin(scores)])
        np.testing.assert_array_equal(past, agent.past)
        self.assertEqual(agent.optimizer.steps, 1)
        self.assertEqual(agent.seen, 1)

    def test_whole_model_learns_and_frozen_copy_only_updates_history(self):
        initial = Predictor(4)
        trained = pretrain(4, 8)
        frozen = Learner(copy.deepcopy(trained), frozen=True)
        online = Learner(copy.deepcopy(trained))
        for t, command in enumerate(self.commands[0]):
            change = self.obs[0, t + 1] - self.obs[0, t]
            for agent in (frozen, online):
                agent.observe(command, change)
        np.testing.assert_array_equal(frozen.past, online.past)
        self.assertEqual(online.optimizer.steps, 42)
        for before, after, fixed, adapted in zip(
            initial.weights, trained.weights, frozen.model.weights, online.model.weights, strict=True
        ):
            self.assertFalse(np.array_equal(before, after))
            np.testing.assert_array_equal(after, fixed)
            self.assertFalse(np.array_equal(after, adapted))
