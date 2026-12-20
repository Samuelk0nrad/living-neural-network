import copy
import unittest

import numpy as np

from lab.continual.core import train
from lab.continual.data import SHAPES, datasets, with_reward
from lab.continual.value import ValueAgent, ValuePredictor, examples, pack
from lab.continual.worlds import generate


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.obs, self.u, self.r = generate(np.random.default_rng(42), 4, 12, family="contact", sensors=5, motors=3)
        self.data = examples(self.obs, self.u, self.r, 8)

    def test_end_to_end_derivatives_of_all_parameters(self):
        for motion in (False, True):
            model = ValuePredictor(17, width=8, features=7, motion=motion)
            rng = np.random.default_rng(88)
            if motion:
                model.readout[4][:] = rng.normal(0, 0.1, model.readout[4].shape)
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
                self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=1e-8)

    def test_sensor_permutation_does_not_change_action_score(self):
        model = ValuePredictor(9, motion=True)
        train(model, datasets(3, 32, shapes=SHAPES, prepare=examples), 3, epochs=1)
        packed, actions, _ = self.data
        past, now = packed[:, :-1], packed[:, -1, 3:]
        predicted, value = model.forecast(past, now, actions)
        order = [4, 3, 0, 2, 1]
        swapped = np.concatenate((past[:, :, :3], past[:, :, 3:][:, :, order]), axis=2)
        pred2, val2 = model.forecast(swapped, now[:, order], actions)
        np.testing.assert_allclose(predicted[:, order], pred2, atol=1e-12)
        np.testing.assert_allclose(value, val2, atol=1e-12)

    def test_online_targets_equal_causal_training_examples(self):
        frames = with_reward(self.obs, self.r)[0]
        agent = ValueAgent(ValuePredictor(8, motion=True), "slow", 1)
        agent.connect(6, 3)
        packed, _, target = self.data
        for t, command in enumerate(self.u[0]):
            before = frames[t]
            np.testing.assert_array_equal(pack(agent.past, before[:-1]), packed[t])
            agent.observe(command, frames[t + 1] - before, before=before)
            np.testing.assert_allclose(agent.learning.rows[-1][-1], target[t])
        saved = copy.deepcopy(agent)
        agent.choose(frames[-1], self.u[0], horizon=4)
        np.testing.assert_array_equal(agent.past, saved.past)
        self.assertEqual(agent.learning.seen, len(self.u[0]))
        for w, v in zip(agent.model.weights, saved.model.weights, strict=True):
            np.testing.assert_array_equal(w, v)
        agent.connect(2, 1)
        agent.observe(np.ones(1), np.array([0.3, 0.5]), before=np.zeros(2))
        self.assertEqual(agent.learning.optimizer.steps, 13)
