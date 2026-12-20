import unittest

import numpy as np

from lab.continual.alignment import ScrambledBody
from lab.continual.context import ContextPredictor, examples
from lab.continual.goals import shifted_examples
from lab.continual.units import UnitBody, in_varied_units, visit
from lab.continual.worlds import generate


class UnitTests(unittest.TestCase):
    def test_scales_are_per_wire_per_episode_and_leave_reward_labels_alone(self):
        observations, commands, rewards = generate(
            np.random.default_rng(42), 16, 32, family="contact", sensors=5, motors=3
        )

        def raw(obs, actions, labels, history):
            return obs, actions, labels

        native = shifted_examples(raw, 60)(observations, commands, rewards, 8)
        altered = shifted_examples(in_varied_units(raw, 60), 60)(observations, commands, rewards, 8)
        np.testing.assert_array_equal(native[1], altered[1])
        np.testing.assert_array_equal(native[2], altered[2])
        factors = altered[0][:, 1:2] / native[0][:, 1:2]
        self.assertTrue(((factors >= 0.25) & (factors <= 4)).all())
        self.assertTrue((factors[:, 0] == 1).any(axis=0).all())
        self.assertTrue((factors[:, 0] != 1).any(axis=0).all())
        np.testing.assert_allclose(native[0] * factors, altered[0], atol=1e-14)
        inputs = shifted_examples(in_varied_units(examples, 60), 60)(observations, commands, rewards, 8)
        np.testing.assert_array_equal(inputs[-1][:, -1], native[2].ravel())

    def test_visible_unit_changes_do_not_change_the_problem(self):
        seed = 13000
        normal = ScrambledBody("slide", seed, 1.0)
        quarter = ScrambledBody("slide", seed, 0.25)
        bodies = [UnitBody("slide", seed, key) for key in ("original", "quarter", "random")]
        self.assertTrue(np.all(bodies[2].units != 1))
        for action in np.random.default_rng(11).uniform(-1, 1, (200, 3)):
            reward = normal.step(action)
            self.assertEqual(quarter.step(action), reward)
            for body in bodies:
                self.assertEqual(body.step(action), reward)
            np.testing.assert_array_equal(bodies[0].observation, normal.observation)
            np.testing.assert_array_equal(bodies[1].observation, quarter.observation)
            np.testing.assert_allclose(bodies[2].observation / bodies[2].units, normal.observation, atol=1e-14)

    def test_frozen_deployment_and_neutral_control(self):
        net = ContextPredictor(60, weighted=True)
        seed = 13000
        initial = [w.copy() for w in net.weights]
        generated = UnitBody("slide", seed, "original")
        scores = visit(net, generated, seed)
        self.assertAlmostEqual(scores["late"], np.mean(generated.body.scores[-100:]))
        self.assertEqual(len(generated.body.scores), 200)
        for actual, expected in zip(net.weights, initial, strict=True):
            np.testing.assert_array_equal(actual, expected)
        scores = visit(None, UnitBody("slide", seed, "original"), seed)
        reference = UnitBody("slide", seed, "original")
        self.assertAlmostEqual(scores["mean"], np.mean([reference.step(np.zeros(3)) for _ in range(200)]))
