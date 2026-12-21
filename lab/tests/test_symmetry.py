import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, context_learning, symmetry
from lab.continual.context import ContextAgent
from lab.continual.core import advance
from lab.continual.data import with_reward
from lab.continual.worlds import generate


class SignTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        net = balanced.BalancedProbe(330, "motion", True, width=8, features=7)
        net.importance[2][:] = rng.normal(0, 0.3, 7)
        self.net = context_learning.calibrate(net, "full-slope")
        x, u, r = generate(rng, 2, 12, family="lattice", sensors=5, motors=3)
        self.frames = with_reward(x, r)[0]
        self.actions, self.candidates = u

    def connect(self, mode, sensor=1, motor=1):
        if mode is None:
            agent = ContextAgent(self.net, "frozen", 43000)
        else:
            agent = symmetry.SignAgent(self.net, 43000, mode)
        agent.connect(6, 3)
        frames = self.frames.copy()
        frames[:, :-1] *= sensor
        for i, u in enumerate(self.actions * motor):
            agent.observe(u, frames[i + 1] - frames[i], before=frames[i])
        return agent, frames[-1]

    def test_plain_and_averaged_forecasts_match_independent_views(self):
        for mode, signs in symmetry.SIGNS.items():
            with self.subTest(mode=mode):
                net, x = self.connect(mode)
                expected = []
                for sensor, motor in signs:
                    base, y = self.connect(None, sensor, motor)
                    expected.append(base.forecasts(y, motor * self.candidates, horizon=2))
                actual = net.forecasts(x, self.candidates, horizon=2)
                np.testing.assert_array_equal(actual, np.mean(expected, axis=0))
                chosen = net.choose(x, self.candidates, horizon=2)
                np.testing.assert_array_equal(chosen, self.candidates[actual.sum(axis=1).argmax()])

    def test_predictions_are_invariant_to_reversing_the_same_wire_convention(self):
        for mode in symmetry.MODES:
            with self.subTest(mode=mode):
                agent, x = self.connect(mode)
                scores = agent.forecasts(x, self.candidates, horizon=2)
                for s, m in agent.views:
                    reversed_agent, y = self.connect(mode, s, m)
                    reflected = reversed_agent.forecasts(y, m * self.candidates, horizon=2)
                    np.testing.assert_allclose(reflected, scores, atol=1e-12, rtol=0)

    def test_shared_sensor_uses_one_mean_displacement_before_scoring(self):
        a, x = self.connect(None)
        b, y = self.connect(None, -1, 1)
        u = self.candidates
        d = (self.net.dynamics.predict(a.past, u) - self.net.dynamics.predict(b.past, u)) / 2
        first = self.net.adjust(a.memory, a.past)
        reflected = self.net.adjust(b.memory, b.past)
        positive = self.net.score(x[:-1] + d, first)
        negative = self.net.score(y[:-1] - d, reflected)
        shared, frame = self.connect("shared-sensor")
        scores = shared.forecasts(frame, u, horizon=2)
        np.testing.assert_allclose(scores[:, 0], (positive + negative) / 2, atol=1e-14)
        next_a = self.net.dynamics.predict(advance(a.past, u, d), u)
        next_b = self.net.dynamics.predict(advance(b.past, u, -d), u)
        endpoint = x[:-1] + d + (next_a - next_b) / 2
        expected = (self.net.score(endpoint, first) + self.net.score(-endpoint, reflected)) / 2
        np.testing.assert_allclose(scores[:, 1], expected, atol=1e-14)
        separate, frame = self.connect("sensor")
        self.assertGreater(np.max(np.abs(scores - separate.forecasts(frame, u, horizon=2))), 1e-12)

    def test_forecasts_never_overwrite_real_experience(self):
        agent, x = self.connect("shared-four")
        past, memory = agent.past.copy(), agent.memory.copy()
        u, y = self.candidates.copy(), x.copy()
        first = agent.forecasts(x, self.candidates, horizon=3)
        other = agent.forecasts(x, self.candidates[::-1], horizon=3)
        np.testing.assert_allclose(other[::-1], first, atol=1e-12)
        np.testing.assert_array_equal(agent.past, past)
        np.testing.assert_array_equal(agent.memory, memory)
        np.testing.assert_array_equal(self.candidates, u)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(agent.learning.seen, len(self.actions))
        self.assertIsNone(agent.learning.optimizer)

    def test_shared_four_uses_four_motion_forecasts_but_two_distinct_reward_views(self):
        agent, x = self.connect("shared-four")
        with (
            patch.object(self.net, "score", wraps=self.net.score) as score,
            patch.object(self.net.dynamics, "predict", wraps=self.net.dynamics.predict) as predict,
        ):
            agent.forecasts(x, self.candidates, horizon=2)
        self.assertEqual(predict.call_count, 8)
        self.assertEqual(score.call_count, 4)

    def test_invalid_modes_and_empty_forecasts(self):
        with self.assertRaises(ValueError):
            self.connect("unknown")
        agent, x = self.connect("joint")
        with self.assertRaises(ValueError):
            agent.forecasts(x, self.candidates, horizon=0)
