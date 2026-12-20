"""Kinematic checks on toy seeds only. No learner or evaluation run is involved."""

import unittest
from copy import deepcopy
from math import cos, exp, pi, remainder, sin, tanh, tau

import numpy as np

from lab.continual.rover import TRACK, Rover
from lab.continual.worlds import FAMILIES
from lab.transfer import TICKS
from lab.worlds.base import DT


def command_for(body, left, right):
    """Invert the hidden motor cable in tests to prescribe wheel speeds."""
    action = np.empty(2)
    action[body._order] = np.array([left, right]) / (body._gain * body._polarity)
    return action


def travel(speed, lag, time):
    """Continuous distance from rest under a fixed first-order speed request."""
    return speed * (time - lag * (1 - exp(-time / lag)))


class RoverTests(unittest.TestCase):
    def test_seeded_hidden_mechanics_are_fixed_and_repeatable(self):
        self.assertNotIn("rover", FAMILIES)
        bodies = [Rover(seed) for seed in (3, 5, 6)]
        self.assertEqual(len({tuple(b._order) for b in bodies}), 2)
        self.assertGreater(len({tuple(b._polarity) for b in bodies}), 1)
        self.assertEqual(len({tuple(b.observation) for b in bodies}), 3)
        self.assertEqual(len({b._heading for b in bodies}), 3)
        self.assertEqual(len({b._lag for b in bodies}), 3)
        for seed, body in zip((3, 5, 6), bodies, strict=True):
            self.assertEqual((body.motors, body.crashes, body.observation.shape), (2, 0, (2,)))
            self.assertTrue(0.45 <= np.linalg.norm(body.observation) <= 1.15)
            self.assertTrue(0.05 <= body._lag <= 0.12)
            self.assertTrue(((0.8 <= body._gain) & (body._gain <= 1.4)).all())
            self.assertNotEqual(*body._gain)
            self.assertCountEqual(body._order, [0, 1])
            self.assertTrue((abs(body._polarity) == 1).all())
            other = Rover(seed)
            goal = body.observation
            with self.assertRaises(ValueError):
                goal[0] = 0
            for action in np.random.default_rng(seed).uniform(-1, 1, (20, 2)):
                self.assertEqual(body.step(action), other.step(action))
                np.testing.assert_array_equal(body.observation, other.observation)
                np.testing.assert_array_equal(body._target, goal)
                np.testing.assert_array_equal(body.observation, goal - body._position)

    def test_straight_travel_lag_and_arm_reward_at_each_tick(self):
        body = Rover(3)
        body._heading = 0.0
        body._target[:] = [0.6, 0]
        self.assertEqual(TICKS * DT, 0.1)
        speed = 0.5
        action = command_for(body, speed, speed)
        for sample in range(1, 5):
            actual = body.step(action)
            times = [(sample * 5 - i) * 0.02 for i in range(4, -1, -1)]
            distances = [0.6 - travel(speed, body._lag, t) for t in times]
            expected = sum(1 - 2 * tanh(distance / 0.4) for distance in distances) / 5
            self.assertAlmostEqual(actual, expected, places=14)
            np.testing.assert_allclose(body.observation, [distances[-1], 0], atol=1e-14)
            np.testing.assert_allclose(body._speed, speed * (1 - exp(-times[-1] / body._lag)), atol=1e-14)
        before = body._speed.copy()
        body.step([0, 0])
        np.testing.assert_allclose(body._speed, before * exp(-0.1 / body._lag), atol=1e-14)

    def test_pivot_follows_a_circle_and_wraps_heading(self):
        body = Rover(5)
        heading = body._heading
        action = command_for(body, 0, 0.6)
        radius = TRACK / 2
        for step in range(1, 101):
            body.step(action)
            angle = heading + travel(0.6, body._lag, step * 0.1) / TRACK
            expected = radius * np.array([sin(angle) - sin(heading), cos(heading) - cos(angle)])
            np.testing.assert_allclose(body._position, expected, atol=1e-13)
            self.assertTrue(-pi <= body._heading <= pi)
            self.assertAlmostEqual(body._heading, remainder(angle, tau), places=12)

    def test_in_place_spin_and_unbounded_nearly_straight_motion(self):
        body = Rover(6)
        original = body.observation
        heading = body._heading
        action = command_for(body, -0.5, 0.5)
        for _ in range(20):
            body.step(action)
        np.testing.assert_allclose(body.observation, original, atol=1e-14)
        angle = heading + travel(1.0, body._lag, 2.0) / TRACK
        self.assertAlmostEqual(body._heading, remainder(angle, tau), places=12)
        straight = Rover(6)
        near = deepcopy(straight)
        for _ in range(60):
            straight.step(command_for(straight, 0.7, 0.7))
            near.step(command_for(near, 0.7, 0.7 + 1e-13))
        self.assertGreater(np.linalg.norm(straight._position), 4.0)
        np.testing.assert_allclose(near._position, straight._position, rtol=0, atol=1e-11)
        self.assertEqual(straight.crashes, 0)

    def test_delay_is_exactly_one_sample_and_owns_its_buffer(self):
        for seed in (3, 5, 6):
            standard, delayed = Rover(seed), Rover(seed, delayed=True)
            pending = np.zeros(2)
            for command in np.random.default_rng(seed).uniform(-1.5, 1.5, (50, 2)):
                np.testing.assert_array_equal(standard.observation, delayed.observation)
                self.assertEqual(standard.step(pending), delayed.step(command))
                np.testing.assert_array_equal(standard._speed, delayed._speed)
                self.assertEqual(standard._heading, delayed._heading)
                pending = command.copy()
                command.fill(0)
            np.testing.assert_array_equal(standard.observation, delayed.observation)

    def test_invalid_commands_leave_the_physics_and_delay_queue_untouched(self):
        for delayed in (False, True):
            body = Rover(3, delayed)
            reference = deepcopy(body)
            self.assertEqual(body.step([4.0, -3.0]), reference.step([1.0, -1.0]))
            for invalid in ([0], [[0, 0]], [np.inf, 0], [1, np.nan]):
                with self.assertRaises(ValueError):
                    body.step(invalid)
            for command in ([1, 1], [1, -1], [0, 0]):
                self.assertEqual(body.step(command), reference.step(command))
                np.testing.assert_array_equal(body.observation, reference.observation)
