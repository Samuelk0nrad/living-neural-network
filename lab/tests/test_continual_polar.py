import unittest
from copy import deepcopy

import numpy as np

from lab.continual.polar import MAX_RADIUS, MIN_RADIUS, PolarArm
from lab.transfer import TICKS
from lab.worlds.base import closeness


class PolarArmTests(unittest.TestCase):
    def test_reproducible_pose_immutable_readings_and_tick_rate(self):
        a, b = PolarArm(91), PolarArm(91)
        self.assertEqual(a.view(), b.view())
        self.assertEqual(a.observation.shape, (4,))
        with self.assertRaises(ValueError):
            a.observation[0] = 1
        start = a.view()
        reward = a.step(np.zeros(2))
        self.assertEqual(a.view(), start)
        self.assertAlmostEqual(reward, closeness(np.linalg.norm(a.target - a.hand), 0.4))
        for command in np.random.default_rng(42).uniform(-1, 1, (80, 2)):
            poses = []
            self.assertEqual(a.step(command, on_tick=lambda poses=poses: poses.append(a.view())), b.step(command))
            self.assertEqual(len(poses), TICKS)
            self.assertEqual(poses[-1], b.view())
            np.testing.assert_array_equal(a.observation, b.observation)
            self.assertLessEqual(MIN_RADIUS, a.radius)
            self.assertLessEqual(a.radius, MAX_RADIUS)

    def test_inward_motion_increases_spin_without_inventing_angular_momentum(self):
        body = PolarArm(2)
        body.radius = 0.7
        body.radial_speed = -0.25
        body.angular_speed = 1.1
        body._damping[:] = 0

        def momentum():
            return (body.inertia + body.mass * body.radius**2) * body.angular_speed

        start = momentum()
        body.step([0, 0])
        self.assertAlmostEqual(momentum(), start, places=14)
        self.assertLess(body.radius, 0.7)
        self.assertGreater(body.angular_speed, 1.1)

    def test_finite_commands_and_physical_limits(self):
        b = PolarArm(91)
        for bad in ([1], [np.inf, 0], [0, np.nan], [0, 1, 1]):
            with self.assertRaises(ValueError):
                b.step(bad)
        other = deepcopy(b)
        for _ in range(50):
            self.assertEqual(b.step([200, -20]), other.step([1, -1]))
            self.assertLessEqual(MIN_RADIUS, b.radius)
            self.assertLessEqual(b.radius, MAX_RADIUS)
        self.assertEqual(b.view(), other.view())
