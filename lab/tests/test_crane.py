"""Mechanical checks for the crane. No policy is evaluated on this body."""

import unittest
from copy import deepcopy
from math import cos, dist, exp, sin

import numpy as np

from lab.continual.crane import GRAVITY, HEIGHT, LIMIT, SUBSTEPS, Crane
from lab.transfer import TICKS
from lab.worlds.base import DT, closeness


class CraneTests(unittest.TestCase):
    def test_idle_poses_and_anonymous_readings(self):
        body = Crane(1)
        initial = body.view()
        poses = []
        body.step([0], on_tick=lambda: poses.append(body.view()))
        self.assertEqual(poses, [initial] * TICKS)
        self.assertEqual(initial["pivot"], [0, 0, HEIGHT])
        self.assertEqual(initial["target"], [body.goal, 0, HEIGHT - body.length])
        self.assertEqual(body.observation.shape, (5,))
        self.assertFalse(body.observation.flags.writeable)
        self.assertEqual(np.count_nonzero(body.observation), 1)

    def test_rigid_link_and_reward_at_every_tick_including_rail_stops(self):
        body = Crane(2)
        for direction in (1, -1):
            for _ in range(50):
                poses = []
                reward = body.step(
                    [direction * body._motor], ticks=4, on_tick=lambda poses=poses: poses.append(body.view())
                )
                self.assertEqual(len(poses), 4)
                for pose in poses:
                    self.assertLessEqual(abs(pose["pivot"][0]), LIMIT)
                    self.assertAlmostEqual(dist(pose["pivot"], pose["load"]), body.length, places=14)
                    self.assertAlmostEqual(pose["load"][0] - pose["pivot"][0], body.length * sin(pose["angle"]))
                expected = [closeness(dist(p["load"], p["target"]), 0.4) for p in poses]
                self.assertAlmostEqual(reward, sum(expected) / 4, places=14)
            self.assertEqual(body.x, direction * LIMIT)
            self.assertEqual(body.speed, 0.0)

    def test_first_order_servo_moves_pivot_while_load_lags(self):
        body = Crane(3)
        body.step([0.75 * body._motor], ticks=4)
        requested = 0.75 * body.authority
        speed = requested * (1 - exp(-4 * DT / body.lag))
        self.assertAlmostEqual(body.speed, speed, places=14)
        self.assertAlmostEqual(body.x, requested * 4 * DT - body.lag * speed, places=14)
        self.assertLess(body.load[0], body.x)

    def test_stop_impulse_conserves_tangential_load_speed(self):
        h = DT / SUBSTEPS
        for sign in (-1, 1):
            body = Crane(4)
            body.speed = 0.6 * sign
            body.x = LIMIT * sign - 0.5 * h * body.speed
            # Constant incoming speed and vertical rod. No torque precedes impact.
            body._advance(body.speed, h)
            self.assertEqual((body.x, body.speed), (sign * LIMIT, 0))
            self.assertAlmostEqual(body.spin * body.length, 0.6 * sign, places=14)

    def test_free_swing_conserves_energy_without_damping_and_loses_it_with_damping(self):
        def energy(body):
            return 0.5 * (body.length * body.spin) ** 2 + GRAVITY * body.length * (1 - cos(body.angle))

        damped = Crane(5)
        damped.angle = 0.6
        free = deepcopy(damped)
        free.damping = 0
        initial = previous = energy(damped)
        for _ in range(100):
            free.step([0])
            damped.step([0])
            self.assertAlmostEqual(energy(free) / initial, 1.0, delta=1e-4)
            self.assertLess(energy(damped), previous)
            previous = energy(damped)
        self.assertLess(previous, 0.5 * initial)

    def test_horizontal_reflection_preserves_reward_and_negates_all_readings(self):
        left, right = Crane(6), Crane(6)
        right.goal = -left.goal
        for action in [1.0] * 30 + [-1.0] * 50 + [0.0] * 5:
            self.assertEqual(left.step([action]), right.step([-action]))
            self.assertEqual(left.load, (-right.load[0], right.load[1]))
            np.testing.assert_array_equal(left.observation, -right.observation)

    def test_actions_are_clipped_and_invalid_actions_do_not_advance(self):
        body, reference = Crane(7), Crane(7)
        for sign in (-1, 1):
            self.assertEqual(body.step([2 * sign]), reference.step([sign]))
        for invalid in (1, [], [1, 1], [[0]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                body.step(invalid, on_tick=lambda: self.fail("Advanced after invalid action"))
            self.assertEqual(body.view(), reference.view())
            np.testing.assert_array_equal(body.observation, reference.observation)
