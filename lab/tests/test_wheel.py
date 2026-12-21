"""Mechanical bench checks for the reaction wheel. No policy is evaluated."""

import json
import unittest
from copy import deepcopy
from math import cos, dist, exp, pi, sin

import numpy as np

from lab.continual.wheel import HEIGHT, SUBSTEPS, Wheel
from lab.transfer import TICKS
from lab.worlds.base import DT

SEEDS = range(43000, 43012)


def momentum(body):
    absolute = body.velocity + body.wheel_speed
    return body.inertia * body.velocity + body.rotor_inertia * absolute


def energy(body):
    absolute = body.velocity + body.wheel_speed
    return (
        0.5 * body.inertia * body.velocity**2
        + 0.5 * body.rotor_inertia * absolute**2
        + body.gravity_torque * (1 + cos(body.angle))
    )


class WheelTests(unittest.TestCase):
    def test_seeded_hidden_wires_and_unstable_start(self):
        signs, assignments = set(), set()
        for seed in SEEDS:
            body, copy = Wheel(seed), Wheel(seed)
            self.assertEqual(body.view(), copy.view())
            self.assertTrue(0.03 <= abs(body.angle) <= 0.08)
            self.assertEqual((body.velocity, body.wheel_speed, body.rotation), (0, 0, 0))
            self.assertEqual((body.motors, body.crashes), (1, 0))
            self.assertGreater(body.angle * body._accelerations(body.angle, 0, 0, 0)[0], 0)
            self.assertLess(body.gravity_torque * abs(sin(body.angle)), body.stall)
            signs.add(body._motor)
            assignments.add(tuple(body._order))
            self.assertEqual(body.step([0.72]), copy.step([0.72], ticks=TICKS))
            self.assertEqual(body.view(), copy.view())
            physical = np.array([sin(body.angle), body.velocity / 10, body.wheel_speed / 100])
            self.assertFalse(body.observation.flags.writeable)
            np.testing.assert_array_equal(body.observation, physical[body._order] * body._sign)
            np.testing.assert_array_equal(body.observation, copy.observation)
        self.assertEqual(signs, {-1, 1})
        self.assertGreater(len(assignments), 1)

    def test_internal_torque_and_back_emf_match_free_rotor_solution(self):
        for seed in SEEDS:
            body = Wheel(seed)
            body.gravity_torque = body.friction = body.angle = 0.0
            k = body.stall / body.free_speed * (1 / body.inertia + 1 / body.rotor_inertia)
            body.step([body._motor], ticks=21)
            t = DT * 21
            speed = body.free_speed * (1 - exp(-k * t))
            rotation = body.free_speed * t - speed / k
            self.assertAlmostEqual(momentum(body), 0.0, places=14)
            self.assertAlmostEqual(body.wheel_speed, speed, delta=2e-7)
            self.assertAlmostEqual(body.rotation, rotation, delta=3e-8)
            fraction = body.rotor_inertia / (body.rotor_inertia + body.inertia)
            self.assertAlmostEqual(body.angle, -fraction * body.rotation, places=13)
            self.assertAlmostEqual(body.velocity, -fraction * body.wheel_speed, places=13)
            self.assertEqual(body._accelerations(0, 0, body.free_speed, 1), (0, 0))
            self.assertLess(body._accelerations(0, 0, body.free_speed + 1, 1)[1], 0)
            body.step([-body._motor], ticks=60)
            self.assertLess(body.wheel_speed, 0)
            self.assertGreater(body.velocity, 0)
            self.assertAlmostEqual(momentum(body), 0.0, places=14)

    def test_free_energy_and_passive_dissipation(self):
        for seed in SEEDS:
            damped = Wheel(seed)
            damped.angle, damped.velocity, damped.wheel_speed = 0.91, 1.1, 13.0
            free = deepcopy(damped)
            free.friction = free.stall = 0.0
            initial = previous = energy(free)
            for _ in range(1000):
                free.step([0], ticks=1)
                damped.step([0], ticks=1)
                self.assertAlmostEqual(energy(free) / initial, 1.0, delta=2e-8)
                self.assertLessEqual(energy(damped), previous + 1e-13)
                previous = energy(damped)
            self.assertLess(previous, initial)

    def test_power_and_momentum_balance_under_load(self):
        body = Wheel(43000)
        q, v, w = 1.2, -3.4, 25.0
        for voltage in (-1.0, -0.5, 0.0, 0.75, 1.0):
            a, b = body._accelerations(q, v, w, voltage)
            gravity = body.gravity_torque * sin(q)
            torque = body.inertia * a + body.rotor_inertia * (a + b)
            self.assertAlmostEqual(torque, gravity - body.friction * v, places=13)
            power = body.inertia * v * a + body.rotor_inertia * (v + w) * (a + b) - gravity * v
            supplied = body.stall * voltage * w
            losses = body.friction * v**2 + body.stall / body.free_speed * w**2
            self.assertAlmostEqual(power, supplied - losses, places=12)

    def test_upright_and_down_scores_and_unrestricted_rotation(self):
        body = Wheel(43000)
        for angle, score in ((0.0, 1.0), (pi, -1.0)):
            body.angle = angle
            self.assertAlmostEqual(body.step([0], ticks=1), score, places=14)
        body.velocity = 12.0
        body.step([0], ticks=50)
        self.assertGreater(body.angle, 2 * pi)
        self.assertEqual(body.crashes, 0)

    def test_same_physical_ticks_across_command_intervals_and_view_geometry(self):
        def replay(ticks):
            body = Wheel(43001)
            poses = []
            for value in (0.8, -1.0, 0.15):
                for _ in range(20 // ticks):
                    score = body.step([value], ticks=ticks, on_tick=lambda: poses.append(body.view()))
                    self.assertAlmostEqual(score, sum(cos(p["angle"]) for p in poses[-ticks:]) / ticks)
            self.assertEqual(len(poses), 60)
            self.assertEqual(body.crashes, 0)
            return poses

        poses = replay(1)
        for ticks in (2, 4, 5):
            self.assertEqual(replay(ticks), poses)
        self.assertEqual(json.loads(json.dumps(poses, allow_nan=False)), poses)
        self.assertGreater(max(abs(p["rotation"]) for p in poses), 2 * pi)
        for pose in poses:
            self.assertEqual(pose["pivot"], [0, 0, HEIGHT])
            self.assertEqual(pose["target"], [0, 0, HEIGHT + pose["length"]])
            self.assertAlmostEqual(dist(pose["hub"], pose["pivot"]), pose["length"])
            self.assertAlmostEqual(pose["hub"][0], pose["length"] * sin(pose["angle"]))
            self.assertAlmostEqual(pose["hub"][2], HEIGHT + pose["length"] * cos(pose["angle"]))
            self.assertGreater(pose["hub"][2], pose["radius"])

    def test_tick_convergence_with_eight_times_finer_substeps(self):
        inputs = [(1, 9), (-0.9, 17), (0.65, 13), (-0.2, 33), (-1, 15), (0, 70), (0.9, 47)]
        for seed in SEEDS:
            body = Wheel(seed)
            body.angle, body.velocity, body.wheel_speed = 2.35, 1.1, 15.0
            reference = deepcopy(body)
            for command, ticks in inputs:
                for _ in range(ticks):
                    body.step([command], ticks=1)
                    for _ in range(8 * SUBSTEPS):
                        reference._advance(command * reference._motor, DT / (8 * SUBSTEPS))
                    for key in ("angle", "velocity", "wheel_speed", "rotation"):
                        self.assertAlmostEqual(getattr(body, key), getattr(reference, key), delta=5e-7)

    def test_reflection_and_invalid_commands(self):
        left, right = Wheel(43002), Wheel(43002)
        right.angle = -left.angle
        for action in (None, [], [1, 2], [[0]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                left.step(action, on_tick=lambda: self.fail("Advanced after invalid command"))
        for ticks in (False, 0, -4, 1.1):
            with self.assertRaises(ValueError):
                left.step([1], ticks=ticks)
        for command in (1, -1, 0.0, 0.6):
            clipped = 8 * command if abs(command) == 1 else command
            self.assertEqual(left.step([clipped]), right.step([-command]))
            np.testing.assert_array_equal(left.observation, -right.observation)
            for name in ("angle", "rotation", "velocity", "wheelSpeed"):
                self.assertEqual(left.view()[name], -right.view()[name])


if __name__ == "__main__":
    unittest.main()
