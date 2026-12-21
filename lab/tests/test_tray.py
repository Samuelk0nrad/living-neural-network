"""Mechanical tests only. No learner or model selection uses this test body."""

import unittest
from copy import deepcopy
from math import exp, sin

import numpy as np

from lab.continual.tray import GRAVITY, LIMIT, TiltTray
from lab.transfer import TICKS
from lab.worlds.base import DT


class TrayTests(unittest.TestCase):
    def test_level_no_motion_and_one_view_for_each_tick(self):
        tray = TiltTray(1)
        initial = tray.view()
        frames = []
        tray.step([0, 0], on_tick=lambda: frames.append(tray.view()))
        self.assertEqual(frames, [initial] * TICKS)
        self.assertEqual(tray.observation.shape, (6,))
        self.assertFalse(tray.observation.flags.writeable)

    def test_constant_tilt_matches_damped_solution_including_the_seven_fifths_inertia(self):
        tray = TiltTray(2)
        tray.angles[:] = [0.19, 0.0]
        tray.position[:] = 0
        for _ in range(10):
            tray._tick(tray.angles.copy())
        a = 5 * GRAVITY * sin(0.19) / 7
        seconds = 10 * DT
        speed = a * (1 - exp(-tray._drag * seconds)) / tray._drag
        distance = (a * seconds - speed) / tray._drag
        np.testing.assert_allclose(tray.position, [distance, 0], atol=1e-14)
        np.testing.assert_allclose(tray.velocity, [speed, 0], atol=1e-14)

    def test_independent_copies_agree_and_invalid_commands_do_not_move_ball(self):
        tray = TiltTray(5)
        copy = deepcopy(tray)
        for command in [[1, -1], [0.8, -0.5], [0, 0]]:
            self.assertEqual(tray.step(command), copy.step(command))
            self.assertEqual(tray.view(), copy.view())
        for bad in ([0], [1, 2, 3], [np.nan, 0]):
            with self.assertRaises(ValueError):
                tray.step(bad)
            self.assertEqual(tray.view(), copy.view())

    def test_bounce_keeps_center_inside_the_rails(self):
        tray = TiltTray(7)
        tray.position[:] = [LIMIT, -LIMIT]
        tray.velocity[:] = [1, -1]
        tray.step([0, 0])
        self.assertLess(tray.velocity[0], 0)
        self.assertGreater(tray.velocity[1], 0)
        self.assertTrue((abs(tray.velocity) < 1).all())
        for _ in range(120):
            tray.step([1, 1])
            self.assertTrue((abs(tray.position) <= LIMIT).all())
