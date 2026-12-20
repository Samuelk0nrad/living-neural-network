import unittest

import numpy as np

from lab.transfer import TICKS
from lab.transfer.generate import generate
from lab.worlds.base import DT


class GenerateTests(unittest.TestCase):
    def test_paired_runs_keep_the_same_inputs_even_across_batches(self):
        fixed, varied, replay = (np.random.default_rng(42) for _ in range(3))
        for _ in range(2):
            x, u = generate(varied, 64, 32)
            y, v = generate(fixed, 64, 32, randomized=False)
            repeat_x, repeat_u = generate(replay, 64, 32)
            np.testing.assert_array_equal(x, repeat_x)
            np.testing.assert_array_equal(u, repeat_u)
            np.testing.assert_array_equal(x[:, 0], y[:, 0])
            np.testing.assert_array_equal(u, v)
            self.assertTrue(np.all(np.any(x[:, 1] != y[:, 1], axis=1)))

    def test_first_command_drives_exactly_one_decision_in_both_families(self):
        # With midpoint coefficients, the dynamics are isotropic and start at rest.
        # Rotating or swapping either set of axes preserves displacement length.
        def distance_per_unit_command(spring):
            x = v = load = speed = 0.0
            for _ in range(TICKS):
                pull = spring * (load - x)
                v += DT * (13 + pull - 4 * v) / 1.1
                speed += DT * (-pull - 4 * speed) / 0.9
                x += DT * v
                load += DT * speed
            return x

        x, u = generate(np.random.default_rng(17), 128, 3, randomized=False)
        ratio = np.linalg.norm(x[:, 1] - x[:, 0], axis=1) / np.linalg.norm(u[:, 0], axis=1)
        free = np.isclose(ratio, distance_per_unit_command(0))
        coupled = np.isclose(ratio, distance_per_unit_command(30))
        self.assertTrue(free.any() and coupled.any())
        self.assertTrue((free ^ coupled).all())

    def test_bounded_long_rollout_and_causal_prefix(self):
        x, u = generate(np.random.default_rng(6), 32, 500)
        self.assertEqual(x.shape, (32, 501, 2))
        self.assertEqual(u.shape, (32, 500, 2))
        self.assertTrue((np.abs(x) <= 2.5).all())
        self.assertTrue((np.abs(u) <= 1).all())
        prefix, commands = generate(np.random.default_rng(6), 32, 9)
        np.testing.assert_array_equal(x[:, :10], prefix)
        np.testing.assert_array_equal(u[:, :9], commands)

    def test_requires_positive_dimensions(self):
        for count, steps in ((0, 1), (1, 0), (-1, 2)):
            with self.assertRaises(ValueError):
                generate(np.random.default_rng(1), count, steps)
