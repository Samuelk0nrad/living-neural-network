import unittest
from copy import deepcopy

import numpy as np

from lab.continual.worlds import FAMILIES, HOLDOUT, Batch, generate


class WorldTests(unittest.TestCase):
    def test_batch_replays_generator_in_order_at_different_port_counts(self):
        for family in FAMILIES:
            for sensors, motors in ((1, 1), (2, 2), (3, 2), (4, 3), (8, 2), (11, 5)):
                with self.subTest(family=family, sensors=sensors, motors=motors):
                    options = {"family": family, "sensors": sensors, "motors": motors}
                    x, u, r = generate(np.random.default_rng(16), 6, 8, **options)
                    self.assertEqual(x.shape, (6, 9, sensors))
                    self.assertEqual(u.shape, (6, 8, motors))
                    self.assertEqual(r.shape, (6, 8))
                    self.assertTrue((np.abs(u) <= 1).all())
                    d2 = (x[:, 1:, :2] ** 2).sum(axis=2)
                    np.testing.assert_allclose(r, 2 / (1 + d2 / 0.6**2) - 1)

                    batch = Batch(np.random.default_rng(16), 6, **options)
                    np.testing.assert_array_equal(batch.observation, x[:, 0])
                    for t in range(8):
                        np.testing.assert_array_equal(batch.step(u[:, t]), r[:, t])
                        np.testing.assert_array_equal(batch.observation, x[:, t + 1])

    def test_initial_states_and_exploration_match_across_conditions(self):
        x, u, _ = generate(np.random.default_rng(10), 32, 12, family="slide")
        for family in FAMILIES:
            variants = []
            for randomized in (False, True):
                y, v, _ = generate(
                    np.random.default_rng(10), 32, 12, family=family, randomized=randomized
                )
                np.testing.assert_array_equal(x[:, 0], y[:, 0])
                np.testing.assert_array_equal(u, v)
                variants.append(y[:, 1:])
            self.assertFalse(np.allclose(*variants))

    def test_copied_states_respond_to_each_motor_without_changing_original(self):
        batch = Batch(np.random.default_rng(91), 8, family="lattice", sensors=8, motors=3)
        batch.step(np.full((8, 3), 0.25))
        before = batch.observation.copy()
        for i in range(3):
            command = np.zeros((8, 3))
            command[:, i] = 1
            plus, minus, clipped = (deepcopy(batch) for _ in range(3))
            plus.step(command)
            minus.step(-command)
            clipped.step(2 * command)
            np.testing.assert_array_equal(plus.observation, clipped.observation)
            moved = plus.observation[:, :2] != minus.observation[:, :2]
            self.assertTrue(np.all(np.any(moved, axis=1)))
        np.testing.assert_array_equal(before, batch.observation)

    def test_zero_command_and_long_random_rollouts(self):
        for family in FAMILIES:
            batch = Batch(np.random.default_rng(25), 6, family=family, randomized=False)
            start = batch.observation.copy()
            batch.step(np.zeros((6, 2)))
            if family == "rotors":  # Gravity acts on the resting joint angles.
                self.assertFalse(np.allclose(start, batch.observation))
            else:
                np.testing.assert_array_equal(start, batch.observation)
            x, _, r = generate(np.random.default_rng(35), 8, 160, family=family)
            self.assertTrue((np.abs(x) <= 2.5).all())
            self.assertTrue((np.abs(r) <= 1).all())

    def test_disk_collision_preserves_momentum_and_reduces_normal_speed(self):
        batch = Batch(np.random.default_rng(0), 1, family="contact", randomized=False)
        batch._x[:, 0] = [[-0.1, 0], [0.1, 0]]
        batch._v[:, 0] = [[1, 0.2], [-1, -0.3]]
        batch._collide()
        np.testing.assert_allclose(batch._x[:, 0], [[-0.15, 0], [0.15, 0]])
        np.testing.assert_allclose(batch._v[:, 0], [[-0.5, 0.2], [0.5, -0.3]])
        batch._collide()  # A separating pair must receive no second impulse.
        np.testing.assert_allclose(batch._v[:, 0], [[-0.5, 0.2], [0.5, -0.3]])

    def test_spring_topologies_and_internal_force_balance(self):
        batch = Batch(np.random.default_rng(42), 64, family="lattice", randomized=False)
        active = np.column_stack([k[:, 0] > 0 for _, _, _, k in batch._edges])
        self.assertEqual(len(np.unique(active, axis=0)), 3)
        batch._x[0, :, 0] += 0.2
        batch._tick(np.zeros((64, 2)))
        self.assertTrue((batch._v[0, :, 0] < 0).all())
        np.testing.assert_allclose(batch._v.sum(axis=0), 0, atol=1e-14)

    def test_lag_and_wall_impact(self):
        batch = Batch(np.random.default_rng(12), 1, family="slide", randomized=False)
        batch._x[0, 0, 0] = 1.49
        batch._v[0, 0, 0] = 1.0
        batch._tick(np.array([[5.0, 0]]))
        self.assertTrue(0 < batch._drive[0, 0] < 5)
        self.assertEqual(batch._x[0, 0, 0], 1.5)
        self.assertLess(batch._v[0, 0, 0], 0)

    def test_holdout_is_separate_and_supports_the_same_interface(self):
        self.assertNotIn(HOLDOUT, FAMILIES)
        batch = Batch(np.random.default_rng(0), 1, family=HOLDOUT)
        self.assertEqual(batch.step(np.zeros((1, 2))).shape, (1,))
        self.assertEqual(batch.observation.shape, (1, 2))

    def test_invalid_inputs_fail_before_advancing(self):
        rng = np.random.default_rng(42)
        for options in ({"family": "other"}, {"family": "slide", "sensors": 0}):
            with self.assertRaises(ValueError):
                Batch(rng, 1, **options)
        with self.assertRaises(ValueError):
            generate(rng, 1, 0, family="slide")
        batch = Batch(rng, 1, family="slide")
        before = batch.observation.copy()
        for command in ([[np.nan, 0]], [1, 0], [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                batch.step(command)
        np.testing.assert_array_equal(before, batch.observation)
