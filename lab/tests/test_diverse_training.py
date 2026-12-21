"""Tests for the data changes in the anonymous-wire pretraining screen."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import center_path
from lab.continual import diverse_training as diverse
from lab.continual.data import LENGTH
from lab.continual.goals import _score, shifted_examples
from lab.continual.worlds import FAMILIES, Batch, generate


class DiverseTrainingTests(unittest.TestCase):
    def setUp(self):
        self.data = generate(np.random.default_rng(59), 16, 10, family="contact", sensors=5, motors=2)

    def test_reached_goal_keeps_motion_and_recomputes_every_score_and_history(self):
        x, u, r = self.data
        original = deepcopy(self.data)
        packed, commands, labels = diverse.augment(9, "future-all")(x, u, r, 8)
        np.testing.assert_array_equal(commands.reshape(u.shape), u)
        packed = packed.reshape(16, 10, 9, -1)
        labels = labels.reshape(16, 10, 6)
        np.testing.assert_allclose(labels[..., :-1], np.diff(x, axis=1), atol=1e-14)
        np.testing.assert_array_equal(packed[..., -1, 4:7], x[:, :-1, 2:])
        rng = np.random.default_rng([9, 940, 5, 2])
        ids = rng.permutation(16)
        anchor = rng.integers(1, 11, 16)
        for row, t in zip(ids, anchor, strict=True):
            shifted = x[row].copy()
            shifted[:, :2] -= x[row, t, :2]
            expected = _score(shifted[1:], 0)
            self.assertEqual(expected[t - 1], 1)
            np.testing.assert_array_equal(labels[row, :, -1], expected)
            np.testing.assert_array_equal(packed[row, :, -1, 2:7], shifted[:-1])
            for i in range(10):
                # Before choosing command i, the eight stored rewards end at i-1.
                past = np.pad(expected[max(0, i - 8) : i], (max(0, 8 - i), 0))
                np.testing.assert_array_equal(packed[row, i, :-1, -2], past)
                np.testing.assert_array_equal(packed[row, i, -1, 7:], 0)
        for current, saved in zip(self.data, original, strict=True):
            np.testing.assert_array_equal(current, saved)

    def test_half_replacement_preserves_other_training_episodes(self):
        default = shifted_examples(center_path.pairs, 9)(*self.data, 8)
        for variant in ("future", "future-view", "moving", "unstable"):
            with self.subTest(variant=variant):
                changed = diverse.augment(9, variant)(*self.data, 8)
                np.testing.assert_array_equal(changed[1], default[1])
                differs = (changed[2] != default[2]).reshape(16, -1).any(axis=1)
                self.assertEqual(int(differs.sum()), 8)
                for x, y in zip(changed, default, strict=True):
                    keep = np.repeat(~differs, 5)
                    np.testing.assert_array_equal(x[keep], y[keep])

    def test_extra_branches_never_supply_goals_but_receive_the_same_transformation(self):
        x, _, r = self.data
        # Deliberately extreme branch coordinates would expose an out-of-range goal.
        extended = np.concatenate((x, x[:, :3] + 30), axis=1)
        labels = np.pad(r, ((0, 0), (0, 3)))
        for variant in ("future", "future-wide", "future-view", "future-view-wide"):
            with self.subTest(variant=variant):
                normal, normal_scores = diverse._relabel(np.random.default_rng(42), variant, x, r)
                view, scores = diverse._relabel(
                    np.random.default_rng(42), variant, extended, labels, trajectory_length=10
                )
                np.testing.assert_array_equal(view[:, :11], normal)
                np.testing.assert_array_equal(scores[:, :10], normal_scores)
                selected = (normal != x).any(axis=(1, 2))
                np.testing.assert_array_equal(scores[selected, 10:], _score(view[selected, 11:], 0))
                np.testing.assert_array_equal(view[~selected], extended[~selected])
                if variant == "future":
                    np.testing.assert_allclose(view[selected, -3:], normal[selected, :3] + 30)
        # An upper bound of one must always select the first endpoint.
        view, scores = diverse._relabel(np.random.default_rng(43), "future-all", x, r, trajectory_length=1)
        np.testing.assert_array_equal(view[:, 1, :2], 0)
        np.testing.assert_array_equal(scores[:, 0], 1)
        for invalid in (0, 11, 1.5):
            with self.assertRaises(ValueError):
                diverse._relabel(np.random.default_rng(43), "future", x, r, trajectory_length=invalid)

    def test_instrument_transforms_only_extra_readings(self):
        reference = shifted_examples(center_path.pairs, 9)(*self.data, 8)
        for variant in ("units", "curved"):
            changed = diverse.augment(9, variant)(*self.data, 8)
            np.testing.assert_array_equal(changed[1], reference[1])
            np.testing.assert_array_equal(changed[2][..., -1], reference[2][..., -1])
            np.testing.assert_array_equal(changed[2][..., :2], reference[2][..., :2])
            self.assertFalse(np.array_equal(changed[2][..., 2:-1], reference[2][..., 2:-1]))

    def test_force_field_is_causal_finite_and_seeded(self):
        actions = self.data[1]
        altered = actions.copy()
        altered[:, 5] *= -1
        for variant in diverse.FIELDS:
            with self.subTest(variant=variant):
                x = diverse.field(np.random.default_rng(81), actions, 8, variant)
                y = diverse.field(np.random.default_rng(81), altered, 8, variant)
                self.assertEqual(x.shape, (16, 11, 8))
                self.assertTrue(np.all(np.isfinite(x)))
                np.testing.assert_array_equal(x[:, :6], y[:, :6])
                self.assertFalse(np.array_equal(x[:, 6], y[:, 6]))

    def test_changed_commands_are_replayed_in_the_physics(self):
        for variant in diverse.PREFIX:
            with self.subTest(variant=variant):
                [(packed, commands, labels)] = diverse.command_data(47, variant, 8, ((4, 2),))
                self.assertEqual(len(packed), 8 * LENGTH // 2)
                if variant == "held":
                    np.testing.assert_array_equal(commands[:, 0], commands[:, 1])
                if variant == "quiet":
                    self.assertTrue(np.any((commands == 0).all(axis=-1)))
                commands = commands.reshape(len(FAMILIES), 2, LENGTH, 2)
                labels = labels.reshape(len(FAMILIES), 2, LENGTH, 5)
                for j, family in enumerate(FAMILIES):
                    world = Batch(np.random.default_rng([47, 30, 0, j]), 2, family=family, sensors=4, motors=2)
                    trajectory = [world.observation]
                    for cmd in commands[j].swapaxes(0, 1):
                        world.step(cmd)
                        trajectory.append(world.observation)
                    actual = np.diff(np.stack(trajectory, axis=1), axis=1)
                    np.testing.assert_allclose(labels[j, ..., :-1], actual, atol=1e-14)

    def test_small_fit_preserves_architecture_and_reproduces_weights(self):
        first, steps = diverse.fit(15, "future-medium", episodes=16, epochs=2)
        second, _ = diverse.fit(15, "future-medium", episodes=16, epochs=2)
        self.assertEqual((steps, first.penalty, first.mode, first.centered), (8, 0.01, "motion", True))
        self.assertEqual(sum(w.size for w in first.weights), 4058)
        for x, y in zip(first.weights, second.weights, strict=True):
            np.testing.assert_array_equal(x, y)
            self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):
            diverse.fit(15, "unknown", episodes=16, epochs=1)
        with self.assertRaises(ValueError):
            diverse.fit(15, "bursts", episodes=17, epochs=1)
