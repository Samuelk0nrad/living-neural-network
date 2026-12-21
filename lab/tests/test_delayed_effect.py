"""Differences in the future can supervise choices but never enter observed memory."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import delayed_effect as delayed
from lab.continual import rank_training, reached_branches
from lab.continual.data import LENGTH, SHAPES
from lab.continual.worlds import FAMILIES, Batch


class DelayedTests(unittest.TestCase):
    def test_control_and_all_tails_share_exact_inputs_and_dynamics_labels(self):
        for i in range(len(SHAPES)):
            a = reached_branches.dataset(3, i, 8, 8, variant="future")
            for h, tail, mix in ((2, "zero", 1.0), (5, "random", 1.0), (10, "hold", 0.25)):
                b = delayed.dataset(3, i, 8, 8, h, tail, mix)
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
                np.testing.assert_array_equal(a[2][..., :-1], b[2][..., :-1])
                np.testing.assert_allclose(a[2].mean(axis=1), b[2].mean(axis=1), atol=1e-14)
                if h == 2:
                    np.testing.assert_array_equal(a[2], b[2])
                else:
                    self.assertGreater(np.max(np.abs(b[2] - a[2])), 1e-5)

    def test_common_tail_is_the_same_on_both_branches_and_never_touches_main_path(self):
        sensors, motors = SHAPES[2]
        rng = np.random.default_rng([22, 30, 2, 1])
        body = Batch(rng, 3, family=FAMILIES[1], sensors=sensors, motors=motors)
        commands = rng.uniform(-1, 1, (LENGTH, 3, motors))
        observations, _, ends = rank_training.collect(22, 2, 1, 3, zero=True, horizon=5, continuation="random")
        for t, u in enumerate(commands):
            if t in rank_training.PREFIXES:
                first, other = deepcopy(body), deepcopy(body)
                a, b = [], []
                for _ in range(2):
                    first.step(u)
                    other.step(np.zeros_like(u))
                    a.append(first.observation)
                    b.append(other.observation)
                predicted = a + b
                for _ in range(3):
                    tail = rng.uniform(-1, 1, u.shape)
                    first.step(tail)
                    other.step(tail)
                    predicted.extend([first.observation, other.observation])
                np.testing.assert_array_equal(ends[:, t // 4], np.stack(predicted, axis=1))
            body.step(u)
            np.testing.assert_array_equal(body.observation, observations[:, t + 1])

    def test_shift_recovers_direct_derivative_of_delayed_contrast_loss(self):
        rng = np.random.default_rng(42)
        labels = rng.uniform(-1, 1, (10, 2, 2, 4))
        future = rng.uniform(-1, 1, (10, 8, 2))
        pred = rng.normal(size=(10, 4))
        signs = np.array([1.0, 1.0, -1.0, -1.0])
        base = labels[..., -1].reshape(10, 4)
        scores = np.concatenate((labels[..., -1], future.swapaxes(1, 2)), axis=2)
        long = (scores[:, 0] - scores[:, 1]).mean(axis=1) / 2
        for mix in (0, 0.25, 1):
            for strength in (0, 12, 60):
                revised = delayed.shift_targets(labels, future, mix, strength)[..., -1].reshape(10, 4)
                direct = (1 - mix) * (base @ signs / 4) + mix * long
                expected = pred - base + strength * (pred @ signs / 4 - direct)[:, None] * signs
                changed = pred - revised
                result = changed + strength * (changed @ signs / 4)[:, None] * signs
                np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)

    def test_hidden_goal_translation_preserves_every_reward(self):
        x, u, ends, reward = reached_branches.labelled(14, 3, 32, 8, variant="future")
        alt, commands, forks, relabel = reached_branches.labelled(14, 3, 32, 8, variant="future", hidden_fraction=0.5)
        np.testing.assert_equal(commands, u)
        np.testing.assert_equal(relabel, reward)
        offset = alt[:, :1] - x[:, :1]
        self.assertEqual(np.any(offset != 0, axis=(1, 2)).sum(), 8)
        np.testing.assert_allclose(alt, x + offset, atol=1e-14)
        np.testing.assert_allclose(forks, ends + offset[:, None], atol=1e-14)
        with self.assertRaises(ValueError):
            reached_branches.labelled(14, 3, 4, 8, variant="future", hidden_fraction=1.1)

    def test_refuse_wrong_tails_and_unbalanced_data(self):
        for args in ((1, "hold"), (5, "oracle")):
            with self.assertRaises(ValueError):
                rank_training.collect(1, 0, 0, 4, horizon=args[0], continuation=args[1])
        with self.assertRaises(ValueError):
            delayed.fit(70, 5, "zero", 1, episodes=17)
        with self.assertRaises(ValueError):
            delayed.shift_targets(np.zeros((1, 2, 2, 3)), np.zeros((1, 5, 2)), 1.5)
