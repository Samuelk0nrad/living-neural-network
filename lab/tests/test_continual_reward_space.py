import unittest

import numpy as np

from lab.continual.goals import shifted_examples
from lab.continual.reward_space import reward_examples, smooth_rewards


class RewardSpaceTests(unittest.TestCase):
    def test_smooth_rewards_is_seeded_bounded_and_uses_only_two_readings(self):
        readings = np.zeros((4, 7, 5))
        first = smooth_rewards(readings, np.random.default_rng(42))
        second = smooth_rewards(readings, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (4, 7))
        self.assertTrue(np.all(np.abs(first) <= 1))
        readings[..., 2:] = 1000
        third = smooth_rewards(readings, np.random.default_rng(42))
        np.testing.assert_array_equal(first, third)

    def test_smooth_rewards_handles_one_reading(self):
        values = smooth_rewards(np.zeros((3, 5, 1)), np.random.default_rng(4))
        self.assertEqual(values.shape, (3, 5))
        self.assertTrue(np.all(np.isfinite(values)))

    def test_reward_relabeling_is_repeatable_and_aligned(self):
        observations = np.random.default_rng(2).normal(size=(12, 6, 5))
        actions = np.random.default_rng(3).normal(size=(12, 5, 3))
        rewards = np.zeros((12, 5))

        def capture(obs, command, labels, history):
            self.assertEqual(obs.shape[0], command.shape[0])
            self.assertEqual(labels.shape, (12, 5))
            return labels.copy()

        relabel = reward_examples(capture, 8)
        first = relabel(observations, actions, rewards, 4)
        second = relabel(observations, actions, rewards, 4)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertTrue(np.all(np.abs(first) <= 1))
        baseline = shifted_examples(capture, 8)(observations, actions, rewards, 4)
        self.assertEqual(int(np.count_nonzero(np.any(first != baseline, axis=1))), len(observations) // 2)

    def test_fixed_coverage_reports_both_objectives_after_eight_outcomes(self):
        from lab.continual.balanced import BalancedProbe
        from lab.continual.reward_space import prediction_metrics

        metrics = prediction_metrics(BalancedProbe(4, "motion", True), "slide", 34000)
        self.assertEqual(metrics["queries"], 192)
        for objective in ("center", "ring"):
            self.assertEqual(set(metrics[objective]), {"warm_rmse", "cold_rmse"})
            self.assertTrue(np.isfinite(list(metrics[objective].values())).all())
