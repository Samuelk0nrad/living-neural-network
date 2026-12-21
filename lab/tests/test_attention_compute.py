"""Test the time-matching rule without requiring PyTorch or a CUDA device."""

import unittest

from lab.continual.attention import compute, scale


class ComputeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.times = [{"case": k, "init": i, "train_s": 8 if i < 345 else 100} for k, i in compute.KEYS]

    def test_matched_time_uses_median_and_never_extends_full_schedule(self):
        self.assertEqual(compute.updates(self.times), dict.fromkeys(compute.CASES, 4096))
        for cost, count in ((2, 8192), (12, 2736)):
            values = [{**r, "train_s": cost} for r in self.times]
            self.assertEqual(compute.updates(values), dict.fromkeys(compute.CASES, count))

    def test_budgets_are_defined_for_all_seeds(self):
        self.assertEqual(len(compute.order()), 72)
        self.assertEqual(set(compute.order()), set(compute.KEYS))
        self.assertEqual(compute.order(), compute.order())
        for case in compute.CASES:
            self.assertEqual(scale.REGIMES[scale.CASES[case][0]][:3], (8, 8, 256))
        with self.assertRaises(ValueError):
            compute.updates(self.times[:-1])
        with self.assertRaises(ValueError):
            compute.updates([*self.times, self.times[-1]])
        for t in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                compute.updates([{**self.times[0], "train_s": t}, *self.times[1:]])
