"""Test the time-matching rule without requiring PyTorch or a CUDA device."""

import json
import unittest

from lab.continual.attention import compute, compute_results, scale
from lab.tests.test_attention_scale_choice import synthetic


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

    def test_matched_time_boundary(self):
        for t in (3.8, 4, 4.2):
            self.assertTrue(compute_results.matched([t] * 5 + [100.0]))
        for t in (3.7999, 4.201):
            self.assertFalse(compute_results.matched([t] * 6))

    def test_timing_and_prefix_must_match_each_earlier_fit(self):
        full, times = synthetic()
        for row in times:
            row["train_s"] = 8
        steps = compute.updates(times)
        raw = json.loads(json.dumps(compute.settings(steps)))
        raw["training"] = [{**r, "updates": steps[r["case"]]} for r in full["training"] if r["case"] in compute.CASES]
        raw["times"] = [{**r, "train_s": 4.0} for r in times if r["case"] in compute.CASES]
        raw["runs"] = [r for r in full["runs"] if r["case"] in compute_results.KEYS.values()]
        report = compute_results.report(compute_results.summarize(raw, full, times))
        self.assertIn("12 of 12 settings", report)
        for obj, k, bad in (
            (raw["times"][0], "train_s", float("nan")),
            (raw["times"][0], "peak_bytes", 0),
            (raw["times"][0], "cuda", "unknown"),
            (raw["training"][0], "data", "0" * 64),
            (raw["training"][0], "updates", 4100),
            (raw["times"][0], "sha256", "1" * 64),
            (raw["runs"][0], "case", "unknown"),
        ):
            old = obj[k]
            obj[k] = bad
            with self.assertRaises(ValueError):
                compute_results.summarize(raw, full, times)
            obj[k] = old
