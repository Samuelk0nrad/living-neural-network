"""Independent arithmetic checks of self-estimates and the common command histories."""

from itertools import permutations
from unittest import TestCase

import numpy as np

from lab.continual.loop import assessment, cohort, streaming


class Assessment(TestCase):
    def test_error_reassignment_and_excluding_a_whole_start(self):
        gen = np.random.default_rng(9987)
        observed = gen.random((3, 4, 7))
        predicted = gen.random(observed.shape) + 1
        score = assessment.error_size(predicted, observed)
        mean_error = np.mean((predicted - observed) ** 2)
        reassigned = np.mean([np.mean((predicted[:, p] - observed) ** 2) for p in permutations(range(4))])
        baseline = np.mean(
            [np.mean((np.delete(observed, i, axis=1).mean((1, 2))[:, None] - observed[:, i]) ** 2) for i in range(4)]
        )
        self.assertAlmostEqual(baseline, score["constant"])
        self.assertAlmostEqual(reassigned - mean_error, score["reassign"])
        self.assertAlmostEqual(score["mse"], mean_error)
        # A constant offset can hurt calibration while preserving all local information.
        self.assertAlmostEqual(assessment.error_size(predicted + 1, observed)["reassign"], score["reassign"])
        with self.assertRaises(ValueError):
            assessment.error_size(predicted[:, :1], observed[:, :1])

    def test_order_dominance_ties_and_no_observed_effect(self):
        outcome = np.zeros((4, 2, 1, 7))
        outcome[:3, ..., 0] = np.array([8, 1, 1])[:, None, None]
        forecast = outcome.copy()
        forecast[1] *= -1
        forecast[2] = 0
        result = assessment.ordering(outcome, forecast)
        np.testing.assert_allclose(result["mass"], [0.8, 0.1, 0.1, 0])
        self.assertEqual(result["within"], [1, 0, 0.5, None])
        self.assertAlmostEqual(result["pooled"], 0.85)
        self.assertAlmostEqual(result["equal"], 0.5)
        with self.assertRaises(ValueError):
            assessment.ordering(outcome * 0, forecast)

    @staticmethod
    def example():
        shape = (3, len(streaming.MAIN), 2, 3, 2)
        trace = np.zeros((*shape, 7, 4))
        trace[..., 0, 0] = 2
        trace[..., 0, 1:] = 4
        trace[..., 1:4, :] = 5
        trace[..., 4:, :] = 1
        trace[:, :, 1, ..., 0] = 1
        belief = np.zeros((*shape, 4))
        belief[..., 0] = 0.5
        belief[..., 2] = 0.75
        forecast = np.zeros((*shape, 7))
        forecast[..., 0] = 1
        return {
            "models": ["parent", "relative", "practice"],
            "clocks": ["online", "later_effect", "motor_only"],
            "trace": trace,
            "forecast": forecast,
            "common": forecast,
            "belief": belief,
        }

    def test_horizon_and_reference_matched_to_supervision(self):
        sample = self.example()
        r = assessment.block(sample)
        self.assertFalse(r["parent"]["stale"])
        self.assertTrue(r["practice"]["stale"])
        self.assertEqual(r["relative"]["ms"], 160)
        self.assertTrue(r["relative"]["centered"])
        self.assertEqual(r["relative"]["lags"]["0"]["error"]["miss"], 1.5)
        self.assertEqual(r["parent"]["lags"]["0"]["error"]["miss"], 0.25)
        self.assertEqual(r["parent"]["lags"]["40"]["error"]["miss"], 0.75)
        self.assertEqual(r["parent"]["lags"]["40"]["probability"]["brier"], 0)
        self.assertEqual(r["relative"]["lags"]["40"]["probability"]["brier"], 0.25)
        sample["clocks"][2] = "unknown"
        with self.assertRaises(ValueError):
            assessment.block(sample)

    def test_blocks_are_independent_units(self):
        sample = self.example()
        first = assessment.block(sample)
        sample["belief"][..., 3] = 1
        second = assessment.block(sample)
        blocks = [first for _ in cohort.FITS[:-1]] + [second]
        with self.assertRaises(ValueError):
            assessment.summarize(blocks[:-1])
        summary = assessment.summarize(blocks)
        r = summary["relative"]["error_vs_constant"]
        # The observed error is constant within each delay. The body baseline is exact.
        self.assertEqual(r["blocks"][0], -(1.5**2 + 1.25**2) / 2)
        self.assertEqual(r["blocks"][-1], -(0.5**2 + 0.25**2) / 2)
        report = assessment.results({"first": summary})
        self.assertIn("Parent", report)
        self.assertIn("Reassignment cost", report)
