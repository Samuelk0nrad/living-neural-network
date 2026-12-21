"""An offline forecast metric uses only the simulator labels, including ties."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.attention import unseen
from lab.continual.attention import unseen_results as results
from lab.tests.test_attention_scale_choice import synthetic


class ForecastTests(TestCase):
    def test_scoring_actual_action_effects_and_ties(self):
        target = np.zeros((3, 2, 2, 2))
        target[..., :-1] = 0.5
        target[:2, 0, :, -1] = 0.4
        target[:2, 1, :, -1] = -0.2
        correct = target[..., -1].reshape(3, 4)
        scores = correct.copy()
        scores[1] = 0
        scores[2] = [0, 0, 0.4, 0.4]
        forecast = np.zeros((3, 4, 1))
        v = dict(zip(unseen.METRICS, unseen.statistics(0.3, forecast, scores, target), strict=True))
        self.assertAlmostEqual(v["motion_mse"], (0.25 + 1) / 2)
        self.assertAlmostEqual(v["motion_bias"], -0.75)
        self.assertAlmostEqual(v["correct"], 2 / 3)
        self.assertAlmostEqual(v["cost"], 0.1)
        self.assertAlmostEqual(v["gap_mse"], (0.36 + 0.16) / 3)

    def test_paired_rows_and_validation_hash(self):
        full, _ = synthetic()
        raw = json.loads(json.dumps(unseen.settings()))

        def row(r):
            return {**r, "data": "b" * 64, "by_layout": [[0.4, 0.01, 0.001, 0.02, 0.0001, 0.6, 0.05]] * 4}

        raw["runs"] = [row(r) for r in full["training"]]
        with patch.object(unseen, "validation", return_value=(None, "b" * 64)):
            values = results.summarize(raw, full, regenerate=True)
        self.assertEqual(len(values), 18)
        self.assertEqual(len(results.report(values).split("| Model | Train |")), 3)
        for label, pairs in results.comparisons():
            with self.subTest(label=label):
                scores, n = results.changes(values, pairs)
                self.assertIn(n, (18, 36))
                self.assertEqual(scores, [0] * 5)
        for field, bad in (
            ("data", "c" * 64),
            ("data", full["training"][0]["data"]),
            ("by_layout", []),
            ("sha256", "c" * 64),
        ):
            with self.subTest(field=field):
                record = raw["runs"][0]
                old = record[field]
                record[field] = bad
                with self.assertRaises(ValueError):
                    results.summarize(raw, full)
                record[field] = old
        with self.assertRaises(ValueError):
            results.summarize({**raw, "runs": raw["runs"][:-1]}, full)
