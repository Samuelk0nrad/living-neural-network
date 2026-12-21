"""Check the contribution of timing, separately from action selection and motion prediction."""

import json
import unittest
from itertools import permutations

import numpy as np

from lab.continual import feedback_audit as audit
from lab.continual import file_trials


class FeedbackAuditTests(unittest.TestCase):
    def test_exact_expectation_over_shuffling_within_a_visit(self):
        short, long, weights = np.array(
            [
                [-1.0, 0.1, 0.9, -0.5, 0.03],
                [-0.5, 0.9, -0.3, 0.2, 0.1],
                [0, 0.14, 0.62, 1, 0],
            ]
        )
        result = audit.statistics(list(zip(short, long, weights, strict=True)))

        def squared(w):
            forecast_error = (1 - w) * short + w * long
            return float((forecast_error**2).mean())

        self.assertAlmostEqual(result["shuffled"], np.mean([squared(np.asarray(p)) for p in permutations(weights)]))
        for key, coefficient in (("short", 0), ("long", 1), ("equal", 0.5), ("adaptive", weights)):
            self.assertAlmostEqual(result[key], squared(coefficient))

    def test_replays_the_same_decisions_and_skips_an_incomplete_history(self):
        raw = json.loads(audit.SOURCE.read_text())
        i = next(i for i, job in enumerate(audit.schedules()) if job[0] == 341 and job[3] == "reversal")
        row = audit.measure(*list(audit.schedules())[i], file_trials.FOLDER)
        self.assertEqual(row, raw["runs"][i])
        self.assertEqual(row["full"]["n"], 250 - 18)
        self.assertEqual(row["transition"]["n"], 16)

    def test_every_goal_matches_the_archived_adaptive_run(self):
        raw = json.loads(audit.SOURCE.read_text())
        summary = audit.summarize(raw)
        self.assertEqual(sum(summary[k]["n"] for k in audit.GOALS), 72384)
        self.assertIn(audit.table(summary), (file_trials.FOLDER / "feedback-audit.md").read_text())
        raw["runs"][1]["late"] += 0.1
        with self.assertRaisesRegex(ValueError, "original visit"):
            audit.summarize(raw)
        raw["runs"].pop()
        with self.assertRaisesRegex(ValueError, "audit design"):
            audit.summarize(raw)
