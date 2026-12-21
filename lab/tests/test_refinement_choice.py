"""Evaluate the predeclared conditions without using any fresh starts as selection data."""

import json
import unittest

import numpy as np

from lab.continual import control_choice, screen
from lab.continual import refinement_choice as choice


class RefinementSelectionTests(unittest.TestCase):
    def test_require_both_timings_and_transfer_beyond_one_body(self):
        positive = {
            "ordinary": 0.008,
            "delayed": 0.016,
            "first": 4,
            "second": 6,
            "minimum": 0.001,
            "losses": [],
            "failures": [1, 2, -1],
        }
        for change in ({"ordinary": 0}, {"delayed": -0.01}, {"first": 3}, {"second": 2}, {"minimum": 0}):
            self.assertIsNone(choice.select({"case": {**positive, **change}}))
        self.assertEqual(choice.select({"case": positive}), "case")
        a = {**positive, "ordinary": 0.02, "losses": ["tracker"], "failures": [-1, -1, -1]}
        b = {**positive, "failures": [0, -1, -2]}
        c = {**b, "ordinary": 0.009}
        self.assertEqual(choice.select({"a": a, "base": positive}), "base")
        self.assertEqual(choice.select({"a": a, "base": positive, "b": b}), "b")
        self.assertEqual(choice.select({"a": a, "b": b, "c": c}), "c")

    def test_one_outlier_can_carry_the_mean(self):
        bodies = {k: np.full(6, 0.2 if k == "polar" else -0.02) for k in screen.BODIES}
        delta = {k: np.zeros(6) for k in control_choice.GUARDS}
        delta.update(bodies)
        delta.update({"delayed_" + k: v for k, v in bodies.items()})
        delta["main"] = delta["delayed"] = np.mean(list(bodies.values()), axis=0)
        delta["trials_failures"] = delta["delayed_failures"] = np.array([0, 1, -1])
        row = choice.describe(delta)
        self.assertEqual(row["first"], 6)
        self.assertEqual(row["omit"], "polar")
        self.assertAlmostEqual(row["minimum"], -0.02)
        self.assertIsNone(choice.select({"case": row}))

    def test_rebuild_reports_and_reject_unmatched_controls(self):
        records = choice.load()
        self.assertEqual(len(records), sum(len(settings) - 1 for settings, _, _ in choice.STUDIES.values()))
        self.assertEqual(choice.report(records), choice.OUTPUT.read_text())
        for name, (_, base, _) in choice.STUDIES.items():
            raw = json.loads((choice.FOLDER / "data" / (name + ".json")).read_text())
            row = next(r for r in raw["runs"] if r["case"] == base)
            row["trials"][0]["mean"] *= 0.5
            with self.assertRaises(ValueError):
                choice.scores(raw, name)
