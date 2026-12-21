"""Reproduce the selection controls and audit paired reward-calibration comparisons."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, selection
from lab.continual import delay_calibration as study


class CalibrationTests(unittest.TestCase):
    def test_only_the_shared_calibration_changes(self):
        base = balanced.BalancedProbe(340, "motion", True)
        default = selection.configure(base, "p0.001")
        model = study.configure(base, study.CURRENT)
        self.assertEqual(len(study.CASES), 6)
        self.assertEqual((model.variant, model.penalty), (default.variant, default.penalty))
        rng = np.random.default_rng(340)
        past = rng.normal(size=(8, 8))
        memory = rng.normal(size=(8, 7))
        memory[:, -1] = 1
        for obs, expected in zip(model.adjust(memory, past), default.adjust(memory, past), strict=True):
            np.testing.assert_array_equal(obs, expected)
        for case, (variant, penalty) in study.CASES.items():
            net = study.configure(base, case)
            self.assertEqual((net.variant, net.penalty), (variant, penalty))
            self.assertEqual(sum(w.size for w in net.weights), 4058)
            for source, copied in zip(base.weights, net.weights, strict=True):
                np.testing.assert_array_equal(source, copied)
                self.assertFalse(np.shares_memory(source, copied))
        self.assertEqual(base.penalty, 0.01)
        with self.assertRaises(ValueError):
            study.configure(base, "unknown")

    def test_no_training_fallback_or_other_seed_sets(self):
        with patch.object(study.demo, "load", side_effect=FileNotFoundError) as load:
            with self.assertRaises(ValueError):
                study.measure(339, study.CURRENT)
            load.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                study.measure(340, study.CURRENT)
            load.assert_called_once_with(study.ARCHIVES / "ends-4-340.npz", centered=True)


class PairedRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.with_name("delay-calibration.json").read_text())
        cls.source = json.loads(study.SOURCE.read_text())

    def test_every_current_row_reproduces_the_original_visit(self):
        groups = study.paired_runs(self.raw, self.source)
        self.assertEqual(len(self.raw["runs"]), 36)
        self.assertEqual(len(groups[study.CURRENT]), 6)
        for run in groups[study.CURRENT]:
            expected = study.reference("ends", 4, run["init"], self.source)
            for key in ("trials", "delayed"):
                self.assertEqual(run[key], expected[key])
                self.assertEqual(len(run[key]), 28)
        text = study.SOURCE.parent.parent / "delay-calibration.md"
        self.assertIn(study.report(self.raw, self.source), text.read_text())

    def test_reject_incomplete_or_unpaired_outputs(self):
        with self.assertRaises(ValueError):
            study.paired_runs({**self.raw, "runs": self.raw["runs"][:-1]}, self.source)
        for field in ("seed", "decisions", "proposals"):
            altered = deepcopy(self.raw)
            altered["runs"][-1]["delayed"][0][field] += 1
            with self.assertRaises(ValueError):
                study.paired_runs(altered, self.source)
        altered = deepcopy(self.raw)
        altered["runs"][0]["trials"][0]["mean"] += 1e-6
        with self.assertRaisesRegex(ValueError, "Current calibration"):
            study.paired_runs(altered, self.source)


if __name__ == "__main__":
    unittest.main()
