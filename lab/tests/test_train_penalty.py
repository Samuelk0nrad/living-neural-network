"""Verify that the pretraining sweep changes only the intended loss settings."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import train_penalty as study


class TrainingTests(unittest.TestCase):
    def test_paired_examples_and_initial_weights_with_fixed_deployment(self):
        signatures, checkpoints = set(), set()
        for case, (penalty, strength) in study.CASES.items():
            with self.subTest(case=case):
                loss = study.rank_training.RankLoss
                original = loss.loss_and_gradients
                observed = []

                def check(self, *args, observed=observed, original=original):
                    observed.append((self.model.penalty, self.strength))
                    return original(self, *args)

                with patch.object(loss, "loss_and_gradients", check):
                    net, steps, digest = study.fit(340, case, episodes=32, epochs=1)
                self.assertEqual(steps, 8)
                self.assertEqual(observed, [(penalty, strength)] * steps)
                self.assertEqual(sum(w.size for w in net.weights), 4058)
                signatures.add(digest)
                checkpoints.add(tuple(w.tobytes() for w in net.weights))
                calibrated = study.selection.configure(net, study.CALIBRATION)
                self.assertEqual((calibrated.penalty, calibrated.variant), (0.001, "full-slope"))
                for actual, expected in zip(calibrated.weights, net.weights, strict=True):
                    np.testing.assert_array_equal(actual, expected)
                if case == study.DEFAULT:
                    prior, _ = study.latency_training.fit(340, "ends", ticks=4, episodes=32, epochs=1)
                    for actual, expected in zip(net.weights, prior.weights, strict=True):
                        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(signatures), 1)
        self.assertEqual(len(checkpoints), len(study.CASES))

    def test_unregistered_cases_and_seeds_fail_before_training(self):
        with patch.object(study.latency_training, "fit") as fit:
            for init, case in ((339, study.DEFAULT), (346, study.DEFAULT), (340, "invalid")):
                with self.assertRaises(ValueError):
                    study.fit(init, case)
            fit.assert_not_called()


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())

    def test_matches_original_control_and_documented_scores(self):
        self.assertEqual(len(self.raw["runs"]), 48)
        values = study.scores(self.raw)
        source = study.control_choice
        reference = source.scores(json.loads(source.SOURCE.read_text()))[study.CONTROLLER]
        for metric, expected in reference.items():
            np.testing.assert_array_equal(values[study.DEFAULT][metric], expected)
        budget = study.scale_current
        older = json.loads(budget.SOURCE.read_text())["runs"]
        expected = {r["init"]: r["sha256"] for r in older if r["case"] == budget.DEFAULT}
        actual = {r["init"]: r["weights_sha256"] for r in self.raw["runs"] if r["case"] == study.DEFAULT}
        self.assertEqual(actual, expected)
        for case in study.CASES:
            rows = [r for r in self.raw["runs"] if r["case"] == case]
            direct = [np.mean([t["mean"] for t in r["trials"] + r["delayed"]]) for r in rows]
            np.testing.assert_allclose(values[case]["joint"], direct, atol=1e-14, rtol=0)
        self.assertIn(study.report(self.raw), (study.SOURCE.parent.parent / "train-penalty.md").read_text())

    def test_reject_changed_data_or_training_pairings(self):
        with self.assertRaises(ValueError):
            study.scores({**self.raw, "runs": self.raw["runs"][:-1]})
        for key, value in (("training_sha256", "0" * 64), ("weights_sha256", "ff"), ("updates", 4096)):
            raw = deepcopy(self.raw)
            raw["runs"][0][key] = value
            with self.assertRaises(ValueError):
                study.scores(raw)
        for field, attr in (("trials", "seed"), ("delayed", "decisions"), ("moving", "seed")):
            raw = deepcopy(self.raw)
            raw["runs"][0][field][0][attr] += 1
            with self.assertRaises(ValueError):
                study.scores(raw)
        raw = deepcopy(self.raw)
        baseline = next(r for r in raw["runs"] if r["case"] == study.DEFAULT)
        baseline["goals"][0]["ring"] += 1e-9
        with self.assertRaisesRegex(ValueError, "Default outcomes"):
            study.scores(raw)


if __name__ == "__main__":
    unittest.main()
