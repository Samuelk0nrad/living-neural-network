"""Verify that intermediate training snapshots and the published selection match."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import scale_current as study


class CheckpointTests(unittest.TestCase):
    def test_intermediate_weights_match_independently_stopped_fits(self):
        copies = study.checkpoints(340, 32, (1, 2, 4))
        for epochs, checkpoint in copies.items():
            net, steps = study.latency_training.fit(340, "ends", ticks=4, episodes=32, epochs=epochs)
            self.assertEqual(steps, study.updates(32, epochs))
            for got, expected in zip(checkpoint.weights, net.weights, strict=True):
                np.testing.assert_array_equal(got, expected)
        for first, last in zip(copies[1].weights, copies[4].weights, strict=True):
            self.assertFalse(np.shares_memory(first, last))

    def test_reject_other_initializations_and_incorrect_epoch_order(self):
        with patch.object(study.latency_training, "fit") as fit:
            with self.assertRaises(ValueError):
                study.checkpoints(339, 32, (1,))
            for invalid in ((), (3, 2), (1, 1), (0, 3)):
                with self.assertRaises(ValueError):
                    study.checkpoints(340, 32, invalid)
            fit.assert_not_called()

    def test_command_sequences_change_when_the_generated_pool_doubles(self):
        def commands(episodes):
            per_layout = episodes // len(study.latency_training.SHAPES)
            per_family = per_layout // len(study.latency_training.FAMILIES)
            lag = study.latency_training.delays(340, 0, per_layout, "ends")[:per_family]
            _, actions, _ = study.rank_training.collect(340, 0, 0, per_family, zero=True, ticks=4, delay_ticks=lag)
            return actions

        small, large = commands(4096), commands(8192)
        np.testing.assert_array_equal(small[:, 0], large[: len(small), 0])
        self.assertTrue({row.tobytes() for row in small}.isdisjoint(row.tobytes() for row in large))

    def test_weight_check_handles_a_clean_checkout_and_detects_one_changed_weight(self):
        net, _ = study.latency_training.fit(340, "ends", ticks=4, episodes=32, epochs=1)
        prior = deepcopy(net)
        with (
            patch.object(study.Path, "is_file", return_value=False),
            patch("builtins.print"),
            patch.object(study.latency_training, "fit", return_value=(prior, 8192)) as fit,
        ):
            study.verify_weights(net, 340, study.REFERENCE)
            fit.assert_called_once_with(340, "ends", ticks=4)
        with (
            patch.object(study.Path, "is_file", return_value=True),
            patch.object(study.demo, "load", return_value=prior) as loaded,
        ):
            net.weights[0][0, 0] += 1e-10
            with self.assertRaisesRegex(ValueError, "Different weights"):
                study.verify_weights(net, 340, study.REFERENCE)
            loaded.assert_called_once_with(study.REFERENCE / "ends-4-340.npz", centered=True)


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())

    def test_equal_update_pairs_and_controls(self):
        self.assertEqual(study.updates(4096, 8), study.updates(8192, 4))
        self.assertEqual(study.updates(4096, 16), study.updates(8192, 8))
        self.assertEqual(study.updates(4096, 8), 8192)
        self.assertEqual(len(self.raw["runs"]), 30)
        values = study.scores(self.raw)
        reference = study.control_choice.scores(json.loads(study.control_choice.SOURCE.read_text()))
        for key, scores in reference[study.CONTROLLER].items():
            np.testing.assert_array_equal(values[study.DEFAULT][key], scores)
        for case, metrics in values.items():
            self.assertEqual(metrics["joint"].shape, (6,))
            runs = [r for r in self.raw["runs"] if r["case"] == case]
            for key, label in (("trials", "main"), ("delayed", "delayed")):
                direct = [np.mean([s["mean"] for s in r[key]]) for r in runs]
                np.testing.assert_allclose(metrics[label], direct, rtol=0, atol=1e-14)
        text = study.SOURCE.parent.parent / "budget.md"
        self.assertIn(study.report(self.raw), text.read_text())

    def test_reject_unpaired_budgets_and_changed_default(self):
        with self.assertRaises(ValueError):
            study.scores({**self.raw, "runs": self.raw["runs"][:-1]})
        for keys in (("trials", 0, "seed"), ("delayed", 1, "decisions"), ("moving", 0, "seed")):
            record = deepcopy(self.raw)
            field, index, name = keys
            record["runs"][0][field][index][name] += 1
            with self.assertRaises(ValueError):
                study.scores(record)
        record = deepcopy(self.raw)
        record["runs"][0]["updates"] += 1
        with self.assertRaisesRegex(ValueError, "update count"):
            study.scores(record)
        record = deepcopy(self.raw)
        baseline = next(r for r in record["runs"] if r["case"] == study.DEFAULT)
        baseline["trials"][0]["mean"] += 1e-9
        with self.assertRaisesRegex(ValueError, "Default outcomes"):
            study.scores(record)


if __name__ == "__main__":
    unittest.main()
