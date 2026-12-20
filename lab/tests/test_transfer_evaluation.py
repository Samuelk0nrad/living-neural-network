import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.transfer.evaluate import evaluate, probe
from lab.transfer.generate import generate
from lab.transfer.heldout import SCENARIOS, Trial
from lab.transfer.model import Predictor, examples
from lab.transfer.report import report, timing_report


class TransferEvaluationTests(unittest.TestCase):
    def test_forks_leave_original_trajectory_untouched_and_detect_latency(self):
        actions = np.random.default_rng(16).uniform(-1, 1, (30, 2))
        for scenario in SCENARIOS:
            changes, effects = probe(scenario, 290, actions)
            trial = Trial(scenario, 290)
            for change, command in zip(changes, actions, strict=True):
                before = trial.observation
                trial.step(command)
                np.testing.assert_array_equal(change, trial.observation - before)
            self.assertEqual(np.count_nonzero(effects) == 0, scenario == "delayed_arm")

    def test_trials_do_not_mutate_or_share_starting_weights(self):
        model = Predictor(0)
        pairs = {"online": (model, False), "frozen": (model, True)}
        source = examples(*generate(np.random.default_rng(3), 5, 12))
        first = evaluate("arm", 100, pairs, source)
        second = evaluate("arm", 100, dict(reversed(pairs.items())), source)
        self.assertEqual(first, second)
        frozen, online = (first["conditions"][key] for key in ("frozen", "online"))
        self.assertEqual(frozen["source_before"], online["source_before"])
        self.assertEqual(frozen["source_before"], frozen["source_after"])
        self.assertNotEqual(online["source_before"], online["source_after"])
        for a, b in zip(model.weights, Predictor(0).weights, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_weight_round_trip_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model = Predictor(11)
            model.save(path)
            for a, b in zip(Predictor.load(path).weights, model.weights, strict=True):
                np.testing.assert_array_equal(a, b)
            np.savez(path, w=np.zeros(1))
            with self.assertRaises(ValueError):
                Predictor.load(path)
            model.weights[0][0, 0] = np.nan
            model.save(path)
            with self.assertRaises(ValueError):
                Predictor.load(path)

    def test_published_tables_match_paired_data(self):
        folder = Path(__file__).resolve().parents[2] / "research" / "round-4"
        data = json.loads((folder / "pilot.json").read_text())
        self.assertEqual(report(data), (folder / "results.md").read_text())
        timing = json.loads((folder / "timing.json").read_text())
        self.assertEqual(timing_report(timing), (folder / "timing.md").read_text())
        for scenario in SCENARIOS:
            followup = [t for run in timing["runs"] for t in run["trials"] if t["scenario"] == scenario]
            self.assertEqual([t["seed"] for t in followup], list(range(2000, 2024)))
            trials = [t for run in data["runs"] for t in run["trials"] if t["scenario"] == scenario]
            self.assertEqual([t["seed"] for t in trials], list(range(1000, 1024)))
            for trial in trials:
                for key in ("frozen", "fixed_frozen"):
                    row = trial["conditions"][key]
                    self.assertEqual(row["source_before"], row["source_after"])
