"""Verify long histories, frozen motion files and the paired command audit tables."""

import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lab.continual import goals
from lab.continual.attention import command_study as study
from lab.continual.attention import motion
from lab.continual.attention import motion_command as run
from lab.continual.attention import motion_command_results as results
from lab.continual.context import ContextAgent


class MotionCommandTests(unittest.TestCase):
    def test_exact_history_and_second_forecast_on_all_model_types(self):
        examples = list(study.audit.states(123, 2, 1, "held4", 40))
        for case in motion.CASES:
            net = motion.model(89, case)
            net.penalty = 0.001
            for path, actions, menu, _, targets, order in (examples[0], examples[-1]):
                readings = path.copy()
                readings[:, :2] -= targets["independent"]
                readings = readings[:, order]
                rewards = goals._score(path[1:], targets["independent"])
                live = ContextAgent(net, "frozen", 11)
                live.connect(5, 3)
                before = np.append(readings[0], 0)
                for action, observation, reward in zip(actions, readings[1:], rewards, strict=True):
                    after = np.append(observation, reward)
                    live.observe(action, after - before, before=before)
                    before = after
                forecast = live.forecasts(before, menu, horizon=2)
                movement = net.dynamics.rollout(live.past, menu[:, None].repeat(2, axis=1))
                predicted, scores = study.audit.predict(net, readings, actions, rewards, menu)
                np.testing.assert_array_equal(scores, forecast)
                np.testing.assert_array_equal(predicted, movement.cumsum(axis=1))
                self.assertEqual(len(live.past), motion.CASES[case][2])
                self.assertEqual(live.model.reward_window, 8)

    def test_measure_validates_files_before_using_them(self):
        meta = {"case": "signed", "init": 340, "sha256": "expected", "parameters": 4073, "updates": 8192}
        net = SimpleNamespace(weights=[np.zeros(4073)])
        with (
            patch.object(run.file_trials, "fingerprint", return_value="expected"),
            patch.object(motion, "load", return_value=net) as load,
            patch.object(study, "collect", return_value={"seed": 84000}) as evaluate,
        ):
            with self.assertRaisesRegex(ValueError, "changed"):
                run.measure("signed", 340, dict(meta, sha256="wrong"))
            load.assert_not_called()
            for field in ("case", "init", "updates", "parameters"):
                with self.assertRaisesRegex(ValueError, "identity"):
                    run.measure("signed", 340, {**meta, field: 0})
            evaluate.assert_not_called()
            self.assertEqual(run.measure("signed", 340, meta), {**meta, "seed": 84000})
            evaluate.assert_called_once_with(net, 340)


class SavedMotionCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(run.SOURCE.read_text())
        cls.data = results.summarize(cls.raw)

    def test_replay_and_matched_conditions(self):
        self.assertEqual(len(run.jobs()), 66)
        self.assertEqual(len(self.data), 11)
        self.assertEqual(len(self.raw["runs"]), 66)
        self.assertEqual(results.report(self.raw), results.OUTPUT.read_text())
        for row, (case, init, reference) in zip(self.raw["runs"], run.jobs(), strict=True):
            self.assertEqual({k: row[k] for k in run.FIELDS}, reference)
            self.assertEqual(row["seed"], 84000 + init - 340)
            selected = [
                values
                for cell, values in zip(self.raw["cells"], row["rows"], strict=True)
                if cell[1:3] == ["held4", 40]
            ]
            self.assertEqual(len(selected), 8)
            for key in ("menu_regret", "motion_rmse"):
                by_cell = np.array(selected)[:, self.raw["metrics"].index(key)]
                target = by_cell.mean() if key == "menu_regret" else np.linalg.norm(by_cell) / np.sqrt(len(selected))
                actual = results.scores(self.data, case, key, history="held4", delay_ms=40)
                self.assertAlmostEqual(actual[init - 340], target)

    def test_long_history_comparison_uses_training_pairs_as_the_unit(self):
        controls = json.loads(motion.SOURCE.read_text())["runs"]
        report = results.OUTPUT.read_text()
        for mode in ("attention", "signed"):
            short, long = [f"long-{mode}-{h}" for h in (8, 32)]
            fields = [mode.capitalize()]
            for h in ("uniform", "held4"):
                means = {}
                for row in self.raw["runs"]:
                    values = [
                        entry[self.raw["metrics"].index("menu_regret")]
                        for cell, entry in zip(self.raw["cells"], row["rows"], strict=True)
                        if cell[1] == h
                    ]
                    means[row["case"], row["init"]] = np.mean(values)
                diff = np.array([means[long, i] - means[short, i] for i in range(340, 346)])
                fields.append(f"{diff.mean():+.6f} ({(diff < 0).sum()}/6)")
            for key in ("trials", "delayed"):
                means = {(r["case"], r["init"]): np.mean([v["mean"] for v in r[key]]) for r in controls}
                diff = np.array([means[long, i] - means[short, i] for i in range(340, 346)])
                fields.append(f"{diff.mean():+.5f} ({(diff > 0).sum()}/6)")
            self.assertIn("| " + " | ".join(fields) + " |", report)

    def test_controls_cannot_be_substituted(self):
        for case, key, message in (
            ("original", "menu_regret", "Fixed 8"),
            ("attention", "zero_regret", "Unmatched"),
            ("long-attention-32", "motion_rmse", "Relabeling"),
        ):
            raw = {**self.raw, "runs": list(self.raw["runs"])}
            i = next(i for i, row in enumerate(raw["runs"]) if row["case"] == case)
            row = raw["runs"][i] = deepcopy(raw["runs"][i])
            j = study.METRICS.index(key)
            a, b = row["rows"][0], row["rows"][-1]
            a[j], b[j] = b[j], a[j]
            with self.assertRaisesRegex(ValueError, message):
                results.summarize(raw)
