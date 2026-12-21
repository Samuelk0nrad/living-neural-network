"""Causality and clock alignment checks independent of the external drive archive."""

import json
import unittest

import numpy as np

from lab.continual import drives
from lab.continual import recorded_motion as study
from lab.continual.core import advance
from lab.continual.ports import PortPredictor
from lab.watch.experiment import MODELS


class RecordedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        self.inputs = np.repeat(rng.uniform(-1, 1, 100), 5)
        self.inputs[349] = self.inputs[350]
        self.speed = rng.normal(size=500)
        self.net = PortPredictor(3, width=4)

    def test_voltage_blocks_are_complete_and_do_not_average_readings(self):
        actual = study.grid(self.inputs, self.speed, 5)
        for observed, expected in zip(actual[:2], drives.grid(self.inputs, self.speed, 5), strict=True):
            np.testing.assert_array_equal(observed, expected)
        np.testing.assert_array_equal(np.flatnonzero(actual[2]), [69])
        cmd, speed, mixed = study.grid(np.arange(14), np.arange(14) ** 2, 4)
        np.testing.assert_array_equal(cmd[:, 0], [1.5, 5.5, 9.5])
        np.testing.assert_array_equal(mixed, [True, True, True])
        np.testing.assert_array_equal(speed, [0, 16, 64, 144])
        with self.assertRaises(ValueError):
            study.forecasts(self.net, self.inputs[:495], self.speed[:495], 4)

    def test_all_phases_use_the_same_physical_origins_and_endpoints(self):
        class Sum:
            def rollout(self, past, commands):
                return commands

        self.assertEqual((len(study.STARTS), study.ALIGNED.sum()), (76, 19))
        for stride in (4, 5):
            values, _, _ = study.forecasts(Sum(), self.inputs, self.speed, stride)
            for i, t in enumerate(study.STARTS):
                for j, horizon in enumerate([stride, 2 * stride, 20]):
                    expected = self.speed[t] + self.inputs[t : t + horizon].sum() / stride
                    self.assertAlmostEqual(values["frozen"][i, j], expected)
                    held = self.inputs[t - stride : t].mean()
                    self.assertAlmostEqual(values["hold"][i, j], self.speed[t] + held * horizon / stride)
            row = study.evaluate(Sum(), self.inputs, self.speed, stride)
            changes = self.speed[study.STARTS + 20] - self.speed[study.STARTS]
            self.assertAlmostEqual(row["rmse"]["persistence"][-1], np.sqrt(np.mean(changes**2)))
            self.assertAlmostEqual(row["aligned_400"]["persistence"], np.sqrt(np.mean(changes[::4] ** 2)))
            for name in ("persistence", "hold"):
                effect = values["frozen"][:, -1] - values[name][:, -1]
                self.assertAlmostEqual(row["rms_difference_400"][name], np.sqrt(np.mean(effect**2)))

    def test_prior_linear_baseline_and_native_grid_reproduce_round_five(self):
        for name in ("persistence", "linear", "frozen"):
            result = drives.evaluate(self.net, name, 0, self.inputs, self.speed, 5)
            row = study.evaluate(self.net, self.inputs, self.speed, 5)
            np.testing.assert_allclose(row["rmse"][name], list(result["all"].values()), rtol=1e-14)

    def test_no_later_readings_or_commands_beyond_a_horizon_enter_predictions(self):
        index = 29  # An origin off the 80 ms grid.
        t = study.STARTS[index]
        for stride in (4, 5):
            predicted, _, _ = study.forecasts(self.net, self.inputs, self.speed, stride)
            changed = self.speed.copy()
            changed[t + 1 :] += 10
            observed, _, _ = study.forecasts(self.net, self.inputs, changed, stride)
            for name in study.METHODS:
                np.testing.assert_array_equal(predicted[name][: index + 1], observed[name][: index + 1])
            for j, horizon in enumerate((stride, 2 * stride, 20)):
                commands = self.inputs.copy()
                commands[t + horizon :] *= -1
                modified, _, _ = study.forecasts(self.net, commands, self.speed, stride)
                for name in study.METHODS:
                    np.testing.assert_array_equal(predicted[name][index, : j + 1], modified[name][index, : j + 1])

    def test_viewer_weights_and_measured_eight_row_context_match_direct_rollout(self):
        raw = json.loads(study.SOURCE.read_text())
        text = study.SOURCE.parent.parent / "recordings.md"
        self.assertIn(study.report(raw), text.read_text())
        for row in raw["runs"]:
            checkpoint = MODELS[row["case"]]
            self.assertEqual(row["checkpoint"], checkpoint.file)
            stride = checkpoint.ticks
            self.assertEqual(row["horizons_ms"], [20 * stride, 40 * stride, 400])
            model = checkpoint.load("frozen", 0).model.dynamics
            for weight in model.weights:
                weight.setflags(write=False)
            actual, _, _ = study.forecasts(model, self.inputs, self.speed, stride)
            for i in range(4):
                t = study.STARTS[i]
                past = np.zeros((8, 2))
                for k in range(t - 8 * stride, t, stride):
                    command = np.array([self.inputs[k : k + stride].mean()])
                    change = np.array([self.speed[k + stride] - self.speed[k]])
                    past = advance(past, command, change)
                reading = self.speed[t]
                predicted = []
                for k in range(t, t + 20, stride):
                    action = np.array([self.inputs[k : k + stride].mean()])
                    delta = model.predict(past, action[None])[0]
                    reading += delta[0]
                    predicted.append(reading)
                    past = advance(past, action, delta)
                np.testing.assert_allclose(actual["frozen"][i], [predicted[0], predicted[1], predicted[-1]])
        raw["runs"][0]["trials"][0]["rmse"]["persistence"][-1] += 0.1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.report(raw)


if __name__ == "__main__":
    unittest.main()
