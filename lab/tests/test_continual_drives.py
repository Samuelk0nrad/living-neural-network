"""Causality and sample timing checks that do not require the external motor archive."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lab.continual import drives
from lab.continual.plasticity import Plasticity
from lab.continual.ports import PortPredictor


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.u = np.repeat(np.cos(np.arange(100) * 0.1), 5)
        self.z = np.sin(np.arange(500) * 0.05)

    def test_alignment_preserves_exact_holds_and_averages_a_partial_hold(self):
        self.u[349] = self.u[350]
        commands, speed = drives.grid(self.u, self.z, 5)
        self.assertEqual(commands.shape, (99, 1))
        np.testing.assert_array_equal(speed, self.z[::5])
        self.assertEqual(commands[69, 0], self.u[345:350].mean())
        np.testing.assert_array_equal(commands[:69, 0], self.u[:345:5])
        commands, speed = drives.grid(self.u, self.z, 1)
        np.testing.assert_array_equal(commands[:, 0], self.u[:-1])
        np.testing.assert_array_equal(speed, self.z)

    def test_persistence_matches_physical_targets_on_both_grids(self):
        for stride in drives.STRIDES:
            row = drives.evaluate(None, "persistence", 1, self.u, self.z, stride)
            for horizon in drives.HORIZONS:
                indices = np.arange(100, 480, 5)
                residual = self.z[indices + horizon // 20] - self.z[indices]
                self.assertEqual(len(indices), 76)
                self.assertAlmostEqual(row["all"][str(horizon)], np.sqrt(np.mean(residual**2)))
                self.assertAlmostEqual(row["early"][str(horizon)], np.sqrt(np.mean(residual[:30] ** 2)))
                self.assertAlmostEqual(row["late"][str(horizon)], np.sqrt(np.mean(residual[30:] ** 2)))

    def test_future_measurements_cannot_change_predictions_at_or_before_cut(self):
        def run(method, actions, obs, stride):
            if method == "linear":
                net = learner = drives.Linear()
            else:
                net = PortPredictor(3, width=4)
                learner = Plasticity(net, method, 0)
            return drives.forecast(net, learner, actions, obs, stride)

        for stride in drives.STRIDES:
            actions, readings = drives.grid(self.u, self.z, stride)
            changed = readings.copy()
            changed[200 // stride + 1 :] += 1
            for method in ("linear", "online"):
                before = run(method, actions, readings, stride)
                after = run(method, actions, changed, stride)
                self.assertEqual(before.shape, (76, 3))
                np.testing.assert_array_equal(before[:21], after[:21])
                self.assertFalse(np.array_equal(before[21:], after[21:]))

    def test_voltage_plan_stops_at_forecast_endpoint(self):
        class Summing:
            def rollout(self, history, commands):
                return commands

        for stride in drives.STRIDES:
            actions, readings = drives.grid(self.u, self.z, stride)
            forecast = drives.forecast(Summing(), None, actions, readings, stride)
            for i, t in enumerate(drives.STARTS // stride):
                for j, h in enumerate(drives.HORIZONS):
                    expected = readings[t] + actions[t : t + h // (20 * stride)].sum()
                    self.assertAlmostEqual(forecast[i, j], expected)

    def test_corrupt_archive_fails_before_parse(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "data.zip"
            with self.assertRaises(FileNotFoundError):
                drives.read_records(folder)
            folder.write_bytes(b"not the measurements")
            with self.assertRaises(ValueError):
                drives.read_records(folder)
