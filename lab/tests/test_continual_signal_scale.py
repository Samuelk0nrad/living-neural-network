"""Causal unit changes and recording controls, with no external data or training runs."""

import hashlib
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual import drives, signal_scale
from lab.continual.ports import PortPredictor
from lab.transfer.model import SCALE


class SignalScaleTests(unittest.TestCase):
    def test_examples_and_online_updates_share_the_pre_action_unit_per_sensor(self):
        rng = np.random.default_rng(907)
        actions = rng.uniform(-1, 1, (2, 12, 2))
        observations = rng.normal(size=(2, 13, 3)) * [1e-8, 100, 0]
        observations[:, 8:, 2] = 50
        frames, commands, targets = signal_scale.examples(observations, actions, None, 8)
        for episode in range(2):
            agent = signal_scale.LocalUnits(PortPredictor(3, width=4), "online", 3)
            past = np.zeros((8, 5))
            for t, action in enumerate(actions[episode]):
                row = episode * 12 + t
                changes = past[:, 2:]
                units = np.linalg.norm(changes, axis=0) / np.sqrt(8)
                units[units == 0] = SCALE
                delta = observations[episode, t + 1] - observations[episode, t]
                np.testing.assert_array_equal(frames[row, :, :2], past[:, :2])
                np.testing.assert_allclose(frames[row, :, 2:], changes / units)
                np.testing.assert_array_equal(commands[row], action)
                np.testing.assert_allclose(targets[row], delta / units * SCALE)
                agent.observe(past, action, delta)
                for actual, expected in zip(agent.learning.rows[-1], (frames[row], action, targets[row]), strict=True):
                    np.testing.assert_array_equal(actual, expected)
                past = signal_scale.append_raw(past, action, delta)

    def test_each_planned_step_recomputes_units_from_private_raw_predictions(self):
        class Predictor:
            def predict(self, frames, action):
                return SCALE * action

        model = signal_scale.LocalUnits(Predictor(), "frozen", 7)
        past = np.zeros((8, 2))
        past[0, 1] = np.sqrt(8)
        plans = np.array([[[2], [1], [-1]], [[-3], [1], [-1]]], dtype=float)
        original = past.copy()
        forecast = model.rollout(past, plans)
        np.testing.assert_array_equal(past, original)
        self.assertEqual(model.learning.seen, 0)
        for i, first in enumerate((2.0, -3.0)):
            # The sole measured change leaves the history after the first command.
            second = abs(first) / np.sqrt(8)
            third = -np.hypot(first, second) / np.sqrt(8)
            np.testing.assert_allclose(forecast[i, :, 0], [first, second, third])

    def test_future_measurements_do_not_influence_open_forecasts(self):
        actions = np.cos(np.arange(44) / 3)[:, None]
        readings = np.sin(np.arange(45) / 5)
        starts = np.arange(20, 41)

        def forecast(observations):
            agent = signal_scale.LocalUnits(PortPredictor(2, width=4), "online", 2)
            result = drives.rolling(
                agent, agent, actions, observations, starts, signal_scale.HORIZONS, append=signal_scale.append_raw
            )
            self.assertEqual(agent.learning.optimizer.steps, len(actions))
            return result

        changed = readings.copy()
        changed[29:] += 10
        initial, perturbed = forecast(readings), forecast(changed)
        np.testing.assert_array_equal(initial[starts <= 28], perturbed[starts <= 28])
        self.assertFalse(np.array_equal(initial[starts > 28], perturbed[starts > 28]))

    def test_drive_controls_match_across_studies_and_preserve_both_checkpoints(self):
        volts = np.repeat(np.cos(np.arange(100) / 10), 5)
        speed = np.sin(np.arange(500) / 20)
        commands, readings = drives.grid(volts, speed, 5)
        starts = np.arange(20, len(readings) - 4)
        np.testing.assert_array_equal(starts * 5, drives.STARTS)
        trained = {False: PortPredictor(8, width=4), True: PortPredictor(9, width=4)}
        snapshots = {k: [w.copy() for w in model.weights] for k, model in trained.items()}
        source = {"original": False, "deployment": False, "local": True, "frozen": True}
        for method in signal_scale.METHODS:
            # Supply only the designated checkpoint. Scratch and baselines must work without either.
            weights = {source[method]: trained[source[method]]} if method in source else {}
            result = signal_scale.evaluate(weights, method, 8, commands, readings, starts)
            if method in ("persistence", "linear", "original"):
                previous = "online" if method == "original" else method
                expected = drives.evaluate(trained[False], previous, 8, volts, speed, 5)["all"]
                for step in (1, 2, 4):
                    self.assertAlmostEqual(result[str(step)], expected[str(step * 100)])
            for key, model in trained.items():
                for weight, saved in zip(model.weights, snapshots[key], strict=True):
                    np.testing.assert_array_equal(weight, saved)

    def test_tanks_use_only_estimation_columns_and_complete_transitions(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "tanks.zip"
            with self.assertRaises(FileNotFoundError):
                signal_scale.read_tanks(path)
            csv = "uEst,uVal,yEst,yVal,Ts\n" + "".join(f"{i},ignored,{3 * i},ignored,4\n" for i in range(1024))
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("CascadedTanksFiles/dataBenchmark.csv", csv)
            with self.assertRaises(ValueError):
                signal_scale.read_tanks(path)
            with patch.object(signal_scale, "DIGEST", hashlib.sha256(path.read_bytes()).hexdigest()):
                pump, level = signal_scale.read_tanks(path)
        np.testing.assert_array_equal(pump, np.arange(1023)[:, None] / 10)
        np.testing.assert_array_equal(level, 3 * np.arange(1024))
        errors = signal_scale.evaluate(None, "persistence", 1, pump, level, np.arange(20, 1020))
        self.assertEqual(errors, {"1": 3.0, "2": 6.0, "4": 12.0})
