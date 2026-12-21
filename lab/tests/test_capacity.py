"""Verify that history and dynamics width are the only experimental changes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual import capacity, latency_training, selection
from lab.continual.context import ContextAgent


class CapacityTests(unittest.TestCase):
    def test_sizes_and_frozen_controller_use_the_requested_dimensions(self):
        sizes = {
            "base": 4058,
            "h4": 3386,
            "h6": 3722,
            "h12": 4730,
            "h16": 5402,
            "w24": 1610,
            "w72": 7658,
            "w96": 12410,
        }
        self.assertEqual(set(capacity.CASES), set(sizes))
        for case, (history, width) in capacity.CASES.items():
            net = capacity.model(340, case)
            self.assertEqual((net.history, net.width), (history, width))
            self.assertEqual((net.dynamics.history, net.dynamics.width), (history, width))
            self.assertEqual(net.importance[0].shape, (history, 24))
            self.assertEqual((len(net.readout[0]), net.penalty), (24, 0.01))
            self.assertEqual(sum(a.size for a in net.weights), sizes[case])
            self.assertTrue(history == 8 or width == 48)
            configured = selection.configure(net, "p0.001")
            self.assertEqual((configured.variant, configured.penalty), ("full-slope", 0.001))
            agent = ContextAgent(configured, "frozen", 340)
            agent.connect(4, 2)
            before = np.zeros(4)
            for t in range(1, 21):
                command = np.array([t, -t]) / 20
                after = np.array([0.01 * t, 0.0, -0.02 * t, t / 20])
                agent.observe(command, after - before, before=before)
                before = after
            expected = np.arange(21 - history, 21) / 20
            np.testing.assert_array_equal(agent.past[:, 0], expected)
            np.testing.assert_allclose(agent.memory[:, -2], expected)
            scores = agent.forecasts(before, np.zeros((19, 2)), horizon=2)
            self.assertEqual(scores.shape, (19, 2))
            self.assertTrue(np.all(np.isfinite(scores)))
            for a, b in zip(net.weights, configured.weights, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_all_shapes_keep_goals_actions_and_recent_history(self):
        def capture(case):
            with patch.object(capacity, "train", return_value=8) as trainer:
                capacity.fit(340, case, episodes=32, epochs=1)
            (loss, rows, init), options = trainer.call_args
            self.assertEqual((loss.strength, init, options), (60.0, 340, {"epochs": 1, "batch": 32}))
            self.assertEqual(len(rows), 4)
            return rows

        longest = capture("h16")
        for case, (history, _) in capacity.CASES.items():
            for (packed, choices, labels), (full, commands, targets) in zip(capture(case), longest, strict=True):
                # Last row carries the query. Prior rows contain observations
                # and the associated commands, movements, rewards and validity.
                np.testing.assert_array_equal(packed, full[:, -(history + 1) :])
                np.testing.assert_array_equal(choices, commands)
                np.testing.assert_array_equal(labels, targets)

    def test_reference_retrains_exactly_and_custom_archives_round_trip(self):
        ref, count = latency_training.fit(340, "ends", ticks=4, episodes=32, epochs=1)
        net, updates = capacity.fit(340, "base", episodes=32, epochs=1)
        self.assertEqual(count, updates)
        for a, b in zip(ref.weights, net.weights, strict=True):
            np.testing.assert_array_equal(a, b)
        with TemporaryDirectory() as directory:
            for case in ("h16", "w24"):
                custom, n = capacity.fit(340, case, episodes=32, epochs=1)
                self.assertEqual(n, count)
                path = Path(directory) / f"{case}.npz"
                capacity.save(custom, path)
                restored = capacity.load(path)
                self.assertEqual((restored.history, restored.width), capacity.CASES[case])
                for a, b in zip(custom.weights, restored.weights, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_choice_profile_reuses_one_history_and_rotates_the_order(self):
        labels = (np.zeros((1, 33, 2)), np.zeros((1, 32, 2)), None, np.arange(32)[None] / 32)
        seen = []

        def loaded(path):
            return capacity.model(340, path.stem.split("-")[0])

        def record(agent, before, menu, *, horizon):
            self.assertEqual(horizon, 2)
            self.assertEqual(before[-1], 30 / 32)
            self.assertEqual(agent.memory[-1, -2], before[-1])
            seen.append(((agent.model.history, agent.model.width), len(menu)))

        with (
            patch.object(capacity.reached_branches, "labelled", return_value=labels),
            patch.object(capacity, "load", side_effect=loaded),
            patch.object(ContextAgent, "choose", new=record),
            patch.object(capacity, "process_time_ns", side_effect=range(0, 4_000_000, 10_000)),
        ):
            result = capacity.choice_cost(340, Path("."))
        self.assertEqual(result["menu_seed"], 44000)
        self.assertEqual(result["us_per_choice"], {case: [1.0] * 25 for case in capacity.CASES})
        order = list(capacity.CASES.values())
        expected = [(shape, size) for shape in order for size in (19, 21)]  # warmup
        for _ in range(25):
            expected.extend((shape, size) for shape in order for size in (19, 21) * 5)
            order = order[1:] + order[:1]
        self.assertEqual(seen, expected)

    def test_rejects_bad_dimensions_data_and_changed_reference(self):
        with self.assertRaises(ValueError):
            capacity.fit(340, "other", episodes=32, epochs=1)
        with self.assertRaises(ValueError):
            capacity.fit(340, "base", episodes=31, epochs=1)
        with patch.object(capacity, "REFERENCE") as fixture:
            fixture.read_text.return_value = '{"runs":[{"init":340,"case":"p0.001/radius-square","trials":[1]}]}'
            with self.assertRaisesRegex(ValueError, "scores changed"):
                capacity.check_reference(capacity.model(340, "base"), 340, {"trials": []}, None)
