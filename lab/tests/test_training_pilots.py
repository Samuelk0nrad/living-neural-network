"""Cheap checks for the research replay. The full numerical check uses rerun.py --check."""

import json
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

pilots = import_module("research.round-6.pilots.rerun")
controls = import_module("research.round-6.pilots.pilot_controls")


class TrainingPilotTests(unittest.TestCase):
    def test_independent_grid_covers_the_archive_once(self):
        cases = list(pilots.configurations())
        self.assertEqual(len(cases), 221)
        self.assertEqual(len({pilots.source(init, name) for _, init, name, _ in cases}), 44)
        self.assertEqual({init for _, init, _, _ in cases}, {330, 331, 332, 340, 341})
        path = Path(pilots.__file__).resolve().parents[1] / "data" / "pilots.json"
        rows = json.loads(path.read_text())["runs"]
        self.assertCountEqual(
            [(lane, init, f"{name}_{case}") for lane, init, name, case in cases],
            [(row["lane"], row["init"], row["variant"]) for row in rows],
        )

    def test_generated_checkpoint_is_private_and_summary_uses_all_four_seeds(self):
        model = pilots.balanced.BalancedProbe(340, "motion", True, width=8)
        with TemporaryDirectory() as root, patch.object(pilots, "train", return_value=(model, 1)):
            path = Path(root)
            pilots.build(path, 340, "future")
            with self.assertRaises(FileExistsError):
                pilots.build(path, 340, "future")

            def visit(net, body, seed):
                self.assertEqual(net.width, 8)
                self.assertEqual(net.penalty, 0.02)
                self.assertIn(seed, range(44000, 44004))
                return {"mean": (seed - 44000) / 7, "crashes": seed - 44000}

            with patch.object(pilots.balanced, "visit", side_effect=visit) as replay:
                row = pilots.score(path, "response", 340, "future", "p0.02")
            self.assertEqual(replay.call_count, 28)
            self.assertEqual(row["reward"], dict.fromkeys(pilots.screen.BODIES, 0.21428571))
            self.assertEqual(row["crashes"], {"raw_drone": 6, "cartpole": 6, "quad": 6})

    def test_separating_prior_and_residual_preserves_two_step_scores(self):
        model = pilots.balanced.BalancedProbe(330, "motion", True)
        rng = np.random.default_rng(330)
        past = rng.normal(size=(2, 8, 5))
        memory = rng.normal(size=(2, 8, 5))
        memory[:, :, -1] = 1
        memory[1, :4, -1] = 0
        now = rng.normal(size=(2, 3))
        commands = rng.uniform(-1, 1, (2, 4, 2))
        _, base, correction = controls.forecasts(model, past, memory, now, commands)
        for i in range(2):
            adjustment = model.adjust(memory[i], past[i])
            delta = model.dynamics.rollout(past[i : i + 1].repeat(4, axis=0), commands[i, :, None].repeat(2, axis=1))
            predicted = now[i] + delta.cumsum(1).reshape(8, 3)
            expected = model.score(predicted, adjustment)
            np.testing.assert_allclose(base[i] + correction[i] + adjustment[1], expected, atol=1e-12, rtol=0)
