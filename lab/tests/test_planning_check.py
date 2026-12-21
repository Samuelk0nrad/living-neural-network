"""Matched exploration streams, feedback isolation and the locked follow-up."""

import json
import unittest

import numpy as np

from lab.continual import (
    demo,
    selection,
    transfer_check,
    transfer_results,
)
from lab.continual import planning_check as study
from lab.continual import planning_schedule as schedules
from lab.continual.goals import _score
from lab.continual.lifetime import STEPS, schedule


class PlanningTests(unittest.TestCase):
    def test_only_the_override_mask_changes(self):
        for motors in (1, 4):
            seed = 44000
            original = schedule(seed, 0, motors, STEPS, grid=False)
            for name, (opening, probability, *_) in schedules.CASES.items():
                draws = schedules.draws(seed, motors, opening, probability)
                self.assertEqual(len(draws), STEPS)
                for i, ((forced, action, menu), (prior, old, choices)) in enumerate(zip(draws, original, strict=True)):
                    np.testing.assert_array_equal(action, old)
                    np.testing.assert_array_equal(menu, choices)
                    if name == "scheduled":
                        self.assertEqual(forced, prior)
                    if i < opening or probability == 0:
                        self.assertEqual(forced, i < opening)
        for args in ((-1, 0), (STEPS + 1, 0), (0, 1.1)):
            with self.assertRaises(ValueError):
                schedules.draws(1, 2, *args)

    def test_selection_sources_match_original_exactly(self):
        folder = transfer_results.FOLDER / "data"
        original = json.loads((folder / "penalties.json").read_text())["runs"]
        runs = json.loads((folder / "planning-schedule.json").read_text())["runs"]
        self.assertEqual(len(runs), len(selection.INITS) * len(schedules.CASES))
        for i in selection.INITS:
            x = next(
                r
                for r in original
                if r["init"] == i
                and r["source"] == transfer_check.CANDIDATE
                and r["variant"] == transfer_check.CALIBRATION
            )
            y = next(r for r in runs if r["init"] == i and r["case"] == "scheduled")
            self.assertEqual(x["trials"], y["trials"])
            self.assertEqual(x["goals"], y["goals"])

    def test_feedback_never_changes_physics_under_identical_commands(self):
        a, b = [study.Moving(19, feedback=feedback) for feedback in (True, False)]
        np.testing.assert_allclose(np.linalg.norm(a.targets, axis=1), 0.45)
        rates = np.diff(np.unwrap(np.arctan2(a.targets[:, 1], a.targets[:, 0]))) / 0.1
        self.assertTrue(0.4 <= abs(rates[0]) <= 1.2)
        np.testing.assert_allclose(rates, rates[0])
        self.assertEqual((len(a.observation), a.motors), (5, 3))
        for i, u in enumerate(np.random.default_rng(42).uniform(-1, 1, (STEPS, 3))):
            true, center = a.step(u), b.step(u)
            np.testing.assert_array_equal(a.observation, b.observation)
            self.assertAlmostEqual(true, _score(a.observation, a.targets[i]))
            self.assertAlmostEqual(center, _score(b.observation, 0))
        self.assertEqual(a.actual, b.actual)

    def test_first_training_fit_and_paired_summary(self):
        raw = json.loads(study.SOURCE.read_text())
        report = study.summarize(raw)
        self.assertIn(study.report(report), (transfer_results.FOLDER / "planning.md").read_text())
        self.assertTrue(report["decision"]["promote"])
        main = report["comparisons"]["scheduled"]["main"]
        self.assertEqual((main["wins"], main["n"], main["positive"]), (463, 672, 11))
        self.assertEqual(set(main["by_init"]), set(map(str, study.INITS)))
        self.assertEqual(report["comparisons"]["neutral"]["quad"]["wins"], 0)
        base = demo.load(transfer_results.FOLDER / "reach-zero-380.npz", centered=True)
        net = selection.configure(base, transfer_check.CALIBRATION)
        for case in ("immediate", "scheduled"):
            actual = study.moving(net, 48000, case)
            self.assertEqual(actual, raw["runs"][0]["scores"][case]["moving"][0])
        for bad in ({**raw, "runs": raw["runs"][:-1]}, {**raw, "steps": 199}, {**raw, "moving_body": "slide"}):
            with self.assertRaises(ValueError):
                study.summarize(bad)
        raw["runs"][0]["scores"]["immediate"]["moving"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            study.summarize(raw)
