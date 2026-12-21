"""Cross-check the motion studies, selection and live controller against the saved data."""

import json
import unittest

import numpy as np

from lab.continual import (
    control_check,
    control_choice,
    motion_check,
    motion_choice,
    motion_results,
    motion_study,
    wheel_balance,
)
from lab.watch.experiment import Experiment

ROOT = motion_choice.FOLDER


class MotionCheckTests(unittest.TestCase):
    def test_choice_reproduces_the_same_baseline_and_excludes_all_test_bodies(self):
        raw = json.loads(motion_choice.SOURCE.read_text())
        ref = json.loads(control_choice.SOURCE.read_text())
        baseline = {r["init"]: r for r in ref["runs"] if r["case"] == control_check.CHOSEN}
        for row in raw["runs"]:
            self.assertTrue({"wheel", "tanks", "crane", "tray"}.isdisjoint(t["body"] for t in row["trials"]))
            if row["case"] == "base":
                for field in ("trials", "delayed", "goals", "moving"):
                    self.assertEqual(row[field], baseline[row["init"]][field])
        choice, rows = motion_choice.decide(motion_choice.scores(raw))
        self.assertEqual(choice, motion_check.CHOSEN)
        self.assertEqual(rows[choice]["losses"], ["arm"])
        self.assertEqual(rows[choice]["ordinary_failures"], [5, 4, 4])
        self.assertEqual(motion_choice.report(), (ROOT / "motion-choice.md").read_text())
        raw["runs"][0]["trials"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            motion_choice.scores(raw)

    def test_motor_and_objective_pilots_reproduce_common_control(self):
        a = json.loads(motion_choice.PILOT.read_text())
        b = json.loads(motion_choice.GEOMETRY.read_text())
        self.assertEqual(motion_study.GEOMETRY, tuple(b["cases"]))
        self.assertEqual([v for v in a["runs"] if v["case"] == "base"], [v for v in b["runs"] if v["case"] == "base"])

    def test_confirmation_pairs_every_trial_and_uses_seven_primary_bodies(self):
        raw = json.loads(motion_check.SOURCE.read_text())
        data = motion_results.summarize(raw)
        self.assertEqual(motion_results.report(data), motion_results.OUTPUT.read_text())
        self.assertEqual(data["comparisons"]["original"]["main"]["n"], 672)
        self.assertEqual(data["comparisons"]["original"]["wheel"]["n"], 96)
        self.assertEqual(data["comparisons"]["neutral"]["wheel"]["n"], 96)
        self.assertNotIn("delayed", data["comparisons"]["neutral"])
        self.assertNotIn("wheel", control_check.BODIES)
        for label in motion_check.CASES:
            records = [r for r in raw["runs"] if r["case"] == label]
            main = [
                v["mean"] for r in records for v in r["trials"] if v["body"] not in ("tray", "crane", "tanks", "wheel")
            ]
            self.assertAlmostEqual(float(np.mean(main)), data["scores"][label]["main"])
        raw["runs"][0]["recipe"][0] = "base"
        with self.assertRaises(ValueError):
            motion_results.summarize(raw)

    def test_each_wheel_replay_matches_the_measured_first_visit(self):
        raw = json.loads(motion_check.SOURCE.read_text())
        records = {r["case"]: r for r in raw["runs"] if r["init"] == 480}
        for key, delay, onset in (("trials", 0, 0), ("delayed", 40, 0), ("long", 60, 0), ("change", 60, 10)):
            trial = Experiment(
                model="effect", reference="original480", seed=60000, body="wheel", delay=delay, onset=onset
            )
            start = trial.start()
            self.assertEqual((start["steps"], start["ticks"], start["motors"], start["sensors"]), (250, 4, 1, 3))
            frames = [trial.step() for _ in range(250)]
            for side, which in (("model", "effect"), ("reference", "original")):
                saved = next(v for v in records[which][key] if v["seed"] == 60000 and v["body"] == "wheel")
                for field in ("mean", "early", "late", "crashes"):
                    self.assertAlmostEqual(frames[-1][side][field], saved[field], places=14)
                angles = [p["angle"] for f in frames for p in f[side]["poses"]]
                self.assertAlmostEqual(np.mean(np.cos(angles)), saved["mean"], places=14)
            audit = trial.inspect(125)
            frame = frames[124]["model"]
            self.assertEqual(audit["outcomes"][frame["chosen"]][0], frame["reward"])

    def test_balance_counts_duration_not_only_final_position(self):
        angles = np.zeros(1000)
        angles[20:40] = np.pi
        angles[70:] = 2 * np.pi
        self.assertEqual(wheel_balance.balance(angles, 15), {"inside": 980, "first": 20, "longest": 960})
        self.assertEqual(
            wheel_balance.balance(np.zeros_like(angles), 10), {"inside": 1000, "first": 1000, "longest": 1000}
        )
        with self.assertRaises(ValueError):
            wheel_balance.balance(angles[:-1], 15)
        data = json.loads(wheel_balance.SOURCE.read_text())
        self.assertEqual(wheel_balance.report(data), (ROOT / "wheel-balance.md").read_text())
