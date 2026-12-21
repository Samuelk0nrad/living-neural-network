"""Audit preselected action scales on fresh times, motors and connected tanks."""

import json
import unittest

import numpy as np

from lab.continual import (
    checkpoint_results,
    checkpoint_trials,
    control_choice,
    control_results,
    control_selection,
    latency_results,
    transfer_results,
)
from lab.continual import control_check as study
from lab.watch.experiment import MODELS, Experiment

FOLDER = transfer_results.FOLDER


class ControlTests(unittest.TestCase):
    def test_locked_choice_and_reused_baselines(self):
        raw = json.loads(control_choice.SOURCE.read_text())
        self.assertEqual(control_choice.report(raw), (FOLDER / "control-choice.md").read_text())
        choice, report = control_choice.decide(control_choice.scores(raw))
        self.assertEqual(choice, study.CHOSEN)
        row = report[choice]
        self.assertEqual(row["trials_failures"], [-4, -48, -10])
        self.assertEqual(row["delayed_failures"], [-6, -31, 4])
        self.assertEqual(row["losses"], ["rover"])
        check = json.loads((FOLDER / "data/latency-selection.json").read_text())
        for trial in raw["runs"]:
            if trial["case"] not in ("original", control_choice.PARENT):
                continue
            family, ticks, *_ = control_selection.CASES[trial["case"]]
            match = next(
                r for r in check["runs"] if (r["variant"], r["ticks"], r["init"]) == (family, ticks, trial["init"])
            )
            for field in ("trials", "delayed"):
                self.assertEqual(trial[field], match[field])
        raw["runs"][0]["moving"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            control_choice.scores(raw)

    def test_confirmation_records_include_late_tank_scores_outside_main(self):
        raw = json.loads(study.SOURCE.read_text())
        summary = control_results.summarize(raw)
        self.assertEqual(control_results.report(summary), (FOLDER / "control-results.md").read_text())
        self.assertTrue(summary["decision"]["promote"])
        self.assertFalse(summary["decision"]["sampling"])
        compare = summary["comparisons"]
        self.assertEqual(compare["original"]["main"]["n"], 672)
        self.assertEqual(compare["parent"]["both"]["n"], 672)
        self.assertEqual(compare["original"]["tanks_after"]["n"], 96)
        self.assertNotIn("delayed", compare["neutral"])
        self.assertNotIn("long", compare["parent"])
        for case in study.CASES:
            tanks = [t["late"] for r in raw["runs"] if r["case"] == case for t in r["trials"] if t["body"] == "tanks"]
            self.assertEqual(len(tanks), 96)
            self.assertEqual(summary["scores"][case]["tanks_after"], float(np.mean(tanks)))
        self.assertNotIn("tanks", latency_results.NAMES)

    def test_released_files_and_training_study_remain_distinct(self):
        raw = json.loads(checkpoint_trials.SOURCE.read_text())
        summary = checkpoint_results.summarize(raw)
        self.assertEqual(checkpoint_results.report(summary), checkpoint_results.OUTPUT.read_text())
        ordinary = summary["trials"]["scores"]["main"]
        self.assertLess(ordinary["low"], 0)
        self.assertGreater(ordinary["high"], 0)
        self.assertGreater(summary["delayed"]["scores"]["main"]["low"], 0)
        for name, (path, _) in checkpoint_trials.CASES.items():
            self.assertEqual(MODELS[name].path.name, path)
        for condition, delay in zip(checkpoint_trials.CONDITIONS, (0, 40), strict=True):
            session = Experiment(reference="immediate", body="rover", seed=58000, delay=delay)
            start = session.start()
            for _ in range(start["steps"]):
                end = session.step()
            for side, case in (("model", "candidate"), ("reference", "immediate")):
                saved = next(s for s in raw["runs"][0][case][condition] if s["body"] == "rover")
                for key in ("mean", "late", "early", "crashes"):
                    self.assertAlmostEqual(end[side][key], saved[key], places=14)
        raw["runs"][0]["candidate"]["trials"][0]["proposals"] += 1
        with self.assertRaises(ValueError):
            checkpoint_results.summarize(raw)

    def test_reject_crossed_methods_or_lost_trial(self):
        raw = json.loads(study.SOURCE.read_text())
        for bad in ({"chosen": "p0.003/uniform"}, {"runs": raw["runs"][:-1]}, {"inits": list(range(440, 452))}):
            with self.assertRaises(ValueError):
                control_results.indexed({**raw, **bad})
        r = raw["runs"][0]
        before = r["recipe"]
        r["recipe"] = list(study.PARENT)
        with self.assertRaises(ValueError):
            control_results.indexed(raw)
        r["recipe"] = before
        r["delayed"].pop()
        with self.assertRaises(ValueError):
            control_results.indexed(raw)

    def test_live_tank_goal_and_action_distribution(self):
        rows = control_results.indexed(json.loads(study.SOURCE.read_text()))
        self.assertEqual(MODELS["candidate"].path, MODELS["parent"].path)
        self.assertNotEqual(MODELS["candidate"].sampling, MODELS["parent"].sampling)
        for ref, case, delay, onset, key in (
            ("original460", "original", 0, 0, "trials"),
            ("parent", "parent", 40, 0, "delayed"),
            ("original460", "original", 60, 10, "change"),
        ):
            trial = Experiment(model="candidate", reference=ref, body="tanks", seed=56000, delay=delay, onset=onset)
            start = trial.start()
            self.assertEqual((start["steps"], start["ticks"]), (250, 4))
            frames = [trial.step() for _ in range(250)]
            for side, which in (("model", "candidate"), ("reference", case)):
                poses = [pose for frame in frames for pose in frame[side]["poses"]]
                self.assertEqual(len(poses), 1000)
                self.assertEqual(poses[498]["target"], start["scene"]["target"])
                self.assertEqual(poses[499]["target"], start["scene"]["target"][::-1])
                target = next(t for t in rows[which, 460][key] if t["body"] == "tanks" and t["seed"] == 56000)
                for field in ("mean", "early", "late", "crashes"):
                    self.assertAlmostEqual(frames[-1][side][field], target[field], places=14)
            if ref == "parent":
                for a, b in zip(trial.draws, trial.ref_draws, strict=True):
                    np.testing.assert_array_equal(a[2], b[2] * np.max(np.abs(b[2]), axis=1, keepdims=True))
            for i in (124, 125, 126, 250):
                actual = frames[i - 1]["model"]
                checked = trial.inspect(i)
                self.assertEqual(checked["outcomes"][actual["chosen"]][0], actual["reward"])
                self.assertEqual(checked["proposals"][actual["chosen"]], actual["action"])
