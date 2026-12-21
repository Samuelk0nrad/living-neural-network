"""Audit transfer of the one selected history rule across paired training runs."""

import json
import unittest

import numpy as np

from lab.continual import adaptive_check, file_trials, motion_check, screen
from lab.continual import history_check as study
from lab.continual import history_results as results


class HistoryTests(unittest.TestCase):
    def test_test_design_shares_a_training_file_and_stays_out_of_file_selection(self):
        starts = [s for init in study.INITS for s in study.seeds(init)]
        self.assertEqual(starts, list(range(68000, 68096)))
        self.assertEqual(study.INITS, tuple(range(520, 532)))
        self.assertTrue(set(starts).isdisjoint(file_trials.DEVELOPMENT + file_trials.FRESH + adaptive_check.SEEDS))
        self.assertEqual(study.CASES["adaptive"], ("ends", 4, "last16-check2", "radius-square"))
        self.assertEqual(study.CASES["original"], ("ends", 4, "p0.001", "radius-square"))
        self.assertEqual(study.BODIES, motion_check.BODIES)
        for init in (341, 460, 532):
            with self.assertRaises(ValueError):
                study.seeds(init)

    def test_saved_visits_reproduce_the_report_pairing_and_goal_checks(self):
        summary = results.load()
        self.assertEqual(results.report(summary), results.OUTPUT.read_text())
        raw = json.loads(study.SOURCE.read_text())
        pairs = {(r["case"], r["init"]): r for r in raw["runs"]}
        self.assertEqual(len(pairs), 36)
        draws = np.random.default_rng(619).integers(12, size=(20_000, 12))

        def measurements(case, condition):
            return np.array(
                [[t["mean"] for t in pairs[case, i][condition] if t["body"] in screen.BODIES] for i in study.INITS]
            )

        for key, condition in (("main", "trials"), ("delayed", "delayed")):
            diff = measurements("adaptive", condition) - measurements("original", condition)
            stats = summary["comparisons"]["original"][key]
            self.assertEqual(diff.shape, (12, 56))
            self.assertEqual(stats["wins"], (diff > 0).sum())
            self.assertAlmostEqual(stats["gain"], diff.mean())
            self.assertAlmostEqual(stats["low"], np.quantile(diff.mean(axis=1)[draws].mean(axis=1), 0.025))
            ahead = (diff.mean(axis=1) > 0).sum()
            self.assertEqual(stats["positive"], ahead)
            self.assertEqual(summary["decision"][key], ahead >= 10 and diff.mean() > 0)
        for name in ("feedback", "reversal"):

            def goals(case, name=name):
                return np.array(
                    [
                        [
                            r["reversal"] if name == "reversal" else r["ring"] - r["cross"]
                            for r in pairs[case, i]["goals"]
                        ]
                        for i in study.INITS
                    ]
                )

            changes = (goals("adaptive") - goals("original")).mean(axis=1)
            self.assertAlmostEqual(summary["comparisons"]["original"][name]["gain"], changes.mean())
            self.assertEqual(summary["decision"][name], (changes > 0).sum() >= 10 and changes.mean() > 0)

    def test_reject_wrong_checksum_different_weights_and_changed_setting(self):
        for what in ("mispaired", "reused", "setting", "duration", "training"):
            raw = json.loads(study.SOURCE.read_text())
            rows = {(r["case"], r["init"]): r for r in raw["runs"]}
            first = rows["adaptive", 520]
            if what == "mispaired":
                first["sha256"] = rows["adaptive", 521]["sha256"]
            elif what == "reused":
                for case in study.PRIMARY:
                    rows[case, 520]["sha256"] = rows[case, 521]["sha256"]
            elif what == "setting":
                first["recipe"][2] = "last24-check2"
            elif what == "duration":
                first["delayed"][0]["proposals"] -= 1
            else:
                first["init"] = 341
            with self.assertRaises(ValueError):
                results.summarize(raw)
