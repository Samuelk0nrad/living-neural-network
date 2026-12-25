"""Check continued viewer dynamics, labels, group statistics and frame censoring."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, duration_fixed, frequency_fixed, installed
from lab.continual.loop import endurance as e
from lab.watch.experiment import Experiment


class EnduranceTest(unittest.TestCase):
    def test_registered_comparison(self):
        self.assertEqual(len(e.PRESETS), 7)
        self.assertEqual(e.STARTS.shape, (12, 8))
        np.testing.assert_array_equal(e.STARTS.ravel(), np.arange(1260000, 1260096))
        self.assertEqual(e.ROUNDS * e.FRAMES * e.SECONDS, 160)
        for k, preset in e.PRESETS.items():
            study = next(
                s for s in (frequency_fixed.STUDY, duration_fixed.STUDY, installed.original()) if k in s.presets
            )
            self.assertEqual(study.presets[k], preset)
            self.assertFalse(set(e.STARTS.flat) & set(study.starts.flat))

    def test_original_first_window_and_matching_viewer_across_boundary(self):
        case, body, delay = "long_changing", "cartpole", 40
        seed = int(frequency_fixed.STARTS[0, 0])
        with patch.object(e, "ROUNDS", 2):
            values, events, fingerprint = e.visit((case, seed, body, delay))
        with np.load(frequency_fixed.FILE, allow_pickle=False) as data:
            self.assertEqual(data["cases"][frequency_fixed.STUDY.cases.index(case)], case)
            row = data["values"][frequency_fixed.STUDY.cases.index(case), 0, 0, archive.BODIES.index(body), 1]
            np.testing.assert_array_equal(row, values[0])
        real = Experiment(model=e.PRESETS[case], reference=e.PRESETS["long_mixed"], body=body, seed=seed, delay=delay)
        total = 0
        for j in range(2):
            for i in range(250):
                step = real.step()
                self.assertEqual(step["visit"], j)
                m = step["model"]
                self.assertEqual(m["totalCrashes"] - total, events[j, i])
                total = m["totalCrashes"]
            np.testing.assert_array_equal(values[j, :4], [m[k] for k in archive.RESULTS[:4]])
        self.assertEqual(fingerprint.shape, (32,))

    def test_earlier_rank_draws_are_replaced_on_the_second_round(self):
        pilot = installed.Pilot(["arm"], e.PRESETS["rank"], "frozen", 680000, False)
        first = installed.window(pilot, "rank", 680000, 0)
        second = installed.window(pilot, "rank", 680000, 1)
        self.assertNotEqual(first[2], second[2])
        self.assertEqual(pilot.total_crashes, 0)
        with np.load(installed.FILE, allow_pickle=False) as data:
            index = (installed.CASES.index("rank"), 0, 0, archive.BODIES.index("arm"), 0)
            for column, v in zip(("values", "actions", "menus"), first, strict=True):
                np.testing.assert_array_equal(data[column][index], v)

    def test_first_and_last_frames_and_visits_without_failures(self):
        marks = np.zeros((4, 8, 250), dtype=np.uint8)
        marks[0, 0, 0] = marks[0, 0, -1] = marks[1, 3, -1] = marks[2, -1, -1] = 1
        f = e.failures(marks)
        self.assertEqual((f["events"], f["later"], f["visits"]), (4, 1, 4))
        self.assertAlmostEqual(f["seconds"], (0.08 + 80 + 160 + 160) / 4)
        self.assertEqual(f["free"], [0.75, 0.5, 0.25])

    def test_file_and_body_axes_and_paired_late_contrasts(self):
        with patch.object(e, "FRAMES", 1):
            rewards = np.zeros((12, *e.DIMENSIONS, 8))
            marks = np.zeros((*rewards.shape, 1), dtype=np.uint8)
            j = tuple(e.PRESETS).index("long_changing")
            rewards[:, j, ..., :4] = -1
            rewards[:, j, ..., 4:] = 0.25
            marks[:, j, :, e.BODIES.index("quad"), 1, 0, :] = 1
            results = e.describe(rewards, marks)
            self.assertEqual(results["visits"], 7 * 96 * 7 * 2)
            for v in results["tests"].values():
                self.assertTrue(v["passed"])
                self.assertEqual(v["gain"], 0.25)
            row = results["scores"]["long_changing"]
            self.assertEqual(row["mean"], -0.375)
            self.assertEqual(row["failures"]["quad"]["events"], 96)
            self.assertEqual(row["failures"]["raw_drone"]["events"], 0)
            self.assertNotIn("arm", row["failures"])
            self.assertIn("Long Changing", e.results(results))

    def test_archive_rejects_relabelled_starts_and_mismatched_failures(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e, "ROOT", Path(d)):
            values = np.zeros((*e.DIMENSIONS, e.ROUNDS, 5))
            events = np.zeros((*e.DIMENSIONS, e.ROUNDS, e.FRAMES), np.uint8)
            fingerprints = np.ones((*e.DIMENSIONS, 32), np.uint8)
            meta = e.metadata(0, "fixture")
            archive.output(e.path(0), values=values, events=events, fingerprints=fingerprints, **meta)
            e.read(0, "fixture")
            with self.assertRaises(ValueError):
                e.read(0, "changed")
            e.path(0).rename(e.path(1))
            with self.assertRaises(ValueError):
                e.read(1, "fixture")
            events[0, 0, 0, 0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "counts"):
                e.check(values, events, fingerprints)
            values[0, 0, 0, 0, 0, 3] = 1
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                e.check(values, events, fingerprints)


if __name__ == "__main__":
    unittest.main()
