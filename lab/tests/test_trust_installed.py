"""Cross-check the registered live presets without a training cache or a server."""

import copy
import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual.trust import archive
from lab.continual.trust import installed as study


class InstalledPresets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = archive.read_json(study.ARCHIVE)
        cls.rows = {(r["seed"], r["case"]): r for r in cls.data["runs"]}
        cls.groups, cls.changes = study.compare(cls.data)

    def test_exact_starts_and_files(self):
        starts = range(190000, 190096)
        files = ("candidate", "r10-original", "r10-relative-regret")
        self.assertEqual(list(self.rows), list(product(starts, files)))
        self.assertEqual(self.data["timings_ms"], {"trials": 0, "delayed": 40})
        self.assertEqual(len(self.data["bodies"]), 11)
        for seed in starts:
            menus = [self.rows[seed, k]["menus"] for k in files]
            self.assertEqual(menus[0], menus[1])
            self.assertEqual(menus[1], menus[2])
            self.assertEqual(len(menus[0]), 36)
            self.assertEqual(menus[0][:11], menus[0][11:22])
        altered = replace(study.MODELS["candidate"], sampling="uniform")
        with patch.dict(study.MODELS, {"candidate": altered}), self.assertRaisesRegex(ValueError, "planner"):
            study.check_files()
        # Both selectors open the same predictor file.
        prior = study.MODELS["r10-prior"]
        self.assertEqual(study.MODELS["r10-original"].path, prior.path)
        with patch.dict(study.MODELS, {"r10-original": prior}), self.assertRaisesRegex(ValueError, "planner"):
            study.check_files()

    def test_reject_incomplete_or_unpaired_runs(self):
        rows = self.data["runs"]
        for modified in (rows[1:], [rows[1], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                study.validate(study.manifest(modified))
        for path, value in (
            (("protocol",), "changed"),
            (("sha256",), study.HASHES["r10-original"]),
            (("delayed", 0, "proposals"), 4999),
            (("goals", 0, "reversal"), float("nan")),
            (("trials", 0, "crashes"), 1),
            (("menus", 11), "0" * 64),
            (("menus", -1), "0" * 64),
            (("actions",), []),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                first = record = copy.deepcopy(rows[0])
                for key in path[:-1]:
                    record = record[key]
                record[path[-1]] = value
                study.validate(study.manifest([first, *rows[1:]]))

    def test_equal_weight_within_start(self):
        for (seed, key), row in self.rows.items():
            i = seed - 190000
            metrics = self.groups[key]
            for timing, prefix in (("trials", ""), ("delayed", "delayed_")):
                outcomes = [r["mean"] for r in row[timing]]
                self.assertAlmostEqual(metrics[prefix + "all"][i, 0], np.mean(outcomes))
                self.assertAlmostEqual(metrics[prefix + "transfer"][i, 0], np.mean(outcomes[7:]))
                self.assertAlmostEqual(metrics["delayed" if prefix else "main"][i, 0], np.mean(outcomes[:7]))
                tanks = next(v for v in row[timing] if v["body"] == "tanks")
                self.assertEqual(metrics[prefix + "tanks_after"][i, 0], tanks["late"])
            self.assertAlmostEqual(metrics["reversal"][i, 0], np.mean([g["reversal"] for g in row["goals"]]))
            self.assertAlmostEqual(metrics["feedback"][i, 0], np.mean([g["ring"] - g["cross"] for g in row["goals"]]))
            self.assertAlmostEqual(metrics["moving_benefit"][i, 0], row["moving"]["score"] - row["moving"]["cross"])

    def test_bootstrap_uses_whole_starts_in_each_contrast(self):
        draws = np.random.default_rng(190101).integers(96, size=(20000, 96))
        for (a, b), changes in self.changes.items():
            for metric in ("main", "delayed", "reversal", "delayed_cartpole_failures"):
                point = changes[metric]
                per_start = (self.groups[a][metric] - self.groups[b][metric]).ravel()
                low, high = np.percentile(per_start[draws].mean(axis=1), [2.5, 97.5])
                self.assertEqual((point["n"], point["low"], point["high"]), (96, low, high))
                self.assertEqual(point["gain"], per_start.mean())
                self.assertEqual(point["ties"], (per_start == 0).sum())
                self.assertEqual(point["positive"], (per_start > 0).sum())

    def test_failure_totals_reward_fewer_events(self):
        for (a, b), changes in self.changes.items():
            for timing, prefix in (("trials", ""), ("delayed", "delayed_")):
                for body in ("cartpole", "raw_drone", "quad"):
                    counts = {
                        k: np.array(
                            [
                                t["crashes"]
                                for r in self.data["runs"]
                                if r["case"] == k
                                for t in r[timing]
                                if t["body"] == body
                            ]
                        )
                        for k in (a, b)
                    }
                    diff = counts[a] - counts[b]
                    effect = study.effect(changes[prefix + body + "_failures"], failures=True)
                    self.assertTrue(effect.startswith(f"{diff.sum():+d} ["))
                    self.assertTrue(effect.endswith(f"· {(diff < 0).sum()}/{(diff == 0).sum()}"))

    def test_replay_round_trip_and_menu_coverage(self):
        self.assertEqual(
            {(d, a, b) for _, _, d, a, b in study.REPLAYS}, {(d, a, b) for d in (0, 40) for a, b in study.PAIRS}
        )
        seed, body, delay, model, reference = study.REPLAYS[0]
        self.assertEqual(study.expected_menus(seed), self.rows[seed, model]["menus"])
        study.replay(self.rows, seed, body, delay, model, reference)

    def test_published_report_matches_records(self):
        study.check()
        for link in study.links():
            self.assertIn(link, study.NOTE.read_text())


if __name__ == "__main__":
    unittest.main()
