"""Verify the comparison from individual observations and exercise the gates."""

import json
import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from lab.continual import screen, selection
from lab.continual import transfer_check as study
from lab.continual import transfer_results as stats


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(stats.SOURCE.read_text())
        cls.records = stats.indexed(cls.raw)
        cls.summary = stats.summarize(cls.raw)

    def test_paired_primary_uses_only_original_bodies(self):
        actual = self.summary["comparisons"]["centered"]["main"]
        gains = []
        for i in study.INITS:

            def visits(key, i=i):
                return {
                    (r["body"], r["seed"]): r["mean"]
                    for r in self.records[key, i]["trials"]
                    if r["body"] in screen.BODIES
                }

            a, b = visits("transfer"), visits("centered")
            self.assertEqual(set(a), set(product(screen.BODIES, study.seeds(i))))
            gains.append([x - b[key] for key, x in a.items()])
            self.assertAlmostEqual(actual["by_init"][str(i)], np.mean(gains[-1]))
        self.assertAlmostEqual(actual["gain"], np.mean(gains))
        self.assertEqual(actual["wins"], np.count_nonzero(np.array(gains) > 0))
        self.assertEqual((actual["n"], actual["wins"], actual["positive"]), (672, 555, 12))
        self.assertEqual(self.summary["comparisons"]["centered"]["tray"]["n"], 96)
        self.assertEqual(self.summary["comparisons"]["centered"]["feedback"]["n"], 384)
        self.assertTrue(self.summary["decision"]["promote"])
        self.assertTrue(self.summary["decision"]["new_mechanism"])
        self.assertEqual(stats.report(self.summary), (stats.FOLDER / "results.md").read_text())

    def test_thresholds_are_strict_and_every_failure_count_matters(self):
        diffs = deepcopy(self.summary["comparisons"]["centered"])
        failures = deepcopy(self.summary["failures"])
        for n in (10, 9):
            diffs["main"]["positive"] = n
            self.assertEqual(stats.decision(diffs, failures)["promote"], n == 10)
        diffs["main"]["positive"] = 12
        for key in (*study.BODIES, "feedback", "ring", "reversal"):
            before = diffs[key]
            diffs[key] = {"gain": -0.01, "negative": 10, "positive": 2}
            self.assertEqual(stats.decision(diffs, failures)["losses"], [key])
            self.assertFalse(stats.decision(diffs, failures)["promote"])
            diffs[key] = before
        for name in study.FAILURES:
            failures["transfer"][name] = failures["centered"][name] + 1
            self.assertFalse(stats.decision(diffs, failures)["promote"])
            failures["transfer"][name] -= 1
            self.assertTrue(stats.decision(diffs, failures)["promote"])

    def test_rejects_misaligned_or_corrupt_observations(self):
        first = self.raw["runs"][0]

        def changed(**kw):
            return {**self.raw, "runs": [{**first, **kw}, *self.raw["runs"][1:]]}

        for bad in (
            {**self.raw, "runs": self.raw["runs"][:-1]},
            {**self.raw, "runs": [first, *self.raw["runs"]]},
            changed(variant="original"),
            changed(updates=10),
            changed(parameters=0),
            changed(goals=first["goals"][::-1]),
            *(
                changed(trials=[{**first["trials"][0], **kw}, *first["trials"][1:]])
                for kw in ({"seed": -1}, {"mean": float("nan")}, {"late": 2.0}, {"crashes": 1})
            ),
        ):
            with self.assertRaises(ValueError):
                stats.indexed(bad)
        with self.assertRaises(ValueError):
            study.seeds(selection.INITS[0])

    def test_search_did_not_use_confirmation_trials(self):
        count = 0
        for filename, recipes in (
            ("selection", selection.CASES),
            ("extra", selection.EXTRA),
            ("mix", selection.MIX),
            ("penalties", selection.PENALTIES),
        ):
            rows = json.loads((stats.FOLDER / f"data/{filename}.json").read_text())["runs"]
            expected = {(i, k, v) for i in selection.INITS for k, variants in recipes.items() for v in variants}
            self.assertEqual({(r["init"], r["source"], r["variant"]) for r in rows}, expected)
            self.assertEqual(len(rows), len(expected))
            count += len(rows) // len(selection.INITS)
            for row in rows:
                self.assertEqual({t["body"] for t in row["trials"]}, set(screen.BODIES))
                self.assertTrue(all(44000 <= p["seed"] < 44024 for p in row["trials"] + row["goals"]))
        self.assertEqual(count, 63)
