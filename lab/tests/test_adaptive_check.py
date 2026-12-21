"""Preserve start-level pairing, the fixed controller choice and both adoption rules."""

import copy
import json
import unittest

import numpy as np

from lab.continual import adaptive_check as study
from lab.continual import adaptive_results as results
from lab.continual import file_results, file_trials, screen
from lab.watch.experiment import Experiment, menu


class AdaptiveCheck(unittest.TestCase):
    def test_decision_requires_both_references(self):
        base = {name: {"high": 0.1} for name in (*study.BODIES, *file_results.GOALS)}
        base["feedback"]["low"] = 0.03
        base.update(
            {
                key: {"low": 0.01, "gain": 0.01, "omissions": dict.fromkeys(screen.BODIES, 0.01)}
                for key in ("main", "delayed")
            }
        )
        fails = {k: {"trials": [1, 2, 3]} for k in study.CASES}
        self.assertTrue(results.decision({"candidate": base, "selected": base}, fails)["promote"])
        for case, key, field, value in (
            ("candidate", "main", "low", 0),
            ("candidate", "wheel", "high", -0.051),
            ("selected", "ring", "high", -0.051),
            ("selected", "moving_benefit", "high", -0.051),
            ("selected", "feedback", "low", 0),
            ("selected", "delayed", "gain", -0.02),
            ("selected", "main", "gain", -0.02),
        ):
            data = {k: copy.deepcopy(base) for k in ("candidate", "selected")}
            data[case][key][field] = value
            self.assertFalse(results.decision(data, fails)["promote"])
        fails["adaptive"]["trials"][1] += 1
        self.assertFalse(results.decision({"candidate": base, "selected": base}, fails)["promote"])

    def test_fresh_comparison_uses_one_block_per_start(self):
        self.assertEqual(study.SEEDS, tuple(range(66000, 66096)))
        self.assertTrue(set(study.SEEDS).isdisjoint(file_trials.DEVELOPMENT + file_trials.FRESH))
        raw = json.loads(study.SOURCE.read_text())
        summary = results.summarize(raw)
        self.assertEqual(results.report(summary), results.OUTPUT.read_text())
        self.assertEqual(len(raw["runs"]), 288)
        draws = np.random.default_rng(618).integers(96, size=(20_000, 96))

        def benefit(case):
            return np.array([[g["ring"] - g["cross"] for g in r["goals"]] for r in raw["runs"] if r["case"] == case])

        for case in ("candidate", "selected"):
            changes = benefit("adaptive") - benefit(case)
            measured = summary["comparisons"][case]["feedback"]
            self.assertAlmostEqual(measured["gain"], changes.mean())
            self.assertAlmostEqual(measured["low"], np.quantile(changes.mean(axis=1)[draws].mean(axis=1), 0.025))
            self.assertEqual(measured["wins"], int((changes > 0).sum()))

    def test_failure_interval_resamples_the_paired_count_not_individual_events(self):
        raw = json.loads(study.SOURCE.read_text())
        draws = np.array([np.arange(96), np.zeros(96, dtype=int), np.full(96, 95)])
        intervals = results.failure_intervals(raw["runs"], draws)
        for body, observed in intervals.items():
            counts = {
                k: [t["crashes"] for r in raw["runs"] if r["case"] == k for t in r["trials"] if t["body"] == body]
                for k in ("adaptive", "candidate")
            }
            changes = [a - b for a, b in zip(counts["adaptive"], counts["candidate"], strict=True)]
            self.assertEqual(observed["change"], sum(changes))
            fixed = [sum(changes), changes[0] * 96, changes[-1] * 96]
            self.assertAlmostEqual(observed["low"], np.quantile(fixed, 0.025))
            self.assertAlmostEqual(observed["high"], np.quantile(fixed, 0.975))

    def test_decisions_expose_the_actual_blend_and_match_both_controls(self):
        raw = json.loads(study.SOURCE.read_text())
        model = menu()["models"]["adaptive"]
        self.assertEqual(model["rewardHistory"], study.CHOSEN)
        for body, delay, other in (("rover", 0, "candidate"), ("arm", 40, "selected")):
            self.assertIn(other, model["frozen"])
            experiment = Experiment(model="adaptive", body=body, seed=study.SEEDS[0], delay=delay, reference=other)
            weights = []
            for _ in range(250):
                actual = experiment.step()
                weights.append(actual["model"]["longFraction"])
                self.assertNotIn("longFraction", actual["reference"])
            self.assertEqual(weights[:11], [None] * 11)
            self.assertTrue(all(0 <= w <= 1 for w in weights[11:]))
            self.assertTrue(any(0 < w < 1 for w in weights[11:]))
            for field, case in (("model", "adaptive"), ("reference", other)):
                row = next(r for r in raw["runs"] if r["case"] == case and r["seed"] == study.SEEDS[0])
                expected = next(t for t in row["delayed" if delay else "trials"] if t["body"] == body)
                for k in ("mean", "late", "early", "crashes"):
                    self.assertAlmostEqual(actual[field][k], expected[k], places=14)

    def test_mixed_files_starts_or_histories_are_rejected(self):
        for seed, case in ((62000, "adaptive"), (66000, "bad")):
            with self.assertRaises(ValueError):
                study.measure(seed, case)
        raw = json.loads(study.SOURCE.read_text())
        for change in (
            lambda x: x["runs"][0].update(init=460),
            lambda x: x["cases"].update(adaptive=[341, "fixed8"]),
            lambda x: x["runs"][1].update(seed=66001),
            lambda x: x["runs"][2].update(sha256=x["runs"][0]["sha256"]),
            lambda x: x["runs"][1]["delayed"][2].update(proposals=4999),
        ):
            data = copy.deepcopy(raw)
            change(data)
            with self.assertRaises(ValueError):
                results.summarize(data)
