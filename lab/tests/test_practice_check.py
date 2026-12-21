"""The effects of additional practice must survive pairing and the predeclared safeguards."""

import json
import unittest

import numpy as np

from lab.continual import practice_check as study
from lab.continual import practice_results as results
from lab.continual.lifetime import STEPS
from lab.watch.experiment import TRANSFER, Experiment


class PracticeTests(unittest.TestCase):
    def test_decision_and_published_tables(self):
        data = results.load()
        self.assertEqual(results.report(data), (TRANSFER / "practice-results.md").read_text())
        self.assertEqual(
            data["decision"],
            {
                "main": False,
                "matched": True,
                "promote": False,
                "losses": [],
                "increased": ["raw_drone", "quad"],
            },
        )
        effect = data["comparisons"]["base"]
        self.assertEqual((effect["main"]["wins"], effect["main"]["positive"]), (372, 9))
        self.assertAlmostEqual(
            effect["switch_cost_late"]["gain"], effect["late"]["gain"] - effect["steady_late"]["gain"]
        )
        self.assertEqual(effect["switch_cost_late"]["n"], 288)
        differences = data["comparisons"]
        differences["base"]["main"]["positive"] = 10
        self.assertFalse(results.decision(differences, data["failures"])["promote"])
        data["failures"]["practice"] = data["failures"]["base"]
        self.assertTrue(results.decision(differences, data["failures"])["promote"])

    def test_corruption_and_incomplete_pairs(self):
        raw = json.loads(study.SOURCE.read_text())
        for bad in (
            {**raw, "runs": raw["runs"][1:]},
            {**raw, "rule": "greedy"},
            {**raw, "coefficients": []},
            {**raw, "runs": raw["runs"] + [raw["runs"][0]]},
        ):
            with self.assertRaises(ValueError):
                results.indexed(bad)
        run = raw["runs"][0]
        for field, key in [("trials", "body"), ("switches", "steady_late"), ("moving", "seed"), ("goals", "cross")]:
            old = run[field][0][key]
            run[field][0][key] = 999
            with self.assertRaises(ValueError):
                results.indexed(raw)
            run[field][0][key] = old
        with self.assertRaises(ValueError):
            study.seeds(399)

    def test_live_practice_models_and_cost_match_exactly(self):
        data = results.indexed(json.loads(study.SOURCE.read_text()))
        for model, ref, name in [
            ("practice", "base", "crane"),
            ("matched", "more_random", "tracker"),
            ("cautious", "neutral", "quad"),
        ]:
            run = Experiment(model=model, reference=ref, body=name, seed=50000)
            frames = [run.step() for _ in range(STEPS)]
            for key, case in (("model", model), ("reference", "random" if ref == "more_random" else ref)):
                expected = next(r for r in data[case, 400]["trials"] if r["body"] == name and r["seed"] == 50000)
                self.assertEqual(
                    [frames[-1][key][k] for k in ("mean", "early", "crashes")],
                    [expected[k] for k in ("mean", "early", "crashes")],
                )
            if model == "cautious":
                different = []
                for frame in frames:
                    decision = frame["model"]
                    self.assertEqual(np.argmax(decision["adjusted"]), decision["chosen"])
                    if decision["chosen"] != int(np.argmax(decision["scores"])):
                        different.append(frame)
                self.assertTrue(different)
                frame = different[0]
                audit = run.inspect(frame["number"])
                self.assertEqual(audit["outcomes"][frame["model"]["chosen"]][0], frame["model"]["reward"])
