"""Audit hidden-event pairing, absolute rewards, replay gains and uncertainty."""

import json
import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from lab.continual.attention import recovery
from lab.continual.attention import recovery_results as results
from lab.continual.attention import recovery_study as study


class RecoveryResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())
        cls.summary = results.summarize(cls.raw)

    def test_exact_schedule_and_raw_averages(self):
        self.assertEqual(study.INITS, tuple(range(340, 346)))
        self.assertEqual([s for i in study.INITS for s in study.seeds(i)], list(range(82000, 82024)))
        with self.assertRaises(ValueError):
            study.seeds(346)
        self.assertEqual(len(self.raw["runs"]), 60)
        self.assertEqual(sum(len(r["rows"]) for r in self.raw["runs"]), 2880)
        self.assertEqual(results.report(self.raw), results.OUTPUT.read_text())
        for case, event in product(study.CASES, recovery.CHANGES):
            rows = [r for run in self.raw["runs"] if run["case"] == case for r in run["rows"] if r[2] == event]
            self.assertEqual(len(rows), 96)
            self.assertEqual({(r[0], r[1]) for r in rows}, set(product(range(82000, 82024), recovery.FAMILIES)))
            full = self.summary[case, event]
            for w, name in enumerate(("impact", "early", "next", "late", "fresh", "all")):
                ratings = np.array([r[-1][w] for r in rows]).reshape(6, 16, 3)
                for j, field in enumerate(("changed", "unchanged", "replay")):
                    np.testing.assert_allclose(full[name][field], ratings[:, :, j].mean(1), atol=1e-14, rtol=0)
                gains = (ratings[:, :, 0] - ratings[:, :, 2]).mean(1)
                np.testing.assert_allclose(full[name]["gain"], gains, atol=1e-14, rtol=0)
            for family, value in zip(recovery.FAMILIES, full["family_gain"], strict=True):
                independent = [r[-1][-1][0] - r[-1][-1][2] for r in rows if r[1] == family]
                self.assertAlmostEqual(value, np.mean(independent))

    def test_direction_of_the_effect_and_controls(self):
        for case, event in product(study.CASES, recovery.CHANGES):
            row = self.summary[case, event]
            np.testing.assert_array_equal(row["impact"]["gain"], 0)
            if case in study.CONTROLS:
                np.testing.assert_array_equal(row["offsets"], 160)
                for name in recovery.WINDOWS:
                    np.testing.assert_array_equal(row[name]["gain"], 0)
                continue
            self.assertTrue(np.all((row["offsets"] >= 1) & (row["offsets"] < 160)))
            sign = -1 if event == "delay" else 1
            for values in (row["all"]["gain"], row["fresh"]["gain"], row["family_gain"]):
                self.assertTrue(np.all(sign * values > 0))
            for control in study.CONTROLS:
                self.assertGreater(row["all"]["changed"].mean(), self.summary[control, event]["all"]["changed"].mean())
        for event in recovery.CHANGES:
            gap = self.summary["attention", event]["all"]["changed"] - self.summary["adaptive", event]["all"]["changed"]
            self.assertLess(results.interval(gap)[2], 0)
        for window, sign in (("next", 1), ("all", -1)):
            gap = self.summary["short", "goal"][window]["gain"] - self.summary["adaptive", "goal"][window]["gain"]
            self.assertGreater(gap.mean() * sign, 0)

    def test_resample_groups_together_and_validate_open_loop_scores(self):
        data = self.summary
        paired = data["attention", "delay"]["all"]["changed"] - data["random", "delay"]["all"]["changed"]
        exhaustive = np.array(list(product(paired, repeat=6))).mean(1)
        self.assertEqual(len(exhaustive), 46656)
        np.testing.assert_allclose(results.interval(paired), [paired.mean(), *np.percentile(exhaustive, [2.5, 97.5])])
        with self.assertRaises(ValueError):
            results.interval(np.repeat(paired, 16))
        # Verify the packed event columns and mean scores against an independent control run.
        one = next(r for r in self.raw["runs"] if r["case"] == "random" and r["init"] == 340)
        for packed, row in zip(one["rows"][:12], recovery.suite(None, 82000, control="random"), strict=True):
            self.assertEqual(packed[:-1], [row[key] for key in study.FIELDS])
            for scores, name in zip(packed[-1], recovery.WINDOWS, strict=True):
                np.testing.assert_allclose(scores, [row["windows"][name][k] for k in study.SCORES], atol=1e-13, rtol=0)

    def test_tampering_is_rejected(self):
        for fault in ("missing", "weight", "onset", "prefix", "first", "pre", "finite", "window", "replay", "control"):
            with self.subTest(fault=fault):
                raw = {**self.raw, "runs": list(self.raw["runs"])}
                case = "zero" if fault == "control" else "attention"
                i = next(i for i, record in enumerate(raw["runs"]) if record["case"] == case)
                run = raw["runs"][i] = deepcopy(raw["runs"][i])
                row = run["rows"][0]
                if fault == "missing":
                    run["rows"].pop()
                elif fault == "weight":
                    run["weights"] = "0" * 64
                elif fault == "onset":
                    row[3] += 1
                elif fault == "prefix":
                    row[5] = False
                elif fault == "first":
                    row[6] = 0
                elif fault == "pre":
                    row[7] = 1.5
                elif fault == "finite":
                    row[-1][0][0] = float("nan")
                elif fault == "window":
                    row[-1][-1][0] += 0.001
                elif fault == "replay":
                    row[6] = None
                elif fault == "control":
                    row[6] = 1
                with self.assertRaises(ValueError):
                    results.summarize(raw)
