"""Paired mechanisms, previous skills and registered controls, using constructed arrays."""

from unittest import TestCase

import numpy as np

from lab.continual.loop import archive, flight
from lab.continual.loop import coverage_eval as trials
from lab.continual.loop import refinement_results as r


def sample():
    plan = trials.REFINEMENT
    cases = plan.cases
    native = {k: np.zeros((12, *shape), np.float64) for k, shape in trials.shapes(plan=plan).items()}
    air = np.zeros((12, *flight.shapes(plan=plan)["values"]), np.float64)
    air[..., 3:5] = np.array([1000, 3000])[None, :, None]
    air[..., 2] = [20, 60]
    transfer = {"standard": {"records": {k: {"blocks": [0.05] * 12} for k in plan.learned}}}
    return native, air, transfer, cases.index


class MechanicsResults(TestCase):
    def summarize(self, data, air, transfer):
        baseline = data["values"][:, :, :7, 0, :, 0].swapaxes(2, 3)
        data["lag"][:, :, :, 1, :, 0] = baseline
        return r.summarize(data, air, transfer)

    def test_registered_comparisons_keep_other_bodies_separate(self):
        data, air, transfer, i = sample()
        pos = archive.BODIES.index
        take = data["values"]
        take[:, i("lag"), pos("raw_drone"), 0, :, 0] = 0.6
        take[:, i("lag"), pos("crane"), :, :, 0] = 0.8
        take[:, i("lag"), pos("rover"), :, :, 0] = 0.7
        take[:, i("swing"), pos("raw_drone"), 1, :, 0] = 0.7
        take[:, i("gentle"), pos("raw_drone"), :, :, 0] = 0.2
        take[:, i("extended"), pos("raw_drone"), :, :, 0] = 0.6
        take[:, i("preserve"), pos("cartpole"), :, :, 0] = 0.1
        take[:, i("varied"), pos("quad"), :, :, 0] = 0.4
        transfer["standard"]["records"]["varied"]["blocks"] = [0.1] * 12
        data["reversal"][:, i("twin"), :, :, 0, 2] = 0.34
        data["reversal"][:, i("twin"), :, :, 1, 2] = -0.41
        result = self.summarize(data, air, transfer)
        self.assertEqual(len(result["tests"]), 8)
        expected = {
            "tilt": 0.3,
            "swing": 0.35,
            "coupled": 0.4,
            "gentle": -0.15,
            "duration": 0.4,
            "retention": 0.01,
            "variety": 0.03,
            "outside": 0.05,
        }
        for k, v in expected.items():
            entry = result["tests"][k]
            self.assertAlmostEqual(entry["gain"], v)
            self.assertEqual(entry["positive"], 12 if v > 0 else 0)
            self.assertEqual(entry["passed"], v > 0)
        self.assertAlmostEqual(result["goals"]["twin"]["actual"], 0.34)
        self.assertAlmostEqual(result["goals"]["twin"]["previous"], -0.41)
        self.assertTrue(all("zero" in values for values in result["panels"].values()))
        self.assertEqual(result["flight"]["twin"]["40_60"]["air"], 96 * 60)
        text = r.results(result)
        self.assertIn("0.3000", text)
        self.assertIn("Outside", text)

    def test_individual_vetoes_cannot_be_outweighed_by_an_average(self):
        data, air, transfer, i = sample()
        row = data["values"][:, i("preserve")]
        row[..., 0] = 0.6
        row[:, archive.BODIES.index("tray"), :, :, 0] = -0.06
        data["zero"][:, trials.ANCHORS["zero"].index("quad"), 1, :, 0] = 0.65
        result = self.summarize(data, air, transfer)
        self.assertGreater(result["means"]["preserve"]["old"], 0.5)
        checks = result["protections"]["preserve"]
        self.assertFalse(checks["retained"])
        self.assertFalse(checks["quad_pass"])
        self.assertGreater(checks["quad"]["parent_40"]["low"], 0)
        self.assertLess(checks["quad"]["zero_40"]["high"], 0)
        self.assertEqual(len(checks["old"]), 10)
        self.assertNotIn("raw_drone", checks["old"])

    def test_reject_incomplete_panels_and_leaked_nan(self):
        data, air, transfer, _ = sample()
        with self.assertRaises(ValueError):
            r.summarize(data, air[:-1], transfer)
        data["values"][0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            r.summarize(data, air, transfer)
        data["values"].fill(0)
        transfer["standard"]["records"]["preserve"]["blocks"].pop()
        with self.assertRaises(ValueError):
            r.summarize(data, air, transfer)
