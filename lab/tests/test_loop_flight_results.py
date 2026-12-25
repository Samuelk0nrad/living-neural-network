"""Synthetic event clocks and individual skill checks for the extra flight diagnostics."""

from unittest import TestCase

import numpy as np

from lab.continual.loop import (
    archive,
    coverage,
    coverage_eval,
    coverage_results,
    flight,
)
from lab.continual.loop import flight_results as results


class FlightOutcomes(TestCase):
    def test_pool_exposure_and_condition_distance(self):
        rows = np.array([[0, 2, 1.0, 900, 898, 898], [0, 0, 20.0, 1000, 1000, 0]], float)
        merged = results.aggregate(rows)
        self.assertAlmostEqual(merged["rate"], 6000 / 1900)
        self.assertAlmostEqual(merged["distance"], 898 / 1898)
        self.assertEqual(merged["air"], 38.0)
        self.assertEqual(merged["scored"], 37.96)
        self.assertEqual(merged["free"], 1)
        self.assertAlmostEqual(merged["first"], 10.5)
        rows[1, 3] = 999
        with self.assertRaises(ValueError):
            results.aggregate(rows)

    def test_one_lost_body_or_one_bad_delay_cannot_hide(self):
        n = len(coverage.FITS)
        data = np.zeros((n, *flight.SHAPE))
        data[..., 2] = flight.WINDOWS
        data[..., 3] = data[..., 4] = flight.TICKS
        data[:, flight.CASES.index("fresh"), 0, :, 0, :] = [-0.2, 1, 1, 950, 949, 949]
        signs = np.zeros((n, 8), bool)
        signs[:, :3] = True
        native = {k: np.zeros((n, *v)) for k, v in coverage_eval.shapes().items()}
        lag = coverage_eval.CASES.index("lag")
        q = archive.BODIES.index("quad")
        tray = archive.BODIES.index("tray")
        native["values"][:, lag, q, 1, :, 0] = 0.1
        native["values"][:, lag, tray, 1, :, 0] = -0.2
        tests = coverage_results.summarize(native)["tests"]
        r = results.summarize(data, signs, native, tests)
        self.assertFalse(r["retained"])
        self.assertFalse(r["quad"]["lag"]["passes"])
        self.assertEqual(r["rows"]["fresh"]["20_0"]["opposite"]["visits"], 60)
        self.assertEqual(r["rows"]["fresh"]["20_0"]["same"]["visits"], 36)
        self.assertEqual(r["test"]["positive"], 12)
        self.assertAlmostEqual(r["test"]["gain"], 3000 / 950)
        self.assertIn("Crashes / air min", results.results(r))
        self.assertTrue(r["sensitivity"]["airborne"]["passed"])
        native["values"][:, lag, q, 0, :, 0] = 0.1
        native["values"][:, lag, tray, 1, :, 0] = -0.04
        self.assertTrue(results.transfer(native)["retained"])
        self.assertTrue(results.transfer(native)["quad"]["lag"]["passes"])
        native["zero"][:, coverage_eval.ANCHORS["zero"].index("quad"), 1, :, 0] = 0.2
        self.assertFalse(results.transfer(native)["quad"]["lag"]["passes"])
