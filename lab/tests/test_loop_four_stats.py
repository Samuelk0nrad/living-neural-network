"""Verify the public four-device analyses on small synthetic flight panels."""

import json
import unittest

import numpy as np

from lab.continual.loop import cold_scan, four_stats


def _panel():
    meta = {
        "models": ["student", "parent"],
        "weights": ["0" * 64, "1" * 64],
        "channels": [12, 38],
        "modes": ["own", "tied"],
        "metrics": list(cold_scan.METRICS),
        "seconds": 20,
        "batch": 3,
        "seed": 0,
        "pack": 1,
    }
    values = np.zeros((2, 2, 2, 3, len(cold_scan.METRICS)), np.float32)
    values[0, 0, 0] = [
        [-1, 150, 100, 100, 10, 4, 5, 1],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0.5, 1000, 950, 950, 20, 2, 10, 2],
    ]
    values[1, 1, 1, 1, 0] = 0.75
    return {
        "panel": np.array(json.dumps(meta)),
        "values": values,
        "wiring": np.array([[False, True], [True, False], [True, True]]),
    }


class FourStats(unittest.TestCase):
    def test_all_rows_match_original_and_subsets_use_the_lag_column(self):
        data = _panel()
        original = list(cold_scan.summary(data))
        rows = four_stats.flight_rows(data)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertEqual(rows[:8], [{**r, "lag_ms": None} for r in original])
        self.assertEqual([(r["lag_ms"], r["lives"]) for r in rows[8:]], [(0, 1)] * 8 + [(40, 2)] * 8)
        self.assertEqual(rows[15]["reward"], 0.75)
        self.assertIsNone(rows[8]["differential"])
        delayed = rows[16]
        self.assertEqual(delayed["reward"], -0.25)
        self.assertEqual(delayed["stable_s"], 10.5)
        self.assertEqual(delayed["sustained"], 1)
        self.assertEqual(delayed["clear2"], 2)
        self.assertEqual(delayed["differential"], 6 / 30)
        self.assertEqual(delayed["early"], 3 / 15)
        self.assertEqual(list(cold_scan.summary(data)), original)

    def test_missing_lag_and_invalid_launch(self):
        data = _panel()
        for lag in (0, 40):
            data["wiring"][:, 1] = bool(lag)
            rows = four_stats.flight_rows(data)
            self.assertEqual(rows[8:], [{**r, "lag_ms": lag} for r in rows[:8]])
        data["values"][0, 0, 0, 1, 2] = 1  # Stability after first contact is impossible.
        with self.assertRaises(ValueError):
            four_stats.flight_rows(data)

    def test_bootstrap_orders_parent_ids_and_counts_strict_gains(self):
        deltas = [103, -1234, 707, 503, -221, 1000, 0, 317]
        fits = {1241 + i: np.float32(deltas[i] / 1024) for i in reversed(range(8))}
        result = four_stats.paired(fits)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual((result["n"], result["positive"]), (8, 5))
        self.assertEqual(list(result["by_fit"]), [str(i) for i in range(1241, 1249)])
        self.assertEqual(list(result["by_fit"].values()), [d / 1024 for d in deltas])
        self.assertEqual(result["mean"], 1175 / 8192)
        self.assertEqual(result["interval"], [-2614 / 8192, 4427 / 8192])
        self.assertEqual(four_stats.paired(dict(sorted(fits.items()))), result)

    def test_single_or_malformed_pairs(self):
        self.assertIsNone(four_stats.paired({1241: 0.0})["interval"])
        for invalid in ({}, [0.1], {"1241": 1}, {True: 0}, {-1: 0}, {1: True}, {1: "2"}, {1: np.nan}, {1: np.inf}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                four_stats.paired(invalid)


if __name__ == "__main__":
    unittest.main()
