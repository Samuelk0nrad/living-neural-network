"""Synthetic public development rows, with no trained models or archive dependencies."""

import json
import unittest

import numpy as np

from lab.continual.loop import cold_scan, four_stats
from lab.continual.loop import four_selection as selection
from lab.continual.loop.four_device import study_plan


def _rows(panel="launch", lesson="plain", fits=range(1241, 1245), *, stable=(1, 2), clear=4):
    return [
        {
            "fit": fit,
            "panel": panel,
            "lesson": lesson,
            "arm": 0.3,
            "planar": 0.1,
            "arm_parent": 0.35,
            "planar_parent": 0.15,
            "flight": [
                {
                    "name": lesson,
                    "channels": w,
                    "mode": "own",
                    "lag_ms": None,
                    "stable_s": s,
                    "lives": 96,
                    "clear": clear,
                }
                for w, s in zip((12, 38), stable)
            ],
        }
        for fit in fits
    ]


class FourSelection(unittest.TestCase):
    def test_preserve_preregistered_winner_and_report_sensitivity(self):
        rows = _rows("delayed") + _rows("pair") + _rows("launch", stable=(0, 0))
        result = selection.selection(rows)
        self.assertEqual(result["winner"], "delayed/plain")
        self.assertEqual(result["without_repeats"], ["pair/plain", "launch/plain"])
        self.assertIn("winner repeats pair/plain", selection.markdown(rows))

    def test_full_schedule_does_not_pool_repeats(self):
        rows = []
        for _, key, _, study in study_plan.assignments():
            panel, fit = key.rsplit("-", 1)
            for lesson in study["lessons"]:
                rows.extend(_rows(panel, lesson["name"], fits=[int(fit)]))
        result = selection.selection(rows)
        self.assertEqual(len(result["ranking"]), 152)
        self.assertEqual(result["ranking"], sorted(result["ranking"]))
        for candidate in result["candidates"].values():
            self.assertEqual(candidate["first"]["n"], 4)
            if candidate["second"]:
                self.assertEqual(candidate["second"]["n"], 4)
            if candidate["repeat_of"]:
                self.assertIn(candidate["repeat_of"], result["candidates"])
        self.assertIn("within the retention limit", selection.markdown(_rows(fits=range(1241, 1249))))

    def test_inventory_and_no_survivors(self):
        empty = selection.selection([])
        self.assertIsNone(empty["winner"])
        self.assertEqual(empty["ranking"], [])
        cs = empty["candidates"]
        self.assertEqual(len(cs), 152)
        self.assertEqual(sum(4 + 4 * bool(c["second"]) for c in cs.values()), 960)
        self.assertEqual(sum(4 + 4 * bool(c["second"]) for c in cs.values() if c["repeat_of"]), 84)
        self.assertEqual(cs["joint/plain"]["first"]["missing"], [1241, 1242, 1243, 1244])
        self.assertIsNone(cs["joint/plain"]["second"])
        rows = _rows(lesson="label") + _rows("fast", "rattle")
        rows[0]["arm"] = 0.29999
        rows[0]["planar"] = 0.9
        rows[-1]["planar"] = 0.09999
        rows[-1]["arm"] = 0.9
        cs = selection.selection(rows)["candidates"]
        self.assertEqual(cs["launch/label"]["first"]["failed_families"], ["arm"])
        self.assertEqual(cs["fast/rattle"]["first"]["failed_families"], ["planar"])
        self.assertIn("diagnostic only", selection.markdown(rows))

    def test_means_context_ties_and_order(self):
        # Min of width means is 3, while mean of per-fit minima is 0.
        rows = _rows(stable=(0, 6), clear=6)
        for row in rows[2:]:
            row["flight"][0]["stable_s"], row["flight"][1]["stable_s"] = 6, 0
        rows[0].update(arm_parent=0.6, arm=0.3)
        rows[1].update(arm_parent=0.2, arm=0.4)
        rows += _rows("fast", stable=(3, 3), clear=6)
        rows += _rows("pair", stable=(3, 5), clear=5)
        rows += _rows("joint", stable=(2, 10), clear=96)
        rows += _rows("brief", fits=(1241, 1242, 1244, 1245), stable=(8, 8))
        result = selection.selection(rows)
        self.assertEqual(result["ranking"], ["fast/plain", "launch/plain", "pair/plain", "joint/plain"])
        self.assertEqual(result["winner"], "fast/plain")
        b = result["candidates"]["launch/plain"]["first"]
        self.assertEqual((b["mean"]["arm"], b["min_stable_s"], b["positive"]["arm"]), (-0.05, 3, 1))
        self.assertEqual(b["by_fit"]["1241"]["arm"], -0.3)
        self.assertEqual(result["candidates"]["brief/plain"]["first"]["missing"], [1243])
        self.assertEqual(result, selection.selection(rows[::-1]))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_fixed_winner(self):
        rows = _rows(stable=(4, 5)) + _rows("pair")
        later = _rows(fits=range(1245, 1249), stable=(0, 0))
        later[0]["planar"] = -0.1
        rows.extend(later + _rows("pair", fits=range(1245, 1249), stable=(19, 19), clear=96))
        result = selection.selection(rows)
        self.assertEqual(result["winner"], "launch/plain")
        b = result["candidates"]["launch/plain"]["second"]
        self.assertEqual(b["failed_families"], ["planar"])
        self.assertEqual(b["interval"]["arm"], [-0.05, -0.05])
        self.assertIn("exceeded the retention limit", selection.markdown(rows))
        text = selection.markdown(_rows() + later[:1])
        self.assertIn("missing fits 1246, 1247, 1248", text)
        self.assertIn("interval unavailable", text)
        self.assertIn("no scheduled second block", selection.markdown(_rows("joint")))

    def test_pooled_own_only_with_unmodified_flight_rows(self):
        meta = {
            "models": ["label", "plain"],
            "weights": ["0" * 64, "1" * 64],
            "channels": [12, 38],
            "modes": ["own", "tied"],
            "metrics": list(cold_scan.METRICS),
            "seconds": 20,
            "batch": 96,
            "seed": 2534500,
            "pack": 1,
        }
        values = np.zeros((2, 2, 2, 96, len(cold_scan.METRICS)), np.float32)
        values[..., 1:4] = [1000, 950, 950]
        values[1, :, 0, :24, 1:4] = [150, 100, 100]
        wiring = np.zeros((96, 2), bool)
        wiring[:24, 1] = True
        flight = four_stats.flight_rows({"panel": np.array(json.dumps(meta)), "wiring": wiring, "values": values})
        rows = [dict(row, flight=flight) for row in _rows()]
        b = selection.selection(rows)["candidates"]["launch/plain"]["first"]
        self.assertEqual(b["n"], 4)
        self.assertEqual(b["mean"]["clear_38"], 0.75)
        self.assertEqual(b["min_stable_s"], 14.75)

    def test_invalid_input(self):
        row = _rows()[0]
        for patch in (
            {"fit": True},
            {"lesson": "unknown"},
            {"panel": "joint", "fit": 1245},
            {"arm": np.nan},
            {"planar_parent": np.inf},
            {"arm_parent": True},
            {"flight": []},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                selection.selection([row | patch])
        for patch in ({"lives": 4}, {"stable_s": -1}, {"stable_s": np.nan}, {"clear": 97}, {"clear": True}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                selection.selection([dict(row, flight=[row["flight"][0] | patch, row["flight"][1]])])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            selection.selection([row, row])
        with self.assertRaisesRegex(ValueError, "one pooled"):
            selection.selection([dict(row, flight=row["flight"] * 2)])


if __name__ == "__main__":
    unittest.main()
