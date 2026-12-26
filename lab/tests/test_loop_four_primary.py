"""Small public-protocol fixtures with known matched effects. No training."""

import json
import unittest

import numpy as np

from lab.continual.loop import cold_scan, four_stats

try:
    from lab.continual.loop.four_primary import FITS, markdown, primary
except ModuleNotFoundError as e:
    if e.name != "lab.continual.loop.four_primary":
        raise
    from four_primary import FITS, markdown, primary  # Standalone cache copy.


def _panel(**seconds):
    names = list(seconds)
    meta = {
        "models": names,
        "weights": ["0" * 64] * len(names),
        "channels": [12, 38],
        "modes": ["own"],
        "metrics": list(cold_scan.METRICS),
        "seconds": 20,
        "batch": 96,
        "seed": 2534500,
        "pack": 1,
    }
    values = np.zeros((len(names), 2, 1, 96, len(cold_scan.METRICS)), np.float32)
    wiring = np.zeros((96, 2), bool)
    wiring[72:, 1] = True
    for i, times in enumerate(seconds.values()):
        for j, t in enumerate(times):
            # Zero delay sees t stable seconds, 40 ms delay sees none.
            values[i, j, 0, :72, :4] = [t / 32, 1000, 50 * t, 50 * t]
            values[i, j, 0, 72:, :4] = [-0.5, 250, 0, 0]
    return four_stats.flight_rows({"panel": np.array(json.dumps(meta)), "values": values, "wiring": wiring})


def _rows(fits=FITS):
    parent = _panel(parent=(1, 1))
    pair = _panel(rattle=(1, 6))
    fast = _panel(rattle=(0, 19))
    rows = []
    for fit in fits:
        launch = _panel(plain=(2, 1), rattle=(3 if fit < 1245 else 1, 2))
        for panel, lesson, flight, arm, planar in (
            ("launch", "plain", launch, 0, 0),
            ("launch", "rattle", launch, 0, 0),
            ("pair", "rattle", pair, 0.125, 0.25),
            ("fast", "rattle", fast, 0.625, 0.125),
        ):
            rows.append(
                {
                    "fit": fit,
                    "panel": panel,
                    "lesson": lesson,
                    "arm": arm,
                    "planar": planar,
                    "arm_parent": 0.75,
                    "planar_parent": 0.75,
                    "flight": flight,
                    "flight_parent": parent,
                }
            )
    return rows


class FourPrimary(unittest.TestCase):
    def test_matched_effects_and_disjoint_blocks(self):
        result = primary(list(reversed(_rows())))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        a = result["launch"]["metrics"]["12/all/stable_s"]
        self.assertEqual(a["initial"]["mean"], 0.75)
        self.assertEqual(a["next"]["mean"], -0.75)
        expected = four_stats.paired({i: 0.75 if i < 1245 else -0.75 for i in FITS})
        self.assertEqual({k: a["pooled"][k] for k in expected}, expected)
        self.assertEqual(result["launch"]["metrics"]["12/0ms/stable_s"]["initial"]["mean"], 1)
        self.assertEqual(result["launch"]["metrics"]["12/40ms/stable_s"]["initial"]["positive"], 0)
        pair = result["pair"]["metrics"]
        self.assertEqual(pair["38/all/stable_s"]["pooled"]["mean"], 3)
        self.assertEqual(pair["12/all/stable_s"]["initial"]["mean"], -1.5)
        fast = result["fast"]["metrics"]
        self.assertEqual(fast["control_mean"]["pooled"]["mean"], 0.1875)
        self.assertEqual(fast["arm"]["pooled"]["mean"], 0.5)
        self.assertEqual(fast["planar"]["pooled"]["mean"], -0.125)
        self.assertEqual(fast["38/all/sustained"]["pooled"]["mean"], 72)
        self.assertEqual(fast["12/all/stable_s"]["pooled"]["mean"], -0.75)
        self.assertEqual(fast["38/all/clear5"]["pooled"]["new"], 96)
        self.assertEqual(fast["38/all/clear"]["pooled"]["new"], 72)
        self.assertEqual(fast["38/all/reward"]["pooled"]["mean"], 0.75 * 13 / 32)
        self.assertEqual(result["parent"]["metrics"]["control_mean"]["pooled"]["mean"], -0.375)
        self.assertEqual(result["parent"]["metrics"]["38/all/streak_s"]["pooled"]["mean"], 13.5)

    def test_missing_jobs_are_explicit_and_never_renumbered(self):
        rows = _rows((1245, 1248))[1:4]  # 1245 has no launch/plain.
        for r in rows:
            del r["flight_parent"]
        result = primary(rows)
        self.assertEqual(result["launch"]["metrics"], {})
        self.assertIn(1245, result["missing"]["launch/plain"])
        self.assertEqual(result["missing"]["parent flight"], [1245])
        self.assertEqual(set(result["parent"]["metrics"]), {"control_mean", "arm", "planar"})
        block = result["pair"]["metrics"]["38/all/stable_s"]
        self.assertIsNone(block["initial"])
        self.assertEqual(block["next"]["by_fit"], {"1245": 3.0})
        self.assertIsNone(block["pooled"]["interval"])
        self.assertIn("No pairs", markdown([]))
        text = markdown(rows)
        self.assertIn("Flight fits — 1245", text)
        self.assertIn("parent flight — 1245", text)

    def test_partial_parent_coverage_and_repeated_controls(self):
        rows = _rows((1241, 1242))
        for r in rows[:4]:
            del r["flight_parent"]
        rows.append(dict(rows[0], panel="precision"))
        result = primary(rows)
        self.assertEqual(result["missing"]["parent flight"], [1241])
        parent = result["parent"]["metrics"]
        self.assertEqual(parent["arm"]["pooled"]["n"], 2)
        self.assertEqual(parent["38/all/stable_s"]["pooled"]["by_fit"], {"1242": 13.5})
        self.assertEqual(result["launch"]["metrics"]["12/all/stable_s"]["pooled"]["n"], 2)

    def test_reject_duplicate_and_unpaired_inputs(self):
        rows = _rows((1241,))
        for bad in (
            rows + rows[:1],
            [dict(rows[0], fit=1240)],
            [dict(rows[0], arm=float("nan"))],
            [rows[0], dict(rows[1], planar_parent=-1)],
            [dict(rows[0], flight=rows[0]["flight"][1:])],
            [dict(rows[0], flight=rows[0]["flight"] * 2)],
            [dict(rows[0], flight=rows[2]["flight"])],
            [dict(rows[0], flight_parent=None)],
            [dict(rows[0], flight_parent=rows[0]["flight"])],
            [dict(rows[0], flight=[dict(s, lives=3) for s in rows[0]["flight"]])],
            [dict(rows[0], flight=[dict(s, stable_s=0) if s["lag_ms"] is None else s for s in rows[0]["flight"]])],
        ):
            with self.assertRaises(ValueError):
                primary(bad)


if __name__ == "__main__":
    unittest.main()
