"""Small independent checks on public starts, with no training or GPU imports."""

import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lab.continual.loop import arm_probe, streaming
from lab.continual.loop import local_visits as score
from lab.worlds.drone import DOWN_TICKS

HERE = Path(__file__).resolve().parents[2]
PLAN = {
    "seeds": [5010500, 5010501],
    "seconds": 8,
    "entries": [
        {
            "case": "longer-1240-online",
            "file": "research/round-12/capacity/models/longer-1240-online.npz",
            "digest": "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345",
        }
    ],
}
PLAN["entries"][0]["file"] = str(HERE / PLAN["entries"][0]["file"])
ENTRY = PLAN["entries"][0]
SEEDS = PLAN["seeds"]
ZERO = {"case": "zero", "file": "zero", "digest": None}


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, fit = score._load(ENTRY)
        assert fit == 1240
        data = score.measure(PLAN)
        cls.rows = data["trials"][ENTRY["case"]]["rows"]

    def test_native(self):
        # Independent public driver without private forecasts, including delayed drone recovery.
        length = PLAN["seconds"] * 25 // 2
        schedule = np.full((length, len(SEEDS)), 2)
        for name in score.BODIES[:6]:
            for delay in score.DELAYS:
                native, _ = streaming.rollout(self.net, name, SEEDS, delay, schedule=schedule, length=length)
                rows = [r for r in self.rows if r["body"] == name and r["delay_ms"] == delay and r["mode"] == "steady"]
                self.assertEqual([r["seed"] for r in rows], SEEDS)
                np.testing.assert_allclose([r["reward"] for r in rows], native[:, 0], rtol=0, atol=1e-14)
                np.testing.assert_allclose([r["post"] for r in rows], native[:, 2], rtol=0, atol=1e-14)
                if name == "raw_drone":
                    np.testing.assert_array_equal([r["contacts"] for r in rows], native[:, 3])
                    for r in rows:
                        stop = 4 * length
                        self.assertEqual(
                            r["risk_ticks"], stop - sum(min(DOWN_TICKS, stop - t) for t in r["contact_ticks"])
                        )
                        self.assertEqual(r["first_s"], (r["contact_ticks"] or [stop])[0] / 50)
                else:
                    self.assertTrue(all("contacts" not in r for r in rows))

    def test_arm_probe(self):
        targets = np.stack([arm_probe.goal(s) for s in SEEDS])
        for n in (2, 4):
            for delay in score.DELAYS:
                native = arm_probe.visit(self.net, n, delay, SEEDS, targets, "full")["full"]
                rows = [r for r in self.rows if r["body"] == f"arm{n}" and r["delay_ms"] == delay]
                fields = ("reward", "last_mean_m", "last_max_m", "power")
                np.testing.assert_allclose([[r[k] for k in fields] for r in rows], native, rtol=0, atol=1e-14)

    def test_wiring(self):
        # Compare forked copies against independent starts. A queued command survives the change.
        for mode in score.CHANGES:
            base = score.Visit(self.net, "tracker", SEEDS, 40, 50, 1).run(25)
            switched = base.fork().run(26, mode)
            base.run(26)
            np.testing.assert_array_equal(switched.reward[:26], base.reward[:26])
            self.assertFalse(np.array_equal(switched.pending, base.pending))
            other = score.Visit(self.net, "tracker", SEEDS, 40, 50, 1).run(25).run(50, mode)
            self.assertEqual(list(switched.run(50, mode).rows(mode, 25)), list(other.rows(mode, 25)))
            sparse = score.Visit(self.net, "tracker", SEEDS, 40, 50, 3).run(26)
            np.testing.assert_array_equal(base.driver.agent.h, sparse.driver.agent.h)

    def test_collection(self):
        plan = dict(PLAN, entries=[ZERO, ENTRY], seconds=1, bodies=["rover"], changes=["swap"], stride=3)
        with TemporaryDirectory() as folder:
            out = Path(folder) / "batch.gz"
            data = score.evaluate(plan, out)
            self.assertEqual(score.evaluate(plan, out, replay=True), data)
            self.assertEqual(score.evaluate(plan, out, replay=True, jobs=2), data)
            learned, zero = (data["trials"][case]["rows"] for case in (ENTRY["case"], "zero"))
            self.assertEqual(len(learned), 8)
            for row, control in zip(learned, zero, strict=True):
                for key in ("seed", "mode", "ports", "body", "delay_ms"):
                    self.assertEqual(row[key], control[key])
                self.assertEqual(control["power"], 0)
                self.assertNotIn("forecast", control)
                f = row["forecast"]
                self.assertEqual(f["skill"], 1 - f["error_ss"] / f["actual_ss"])
            with self.assertRaises(ValueError):
                score.evaluate(plan, out)
            out.write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "Different public replay"):
                score.evaluate(plan, out, replay=True)

    def test_invalid(self):
        for bad in (
            {"entries": [ENTRY, ENTRY]},
            {"entries": [dict(ENTRY, digest="0" * 64)]},
            {"seeds": [SEEDS[0]] * 2},
            {"bodies": ["unknown"]},
            {"stride": 0},
            {"changes": ["unknown"]},
            {"batch": True},
            {"strides": 3},
        ):
            with self.assertRaises(ValueError):
                score.measure(PLAN | bad)


if __name__ == "__main__":
    unittest.main()
