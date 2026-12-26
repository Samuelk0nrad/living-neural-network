"""Public CPU checks. Run from the repository root with PYTHONPATH=."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lab.continual.loop import extra_visits as clutter
from lab.continual.loop import local_visits as visits

SEEDS = [5010700, 5010701]
CASE = "long_run-1241"
ENTRY = {
    "case": CASE,
    "file": str(Path(__file__).resolve().parents[2] / "research/round-12/flight-budget/models/long_run-1241.npz"),
    "digest": "d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012",
}
PLAN = {"entries": [ENTRY], "seeds": SEEDS, "seconds": 1, "stride": 3}


class ReadingTests(unittest.TestCase):
    def test_native_and_pairing(self):
        rows = clutter.measure(PLAN)["trials"][CASE]["rows"]
        base = visits.measure(dict(PLAN, bodies=list(clutter.BODIES), switch=[], changes=[]))
        expected = base["trials"][CASE]["rows"]
        original = [row for row in rows if row["condition"] == "original"]
        self.assertEqual(len(original), len(expected))
        for row, native in zip(original, expected, strict=True):
            self.assertEqual(row, dict(native, condition="original", reward_delta=0.0))
            paired = [r for r in rows if all(r[k] == row[k] for k in ("body", "seed", "delay_ms"))]
            rays = clutter.RAYS if row["body"] == "raw_drone" else ()
            self.assertEqual([r["condition"] for r in paired], ["original", *clutter.COMMON, *rays])
            for r in paired:
                self.assertEqual(r["reward_delta"], r["reward"] - row["reward"])
        if __name__ == "__main__":
            self.assertNotIn("torch", sys.modules)

    def test_subset_and_replay(self):
        plan = dict(PLAN, bodies=["tracker"], conditions=["echo2", "sine1"], batch=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "smoke.gz"
            proof = clutter.evaluate(plan, path)
            self.assertEqual(len(proof["trials"][CASE]["rows"]), 12)
            self.assertEqual(clutter.evaluate(plan, path, replay=True), proof)
            with self.assertRaises(ValueError):
                clutter.evaluate(plan, path)
            with self.assertRaisesRegex(ValueError, "Different public replay"):
                clutter.evaluate(dict(plan, conditions=[]), path, replay=True)

    def test_zero_commands_preserve_world(self):
        for name in clutter.BODIES:
            base = visits.Visit(None, name, SEEDS, 40, 50, 1).run(50)
            for condition in clutter.COMMON + (clutter.RAYS if name == "raw_drone" else ()):
                v = clutter.Visit(None, name, SEEDS, 40, 50, 1, condition=condition).run(50)
                self.assertEqual(v.x.shape[1], base.x.shape[1] + v.count)
                np.testing.assert_array_equal(v.x[:, : base.x.shape[1]], base.x)
                np.testing.assert_array_equal(v.reward, base.reward)
                np.testing.assert_array_equal(v.distance, base.distance)
                self.assertEqual(list(v.rows("steady", 25)), list(base.rows("steady", 25)))

    def test_timing_and_nested_draws(self):
        one = clutter.Visit(None, "polar", SEEDS, 0, 25, 1, condition="sine1")
        eight = clutter.Visit(None, "polar", SEEDS, 0, 25, 1, condition="sine8")
        still = clutter.Visit(None, "polar", SEEDS, 0, 25, 1, condition="constant8")
        initial = still.x[:, -8:].copy()
        self.assertTrue(((0.1 <= eight.omega / (2 * np.pi)) & (eight.omega / (2 * np.pi) <= 1)).all())
        for step in (0, 1, 12, 25):
            x = eight.run(step).x[:, -8:]
            np.testing.assert_array_equal(one.run(step).x[:, -1], x[:, 0])
            np.testing.assert_allclose(x, eight.sign * 0.7 * np.sin(eight.phase + eight.omega * step / 25))
            np.testing.assert_array_equal(still.run(step).x[:, -8:], initial)
        alone = clutter.Visit(None, "polar", SEEDS[1:], 40, 25, 1, condition="sine8").run(25)
        np.testing.assert_array_equal(alone.x[0, -8:], x[1])

    def test_echo_history(self):
        net, _ = visits._load(PLAN["entries"][0])
        for delay in visits.DELAYS:
            v = clutter.Visit(net, "tracker", SEEDS, delay, 10, 1, condition="echo8")
            history = np.zeros((len(SEEDS), 8))
            for step in range(10):
                np.testing.assert_array_equal(v.x[:, -8:] * v.sign, history)
                np.testing.assert_array_equal(v.x, v.observe())
                v.run(step + 1)
                history = np.column_stack((v.pending, history[:, :6]))
            np.testing.assert_array_equal(v.x[:, -8:] * v.sign, history)

    def test_rotating_ranges(self):
        pos = np.array([[0.5, 1.5], [0.5, 1.5], [2.2, 1.0]])
        angles = np.array([0.0, np.pi / 2, 0.0])
        x = clutter.proximity(pos, angles, 12)
        np.testing.assert_allclose(x[0, ::3], 1 - (np.array([1.7, 1.7, 2.7, 1.45]) - 0.2) / 4)
        np.testing.assert_allclose(x[1], np.roll(x[0], -3))
        self.assertEqual(x[2, 0], 1.0)
        self.assertEqual(x[2, 6], 0.0)
        self.assertTrue(np.all((x >= 0) & (x <= 1)))

    def test_reject_invalid(self):
        for bad in (
            {"bodies": ["arm"]},
            {"conditions": ["original"]},
            {"conditions": ["echo2", "echo2"]},
            {"bodies": ["polar"], "conditions": ["rays12"]},
            {"seeds": [5010699]},
            {"switch": ["tracker"]},
        ):
            with self.assertRaises(ValueError):
                clutter.measure(PLAN | bad)


if __name__ == "__main__":
    unittest.main()
