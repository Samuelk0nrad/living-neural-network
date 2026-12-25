"""Audit allocation at larger width without training a new policy."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, capacity, cohort, streaming
from lab.continual.loop import cadence as c
from lab.tests.test_loop_ablation import weights


class Cadence(TestCase):
    def test_width_interaction_is_paired_inside_each_fit(self):
        def record(a, b):
            return {"requested": {"blocks": a}, "always": {"blocks": b}, "traded": {"blocks": a}}

        x = np.linspace(0.1, 0.8, 8)
        y = np.linspace(0.2, 0.6, 8)
        rows = {"expanded": record(y, x), "longer": record(0.7 * x, 0.8 * y)}
        tests = c.comparisons(rows)
        np.testing.assert_allclose(tests["interaction"]["blocks"], (y - 0.7 * x) - (x - 0.8 * y))
        self.assertFalse(tests["traded"]["passed"])
        self.assertEqual(tests["traded"]["positive"], 0)
        rows["expanded"] = record(x[:7], x)
        with self.assertRaises(ValueError):
            c.comparisons(rows)

    def test_real_calls_and_reward_agree_with_standard_runner(self):
        net = weights()
        with patch.object(c, "WINDOWS", 12):
            i, body, delay = 1245, "cartpole", 40
            v, calls = c.visit((net, i, body, delay))
            self.assertEqual(v.shape, (len(c.ARMS), cohort.LIVES, len(streaming.FIELDS)))
            self.assertEqual(calls.shape, (len(c.ARMS), 12, cohort.LIVES))
            self.assertTrue((calls[1] == 2).all() and (calls[2] == 1).all())
            self.assertTrue((calls[3:] != calls[0]).any())
            for tape in calls[3:]:
                for axis in (0, 1):
                    np.testing.assert_array_equal(tape.sum(axis), calls[0].sum(axis))
            for j in range(len(c.ARMS)):
                plan = calls[j] if j else None
                reward, used = streaming.rollout(net, body, c.starts(i), delay, schedule=plan, length=12)
                np.testing.assert_array_equal(reward, v[j])
                np.testing.assert_array_equal(used, calls[j])

    def test_collection_exact_replay_and_identity(self):
        class Serial:
            map = staticmethod(map)

        with (
            TemporaryDirectory() as folder,
            patch.object(c, "ROOT", Path(folder)),
            patch.object(c, "WINDOWS", 4),
            patch.object(capacity, "model", return_value=weights()),
            patch.object(archive, "digest", return_value="fixture"),
        ):
            key = "expanded", 1244
            c.measure(Serial(), *key, resume=False, replay=False)
            c.measure(Serial(), *key, resume=False, replay=True)
            with self.assertRaises(FileExistsError):
                c.measure(Serial(), *key, resume=False, replay=False)
            v, calls = c.read(*key)
            records, moved = c.describe([(v, calls)])
            self.assertGreater(moved, 0)
            self.assertAlmostEqual(records["traded"]["calls"], records["requested"]["calls"])
            self.assertAlmostEqual(records["traded"]["mean"], v[:7, :, 3:, :, 0].mean())
            trials = [(v, calls)] * 8
            rows = {k: c.describe(trials)[0] for k in c.CASES}
            self.assertIn(
                "Wider + longer",
                c.results({"records": rows, "tests": c.comparisons(rows), "traded": dict.fromkeys(c.CASES, moved)}),
            )
            with patch.object(c, "PRICE", 0.5), self.assertRaises(ValueError):
                c.read(*key)
            bad = calls.copy()
            bad[0, 0, 3, 0, 0] = 3 - bad[0, 0, 3, 0, 0]
            with self.assertRaisesRegex(ValueError, "Trade changed"):
                c.check(v, bad)
            corrupted = v.copy()
            corrupted[0, 0, 1, 1, 5] = 1.5
            with self.assertRaisesRegex(ValueError, "Impossible"):
                c.check(corrupted, calls)

    def test_only_the_registered_checkpoints_and_fresh_starts(self):
        self.assertEqual([x for i in capacity.FITS for x in c.starts(i)], list(range(1170000, 1170064)))
        for k, i in (("retain", 1244), ("longer", 1248)):
            with self.assertRaises(ValueError):
                c.path(k, i)

    def test_fractional_failure_totals_and_final_short_bin_survive_aggregation(self):
        axes = len(archive.BODIES), len(archive.DELAYS), len(c.ARMS)
        values = np.zeros((*axes, cohort.LIVES, len(streaming.FIELDS)))
        calls = np.ones((*axes, c.WINDOWS, cohort.LIVES), dtype=np.uint8)
        calls[:, :, :, :32] = 2
        calls[:, :, :, 224:, :2] = 2
        values[..., 5] = calls.mean(-2)
        body = c.statistics.FAILURES[0]
        b = archive.BODIES.index(body)
        values[b, 0, 3, 0, 3] = 2
        values[b, 1, 4, 0, 3] = 1
        result, _ = c.describe([(values, calls)])
        self.assertAlmostEqual(result["traded"]["ordinary"][body], 2 / 3)
        self.assertAlmostEqual(result["traded"]["delayed_failures"][body], 1 / 3)
        by_age = result["requested"]["by_age"]
        self.assertEqual(len(by_age), 8)
        self.assertEqual(by_age["1–32"], 1)
        self.assertEqual(by_age["33–64"], 0)
        self.assertEqual(by_age["225–250"], 0.25)
