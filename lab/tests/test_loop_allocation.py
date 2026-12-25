"""Paired schedule tests never turn the extra physics into controller input."""

from dataclasses import asdict, replace
from unittest import TestCase

import numpy as np

from lab.continual.loop import allocation, cohort, policy, post, streaming


def net(seed):
    rng = np.random.default_rng(seed)
    w = 11
    return policy.Weights(
        *(rng.normal(0, 0.15, s).astype(np.float32) for s in ((2 * w, 3 * w + 8), (2 * w,), (8, w), (8,))),
        change=40.0,
        attention=True,
    )


class Schedules(TestCase):
    def test_same_weights_and_data_recipe_except_for_optimal_call_target(self):
        for i in cohort.FITS:
            q = allocation.schedule(i)
            self.assertEqual(q.clock, "local_value")
            self.assertEqual(asdict(replace(q, clock="online")), asdict(post.schedule(i)))
            self.assertEqual(len(q.batches()), 6)
        starts = [s for i in cohort.FITS for s in allocation.seeds(i)]
        self.assertEqual(starts, list(range(450000, 450192)))

    def test_matched_schedule_in_another_controller_and_clock(self):
        for d in (0, 40):
            a, b = net(91), net(94)
            start = [81, 82, 848]
            values, calls = allocation.controls(a, b, "cartpole", start, d, length=16)
            allocation.validate(values, calls, length=16)
            row, budget = streaming.rollout(b, "cartpole", start, d, length=16, schedule=calls[0])
            np.testing.assert_array_equal(values[allocation.METHODS.index("previous-matched")], row)
            np.testing.assert_array_equal(calls[0], budget)
            self.assertTrue(np.any(calls[1] != calls[0]))
            with self.assertRaises(ValueError):
                allocation.validate(values, calls[::-1], length=16)
            for column, invalid in ((0, np.nan), (3, -1), (5, 0), (6, 2)):
                changed = values.copy()
                changed[-1, 0, column] = invalid
                with self.assertRaises(ValueError):
                    allocation.validate(changed, calls, length=16)
            allocation.validate(np.stack((values, values), 1), np.stack((calls, calls), 1), length=16)

    def test_population_matching_does_not_change_any_clock_totals(self):
        from lab.continual.loop import exchange

        rng = np.random.default_rng(92)
        x = np.ones((250, 15), np.uint8)
        x[5:85] = 2
        np.testing.assert_array_equal(exchange.trade(x, rng), x)
        x[85:] = rng.integers(1, 3, x[85:].shape)
        a = exchange.schedules(1240, "quad", 40, x)
        np.testing.assert_array_equal(a, exchange.schedules(1240, "quad", 40, x))
        for y in a:
            for axis in (0, 1):
                np.testing.assert_array_equal(x.sum(axis), y.sum(axis))
            self.assertGreater((x != y).mean(), 0.2)
            np.testing.assert_array_equal(x[:85], y[:85])
        with self.assertRaises(ValueError):
            exchange.trade(x * 2, rng)


class ArchiveReplay(TestCase):
    def test_isolated_paths_and_strict_per_field_comparison(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from lab.continual.loop import replay

        with patch.dict(os.environ, {"LIVING_LOOP_REPLAY": ""}):
            self.assertTrue(replay.other_data("trial").is_relative_to(cohort.CACHE))
            for bad in ("..", "test/sub", "/tmp", ""):
                with self.assertRaises(ValueError):
                    replay.other_data(bad)
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            np.savez(a, fields=["score"], data=np.ones((4, 2)))
            np.savez(b, fields=["score"], data=np.ones((4, 2)) + 1e-10)
            replay.compare(a, b)
            np.savez(b, fields=["wrong"], data=np.ones((4, 2)))
            with self.assertRaises(AssertionError):
                replay.compare(a, b)
            np.savez(b, fields=["score"], data=np.ones((4, 1)))
            with self.assertRaises(ValueError):
                replay.compare(a, b)
