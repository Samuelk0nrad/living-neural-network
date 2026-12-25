"""AF's private matched-command measurements must preserve the live visit."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lab.continual.loop import archive, future_check, policy, suffix


def weights():
    rng = np.random.default_rng(1286)
    d = 12
    sizes = ((2 * d, 3 * d + 9), (2 * d,), (8, d), (8,))
    return policy.Weights(
        *(rng.normal(0, 0.15, s).astype(np.float32) for s in sizes), attention=True, change=40.0, time_feature=True
    )


class SuffixCheck(TestCase):
    def test_forecast_and_first_affected_reward_match_independent_forks(self):
        net, seeds = weights(), [3, 5, 11]
        checks = (0, 3, 8)
        for delay in archive.DELAYS:
            p, a, baseline, budget = suffix.visit(net, "rover", seeds, delay, length=14, checks=checks)
            _, calls, details = future_check.visit(
                net, "rover", seeds, delay, 3, 3, length=14, measure=True, prefix=True
            )
            step = 1 + int(delay > 0)
            np.testing.assert_array_equal(budget, calls)
            np.testing.assert_array_equal(p, details[:, :, step, :, 0])
            np.testing.assert_array_equal(a[..., 0], details[:, :, step, :, 1])
            self.assertGreater(float(np.ptp(a[..., 0], axis=-1).max()), 0.0)
            self.assertEqual(baseline.shape, (3, 3, 8))
            self.assertEqual(a.shape, (3, 3, 3, 8))

    def test_replay_replaces_only_the_first_command_and_never_mutates_the_world(self):
        class Recorder:
            total = 0

            def step(self, action, ticks):
                if ticks != 2:
                    raise ValueError("Wrong time interval")
                self.total = 10 * self.total + action
                return self.total

        worlds, rest = [Recorder()], [[2], [3], [4]]
        np.testing.assert_array_equal(suffix.replay(worlds, [1], rest), [[1, 12, 123, 1234]])
        np.testing.assert_array_equal(suffix.replay(worlds, [5], rest), [[5, 52, 523, 5234]])
        self.assertEqual(worlds[0].total, 0)
        self.assertEqual(rest, [[2], [3], [4]])

    def test_incomplete_windows_and_unknown_lag_are_rejected(self):
        for delay, checks in ((20, (0,)), (40, (1,)), (0, (1,)), (0, (0, 0)), (0, (-1,))):
            with self.assertRaises(ValueError):
                suffix.visit(weights(), "rover", [1], delay, length=5, checks=checks)

    def test_measure_rejects_another_pilot_before_submitting_visits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = suffix.exercises.checkpoint(suffix.KEY, root)
            path.parent.mkdir()
            path.write_bytes(b"not the requested checkpoint")
            with self.assertRaisesRegex(ValueError, "AF3072"):
                suffix.measure(root, root / "unused.npz", 1)
            self.assertFalse((root / "unused.npz").exists())

    def test_tied_pairs_and_weighted_accuracy(self):
        a = np.array([[0.0, 0.1, 0.4], [0.2, 0.2, 0.2]])
        p = np.array([[0.0, 0.0, -1.0], [1.0, 2.0, 3.0]])
        row = suffix.compare(p, a)
        self.assertEqual(row["pairs"], 3)
        self.assertEqual(row["above_01"], 1)
        self.assertAlmostEqual(row["accuracy"], 0.5 / 3)
        self.assertAlmostEqual(row["weighted_accuracy"], 0.05 / 0.8)
        self.assertIsNone(suffix.compare(p, np.zeros_like(p))["accuracy"])

    def test_summary_reads_the_archive_without_weights_and_checks_the_design(self):
        data = suffix.metadata()
        axes = (len(suffix.MAIN), len(archive.DELAYS))
        cases = (*axes, len(suffix.CHECKS), len(suffix.SEEDS))
        predicted = np.broadcast_to([0.0, 0.125, 0.25], (*cases, 3))
        actual = np.repeat(-predicted[..., None], suffix.WINDOW, axis=-1)
        actual[..., 0] = predicted
        data.update(
            predicted=predicted,
            actual=actual,
            baseline=np.zeros((*cases, suffix.WINDOW)),
            budget=np.zeros((*axes, suffix.LENGTH, len(suffix.SEEDS), 3), dtype=np.int32),
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "suffix.npz"
            archive.output(path, **data)
            rows = suffix.summary(path)
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["cases"], 896)
        self.assertEqual(rows[0]["mean_range"], 0.25)
        self.assertEqual(rows[0]["accuracy"], 1.0)
        self.assertIsNone(rows[1]["accuracy"])
        self.assertEqual(rows[-1]["delay"], 40)
        self.assertEqual(rows[-1]["accuracy"], 0.0)
        self.assertEqual(rows[-1]["mean_range"], 0.1875)
        for key, value in (
            ("source", "different"),
            ("seeds", suffix.SEEDS[::-1]),
            ("delays", (40, 0)),
            ("price", 0.5),
            ("actual", actual[..., :-1]),
            ("baseline", data["baseline"] + 1.1),
            ("predicted", predicted + np.nan),
            ("budget", data["budget"] + 3),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                suffix.validate({**data, key: value})
