"""Paired reporting keeps bodies, timing, training blocks and controls distinct."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    archive,
    cohort,
    development,
    findings,
    guards,
    replay,
    statistics,
    streaming,
)


class Reports(TestCase):
    def test_pilot_replay_cannot_substitute_a_scalar_or_a_narrower_type(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive.output(root / "trials" / "x.npz", scores=np.zeros(4))
            for value in (0.0, np.zeros(4, np.float32)):
                archive.output(root / "y.npz", scores=value)
                with self.assertRaisesRegex(ValueError, "shape or data type"):
                    development.verify("x", root / "y.npz", root)

    def test_replay_checks_missing_trials_even_if_neither_copy_exists(self):
        self.assertEqual(archive.trials("timing"), {"allocation.npz", "exchange.npz"})
        self.assertTrue(archive.trials("control").isdisjoint(archive.trials("timing")))
        with TemporaryDirectory() as tmp:
            original, root = Path(tmp) / "original", Path(tmp) / "recomputed"
            for folder in original, root:
                archive.output(folder / "allocation.npz", scores=[0.1])
            with self.assertRaisesRegex(ValueError, "exchange.npz"):
                replay.check_trials(original, root, "timing")
            for folder in original, root:
                archive.output(folder / "exchange.npz", scores=[0.5], study=archive.digest(folder / "allocation.npz"))
            with patch("builtins.print"):
                replay.check_trials(original, root, "timing")
            with self.assertRaisesRegex(ValueError, "retention.npz"):
                replay.check_trials(original, root, "all")
            archive.output(root / "exchange.npz", scores=[0.5], study="0" * 64)
            with self.assertRaisesRegex(ValueError, "Wrong source"), patch("builtins.print"):
                replay.check_trials(original, root, "timing")

    def test_wire_check_pairs_the_correct_body_and_training_run(self):
        n, r, s = len(guards.CASES["post"]), 4, 8
        shape = n, r, s
        b = len(streaming.MAIN)
        lag = np.zeros((*shape, 2, b, 4))
        idx = [archive.BODIES.index(name) for name in guards.motor_switch.BODIES]
        switch = np.zeros((*shape, len(idx), 4))
        objs = np.zeros((*shape, 2, 4))
        moving = np.zeros((*shape, 2))
        methods = {}
        rng = np.random.default_rng(128006)
        for i, k in enumerate(guards.CASES["post"]):
            native = rng.uniform(-1, 1, (r, len(archive.BODIES), 2, s, 5))
            methods[k] = native
            lag[i, :, :, 1] = native[:, :b, 0, :, :4].swapaxes(1, 2)
            for column, body in enumerate(idx):
                switch[i, :, :, column, 3] = native[:, body, 0, :, 2]
        with patch.object(guards, "read", return_value=(lag, switch, objs, moving)):
            rows = guards.metrics("post", methods)
            for key, native in methods.items():
                for j, name in enumerate(archive.BODIES):
                    np.testing.assert_array_equal(rows[key][name], native[:, j, 0, :, 0].mean(1))
            switch[3, 1, 7, 0, 3] = switch[3, 2, 7, 0, 3]
            with self.assertRaisesRegex(ValueError, "motor wires"):
                guards.metrics("post", methods)

    def test_path_count_is_distinct_from_file_paths_and_every_field_is_checked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trials" / "x.npz"
            y = root / "b.npz"
            for value in (3, ["cache/pilot-x/step-3072.npz"]):
                archive.output(path, paths=value, record=np.arange(4))
                other = ["check/pilot-x/step-3072.npz"] if isinstance(value, list) else value
                archive.output(y, paths=other, record=np.arange(4))
                development.verify("x", y, root)
                archive.output(y, paths=other, record=np.arange(4), unknown=True)
                with self.assertRaisesRegex(ValueError, "fields"):
                    development.verify("x", y, root)
            archive.output(y, paths=["cache/pilot-x/step-1024.npz"], record=np.arange(4))
            with self.assertRaisesRegex(ValueError, "checkpoints"):
                development.verify("x", y, root)

    def test_more_ticks_do_not_produce_more_independent_wins(self):
        rng = np.random.default_rng(14131)
        x = rng.normal(size=len(cohort.FITS))
        a = statistics.effect(x, x * 0)
        b = statistics.effect(x[:, None] * np.ones(100), np.zeros((len(x), 100)))
        for k in ("gain", "low", "high", "positive", "negative", "p"):
            self.assertAlmostEqual(a[k], b[k])

    def test_packet_budget_does_not_count_predicted_but_unread_consequences(self):
        probes = np.zeros((1, 2, 2, 1, 4, 3, 8))
        probes[0, 0, :, :, 1, :, 1] = [0.0, 0.1, 0.4]
        probes[0, 1, :, :, 2, :, 1] = [0.5, 0.4, 0.1]
        probes[..., 0] = probes[..., 1]
        budget = np.array([[[[[2, 1, 2]], [[1, 1, 1]]], [[[3, 3, 3]], [[2, 2, 2]]]]])
        data = {"probes": probes, "budget": budget, "delays": archive.DELAYS}
        for d, row in enumerate(findings.comparison(data)):
            self.assertEqual(row["compared"], 0.5)
            self.assertEqual(row["accuracy"], 1.0)
            self.assertEqual(row["depth"], 2 + d)
        probes[0, 1, 0, 0, 1, 0, 1] = 0.9
        with self.assertRaisesRegex(ValueError, "Common motor"):
            findings.comparison(data)
