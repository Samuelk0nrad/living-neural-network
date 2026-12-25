"""Preserve private depth histograms simultaneously across ages and lives."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import opportunity
from lab.continual.loop import spare_exchange as ex
from lab.tests.test_loop_allocation import net


class Exchange(TestCase):
    def test_histograms_odd_population_and_fixed_rows(self):
        x = np.random.default_rng(42).integers(3, size=(100, 15), dtype=np.uint8)
        x[:12] = np.arange(12)[:, None] % 3
        before = x.copy()
        plans = ex.schedules("polar", 0, x)
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(plans, ex.schedules("polar", 0, x))
        self.assertEqual(len(plans), 3)
        for i, tape in enumerate(plans):
            self.assertGreater((tape != x).mean(), 0.35)
            self.assertFalse(np.array_equal(tape, plans[i - 1]))
            np.testing.assert_array_equal(tape[:12], x[:12])
            for axis in (0, 1):
                np.testing.assert_array_equal(np.sort(tape, axis=axis), np.sort(x, axis=axis))
        for b, d in (("polar", 40), ("arm", 0)):
            self.assertFalse(np.array_equal(plans, ex.schedules(b, d, x)))

    def test_singleton_impossible_trades_and_invalid_input(self):
        rng = np.random.default_rng(19)
        for x in (np.arange(3)[:, None], np.arange(3)[None], np.tile([0, 1, 2], (32, 1))):
            np.testing.assert_array_equal(ex.trade(x, rng), x)
        for x in (np.array([]), np.empty((0, 5)), [[-1]], [[3]], [[0.5]], [0, 1, 2]):
            with self.assertRaises(ValueError):
                ex.trade(x, rng)
        with self.assertRaises(ValueError):
            ex.trade([[1]], rng, rounds=0)

    def test_contrasts_average_randomizations_within_a_start(self):
        base = np.zeros((2, 2, 4, 5))
        base[:, 0, :, 0] = 0.75
        base[:, :, :, 1] = -0.75
        rates = np.zeros((2, 2, 6, 4), dtype=np.uint8)
        rates[:, :, 1] = 2
        v = np.zeros((2, 2, 3, 4, 5))
        v[:, :, 0, :, 0] = 0.75
        v[:, :, :, 1, 0] += 0.25
        plans = np.repeat(rates[:, :, None], 3, axis=2)
        plans[1, 0, 2, 1] = 0
        group = ex.contrasts(base, rates, v, plans, ("a", "b"))
        self.assertAlmostEqual(group["gain"], 0.0625)
        self.assertEqual(group["delay_gain"], [0.4375, -0.3125])
        self.assertEqual(group["late_gain"], -0.75)
        self.assertEqual(group["starts"], [0.125, -0.125, 0.125, 0.125])
        self.assertEqual(group["wins"], 3)
        self.assertEqual(group["tapes"]["gain"], [-0.4375, 0.3125, 0.3125])
        self.assertEqual(group["changed_cells"], 4)
        self.assertEqual(group["cells"], plans.size)
        self.assertEqual(group["changed"], 4 / plans.size)
        self.assertEqual(group["calls"], 1 / 3)

    def test_synthetic_replay_identity_and_source_validation(self):
        class Jobs:
            map = staticmethod(map)

        key = "metered"
        with (
            TemporaryDirectory() as tmp,
            patch.object(ex.cohort, "FOLDER", Path(tmp)),
            patch.object(opportunity, "ROOT", Path(tmp) / "spare"),
            patch.object(ex, "ROOT", opportunity.ROOT / "exchange"),
            patch.object(opportunity, "STARTS", tuple(range(81, 87))),
            patch.object(opportunity, "SPARE", {key: (False, 0.01)}),
            patch.object(ex.between, "CYCLES", 8),
            patch.object(ex.streaming, "MAIN", ("polar",)),
            patch.object(ex.archive, "BODIES", ("polar", "cartpole")),
            patch.object(opportunity, "model", return_value=net(91)),
        ):
            model = opportunity.path(key)
            model.parent.mkdir(parents=True)
            model.write_bytes(b"synthetic model")
            jobs = Jobs()
            opportunity.collect(jobs, key, resume=False, replay=False)
            ex.collect(jobs, key, resume=False, replay=False)
            record = ex.validate()
            self.assertEqual(record, {"spare/exchange/metered.npz": ex.archive.digest(ex.path(key))})
            with self.assertRaises(FileExistsError):
                ex.collect(jobs, key, resume=False, replay=False)
            with patch.object(ex, "_run", side_effect=AssertionError):
                ex.collect(jobs, key, resume=True, replay=False)
            ex.collect(jobs, key, resume=False, replay=True)
            self.assertEqual(record, ex.validate())
            summary = ex.summary()
            json.dumps(summary, allow_nan=False)
            self.assertIn("Metered", ex.results(summary))
            self.assertEqual(set(summary[key]["main"]["bodies"]), {"polar"})
            self.assertEqual(set(summary[key]["transfer"]["bodies"]), {"cartpole"})
            fields, scores, counts = ex.read(key)
            for group in summary[key].values():
                self.assertEqual(group["cells"], 2 * 3 * 16 * 6)
            # Swapping tapes keeps all margins and spends unchanged. The
            # independent randomization check must still reject the swap.
            with self.assertRaisesRegex(ValueError, "conditional exchanges"):
                ex.check(key, {**fields, "counts": fields["counts"][:, :, ::-1]}, counts)
            with self.assertRaisesRegex(ValueError, "measurements"):
                ex.check(key, {**fields, "values": np.zeros_like(fields["values"])}, counts)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                ex.check(key, {**fields, "source": "other"}, counts)
            with self.assertRaises(AssertionError):
                ex._run((key, "polar", 0, scores[0, 0] + 1e-10, counts[0, 0]))
            (ex.ROOT / "stale.npz").touch()
            with self.assertRaises(ValueError):
                ex.validate()
