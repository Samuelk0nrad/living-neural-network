"""Verify the alternate matrix layout on synthetic weights without depending on a BLAS rounding pattern."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import motor_noise as base
from lab.continual.loop import numerics as n
from lab.tests.test_loop_allocation import net


class Numerics(TestCase):
    def test_equal_rows_keep_the_same_offsets_without_tying_distinct_values(self):
        rng = np.random.default_rng(42)
        original = net(91)
        a = n.MotorMajor(**vars(original))
        for i, j in zip(original.arrays, a.arrays, strict=True):
            self.assertIs(i, j)
        p = rng.normal(size=(2, 38, 7, a.mix.shape[1])).astype(np.float32)
        expected = p.astype(float) @ a.mix.T.astype(float) + a.mix_bias
        out = a.project_inputs(p)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, expected, atol=2e-6, rtol=2e-6)
        # A motor permutation commutes exactly with this projection.
        index = [1, 4, 0, 6, 2, 5, 3]
        np.testing.assert_array_equal(a.project_inputs(p[:, :, index].copy()), out[:, :, index])
        p[:] = p[:, :, :1].copy()
        np.testing.assert_array_equal(np.ptp(a.project_inputs(p), axis=2), 0)

    def test_symmetric_controls_and_distinct_draws_share_the_same_clock(self):
        keys = ("shared", "zero", "usual")
        for key in keys:
            model = n.MotorMajor(**vars(net(18)), peaks=[])
            scores, _ = base.visit(model, "quad", [879241, 879242], 40, key, cycles=8)
            self.assertEqual(len(model.peaks), 16)
            np.testing.assert_array_equal(scores[:, 5], 2)
            if key == "usual":
                self.assertGreater(scores[:, -1].min(), 0.0)
            else:
                np.testing.assert_array_equal(scores[:, -1], 0)
                np.testing.assert_array_equal(np.max(model.peaks), 0)

    def test_off_study_receipts_replay_and_reference_change(self):
        class Jobs:
            map = staticmethod(map)

        with (
            TemporaryDirectory() as tmp,
            patch.object(base, "ROOT", Path(tmp) / "prior"),
            patch.object(n, "ROOT", Path(tmp) / "new"),
            patch.object(base, "CYCLES", 5),
            patch.object(base, "source", return_value=(net(28), "dummy")),
            patch.object(base, "starts", return_value=(879251, 879252)),
            patch.object(n.archive, "BODIES", ("quad", "wheel")),
            patch.object(n.streaming, "MAIN", ("quad",)),
        ):
            key = "physics", n.cohort.FITS[0]
            with self.assertRaises(FileNotFoundError):
                n.collect(Jobs(), *key, resume=False, replay=False)
            base.collect(Jobs(), *key, resume=False, replay=False)
            n.collect(Jobs(), *key, resume=False, replay=False)
            n.collect(Jobs(), *key, resume=False, replay=True)
            n.collect(Jobs(), *key, resume=True, replay=False)
            with self.assertRaises(FileExistsError):
                n.collect(Jobs(), *key, resume=False, replay=False)
            records, previous = n.read(*key)
            self.assertEqual(records["values"].shape, (4, 2, 2, len(base.FIELDS)))
            self.assertEqual(records["peak_state"].shape, (2, 2, 2))
            np.testing.assert_array_equal(records["peak_state"], 0)
            report = n.summarize([(records, previous)] * len(n.cohort.FITS))
            self.assertEqual(report["transfer"]["visits"], 48)
            self.assertEqual(report["zero"]["peak_state"], 0)
            # Only the reference archive says whether this BLAS splits rows.
            shared = previous["values"][base.METHODS.index("shared"), 0]
            count = int((shared[..., -1] > 0).sum()) * len(n.cohort.FITS)
            self.assertEqual(report["shared"]["asymmetric"], [count, 0])
            json.dumps(report, allow_nan=False)
            table = n.results({"physics": report})
            self.assertIn("Quad · shared", table)
            self.assertIn(f"{count} → 0", table)
            for k, v in (
                ("source", "new"),
                ("baseline", "new"),
                ("traces", np.array(["broken"])),
                ("peak_state", np.array([np.nan])),
            ):
                with self.assertRaises(ValueError):
                    n.check({**records, k: v}, n.identity(*key, previous))
            records["values"][0, 0, 0, 3] += 1
            n.archive.output(n.path(*key), **records)
            with self.assertRaises(AssertionError):
                n.collect(Jobs(), *key, resume=False, replay=True)
            previous["values"][0, 0, 0, 0, 3] += 1
            n.archive.output(base.path(*key), **previous)
            with self.assertRaises(ValueError):
                n.read(*key)

    def test_offsetting_changes_do_not_hide_per_visit_differences(self):
        v = np.zeros((len(n.cohort.FITS), 2, 8, len(base.FIELDS)))
        y = v.copy()
        y[:, :, ::2, 0] = 0.5
        y[:, :, 1::2, 0] = -0.5
        y[1, 0, 0, 3] = 2
        changed = np.ones(y.shape[:2], bool)
        result = n.compare(v, y, changed)
        self.assertEqual(result["absolute"], 0.5)
        self.assertEqual(result["change"]["gain"], 0.0)
        self.assertEqual(result["failures"], [0, 2])
        self.assertEqual(result["different"], 2 * len(n.cohort.FITS))
