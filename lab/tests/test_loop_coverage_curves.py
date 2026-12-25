"""A development curve must not silently change the controller used in a real test."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lab.continual.loop import archive, coverage, coverage_eval
from lab.continual.loop import coverage_curves as curves


class PracticeCurves(TestCase):
    def test_inventory_and_starts_are_separate_from_formal_trials(self):
        self.assertEqual(len(curves.ROWS), 41)
        self.assertEqual(len(set(curves.ROWS)), 41)
        np.testing.assert_array_equal(curves.STARTS.ravel(), np.arange(1280000, 1280024))
        for plan in (coverage_eval.PLAN, coverage_eval.REFINEMENT):
            for i in coverage.FITS:
                self.assertFalse(np.intersect1d(curves.STARTS, coverage_eval.starts(i, plan)).size)
        for k, step in curves.ROWS:
            endpoint = k == "parent" or step == coverage.schedule(k, curves.FIT).updates
            self.assertEqual(curves.path(k, step) == coverage.path(k, curves.FIT), endpoint)
        with self.assertRaises(ValueError):
            curves.path("lag", 128)
        with self.assertRaises(ValueError):
            coverage.snapshot("lag", 1240, 3072, Path("unused"))
        with self.assertRaises(ValueError):
            coverage.snapshot("parent", 1240, 512, Path("unused"))

    def test_intermediate_cannot_pass_as_scheduled_model(self):
        # Supply genuine arrays from the stored endpoint and change the declared stop.
        import json

        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "prefix.npz"
            with np.load(coverage.path("lag", 1240), allow_pickle=False) as stored:
                v = dict(stored)
            meta = json.loads(str(v["meta"]))
            meta["step"] = 256
            meta["history"] = meta["history"][:2]
            v["meta"] = json.dumps(meta)
            archive.output(file, **v)
            coverage.snapshot("lag", 1240, 256, file)
            with self.assertRaises(ValueError):
                coverage.model("lag", 1240, file=file)
            with self.assertRaises(ValueError):
                coverage.snapshot("focus", 1240, 256, file)

    def test_interpolation_is_a_single_set_of_same_parent_parameters(self):
        source = coverage.model("parent", 1240)
        for case, fraction in curves.INTERIOR:
            target = coverage.model(case, 1240)
            actual = curves.interpolated(case, fraction)
            for value, a, b in zip(actual.arrays, source.arrays, target.arrays, strict=True):
                self.assertEqual(value.dtype, np.float32)
                np.testing.assert_array_equal(value, (1 - fraction) * a + fraction * b)
            self.assertEqual(actual.attention, source.attention)
        for pair in (("focus", 0), ("lag", 1.1), ("parent", 0.5), ("varied", 0.25)):
            with self.assertRaises(ValueError):
                curves.interpolated(*pair)
        visits = np.zeros((len(curves.INTERIOR), len(curves.BODIES), 2, 24, len(curves.FIELDS)))
        visits[4, 0, 1, :3, 3] = 4
        inside = curves.summary(visits, interior=True)
        self.assertEqual([(v["case"], v["fraction"]) for v in inside], list(curves.INTERIOR))
        self.assertNotIn("step", inside[0])
        self.assertIn("Lag | 0.5", curves.results([], inside))
        self.assertEqual(inside[4]["events"], [0, 12])
        with self.assertRaises(ValueError):
            curves.summary(visits)

    def test_no_confusion_between_crashes_and_failed_visits(self):
        v = np.zeros((len(curves.ROWS), len(curves.BODIES), 2, 24, len(curves.FIELDS)))
        v[0, 0, 0, 0, 3] = 3
        v[0, 0, 1, :5, 3] = 1
        v[0, 1, 0, :, 0] = 0.6
        v[0, 0, 1, :, 0] = -0.75
        rover = curves.BODIES.index("rover")
        v[0, rover, 1, :, [0, 4, 5]] = np.array([-0.31, 0.75, 0.63])[:, None]
        s = curves.summary(v)
        self.assertEqual(s[0]["events"], [3, 5])
        self.assertEqual(s[0]["clear"], [23, 19])
        self.assertAlmostEqual(s[0]["previous"][0], 0.3)
        self.assertEqual(s[0]["air"], [0.0, -0.75])
        self.assertEqual(set(s[0]["bodies"]), set(archive.BODIES))
        self.assertEqual(len(s[0]["previous"]), 3)
        np.testing.assert_allclose(s[0]["bodies"]["rover"]["reward"], [0, -0.31])
        np.testing.assert_allclose(s[0]["bodies"]["rover"]["saturation"], [0, 0.63])
        self.assertIn("63.00%", curves.results(s))
        self.assertIn("23 / 19 | 3 / 5", curves.results(s))
        for field, value in (
            (0, np.nan),
            (0, 2),
            (3, 0.5),
            (3, -1),
            (4, -0.1),
            (5, -0.1),
            (5, 1.1),
            (5, 0.8),
            (4, 0.94),
        ):
            broken = v.copy()
            broken[1, 1, 1, 2, field] = value
            with self.assertRaises(ValueError):
                curves.summary(broken)
        with self.assertRaises(ValueError):
            curves.summary(v[:-1])

    def test_strict_limit_counts_per_motor_and_includes_pending_command(self):
        trace = curves.Commands()
        zeros = np.zeros((2, 3), dtype=np.float32)
        for t in range(1, 250):
            trace.observe(t, zeros, zeros, None, None)
        final = np.array([[-0.95, 0.95, -0.951], [1, -0.999, 0.951]], dtype=np.float32)
        trace.observe(250, -zeros, final, None, None)
        self.assertEqual(trace.count, 1500)
        np.testing.assert_array_equal(trace.fraction, np.array([1, 3]) / 1500)

    def test_histories_and_streaming_report_the_same_actual_rover_visits(self):
        from lab.continual.loop import rover_history

        model = coverage.model("parent", 1240)
        seeds = curves.STARTS[0].tolist()
        for lag in archive.DELAYS:
            row = curves._job((model, "rover", seeds, lag))
            values, _ = rover_history.measure(model, model, seeds, lag)
            np.testing.assert_array_equal(row[:, [0, 5, 4]], values[:, :3])
