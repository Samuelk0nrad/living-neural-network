"""One-fit schedule, post-clip provenance, and paired-backend summaries."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, coverage
from lab.continual.loop import batch_scale as scale
from lab.continual.loop import coverage_eval as trials
from lab.continual.loop import device_effects as device


class Counts(TestCase):
    def test_equal_budgets_and_same_update_controls(self):
        def ticks(name):
            r = scale.schedule(name)
            return r.batch * r.steps * r.updates

        self.assertEqual(ticks("gpu_lag"), ticks("equal_ticks"))
        self.assertEqual(ticks("extended"), ticks("medium"))
        for case, reference in (("equal_ticks", "gpu_lag"), ("medium", "extended")):
            base, old = scale.schedule(case), scale.schedule(reference)
            scaled = scale.schedule(case.split("_")[0] + "_scaled")
            self.assertEqual(replace(scaled, lr=base.lr), base)
            self.assertEqual(base.lr, old.lr)
            self.assertAlmostEqual((scaled.lr / old.lr) ** 2, base.batch / old.batch)
        self.assertEqual(4 * ticks("gpu_lag"), ticks("medium_clip"))
        self.assertEqual(ticks("wide") * 5, ticks("gpu_lag") * 64)
        self.assertEqual(scale.schedule("wide"), scale.schedule("scaled_clip"))
        self.assertAlmostEqual(scale.limit("scaled_clip") ** 2 * 1024, scale.limit("gpu_lag") ** 2 * 80)
        for k in scale.DESIGNS:
            cfg = scale.schedule(k)
            self.assertEqual(cfg.updates % len(cfg.batches()), 0)
            self.assertEqual(replace(cfg, updates=1024, lr=0.0007, batch=80, bound=4), scale.schedule("gpu_lag"))
            self.assertNotEqual(scale.path(k), coverage.path("gpu_lag", 1240))
            self.assertNotEqual(scale.folder(k), coverage.folder("gpu_lag", 1240))

    def test_equal_rate_changes_only_the_number_of_simultaneous_lives(self):
        baseline = scale.schedule("gentle")
        self.assertEqual((baseline.batch, baseline.updates, baseline.lr), (80, 1024, 0.0004))
        for case, batch in (("medium", 320), ("wide_gentle", 1024)):
            self.assertEqual(scale.schedule(case), replace(baseline, batch=batch))
            self.assertEqual(scale.limit(case), scale.limit("gentle"))
            self.assertEqual(scale.setting(case), scale.setting("gentle"))

    def test_layout_reports_and_clipping_checks(self):
        for k in scale.CASES[1:]:
            norm = np.linspace(0.01, 2, scale.schedule(k).updates, dtype=np.float32)
            multiplier = np.minimum(scale.limit(k) / (norm + 1e-6), 1)
            data = np.stack((norm, multiplier), axis=1)
            blocks = np.stack((norm, multiplier < 1, multiplier), axis=1).reshape(-1, scale.interval(k), 3)
            history = np.column_stack((np.zeros((len(blocks), 6)), blocks.mean(axis=1)))
            scale.validate_limits(data, k, history)
            clip = scale.clip_summary(k, data)
            self.assertEqual(clip["Rig"]["count"] * 2, len(data))
            self.assertEqual(sum(r["count"] for r in clip.values()), len(data))
            self.assertIn("Ordinary 8×2", clip)
            self.assertLessEqual(max(r["after"] for r in clip.values()), scale.limit(k))
            with self.assertRaises(AssertionError):
                scale.validate_limits(data[::-1], k, history)
            data[1, 1] *= 0.5
            with self.assertRaises(AssertionError):
                scale.validate_limits(data, k, history)

    def test_long_trajectory_and_budget_pairs(self):
        long = scale.schedule("long_run")
        for case, n in zip(scale.ENDPOINTS, [1024, 4096, 16384], strict=True):
            self.assertEqual(scale.schedule(case), replace(long, updates=n))
        for k in scale.TRAJECTORY:
            self.assertEqual(scale.schedule(k), long)
            self.assertEqual(scale.setting(k), coverage.setting("extended"))
            self.assertEqual(scale.folder(k), scale.folder("long_run"))
            self.assertEqual(scale.interval(k), coverage.REPORT)
            self.assertEqual(k in scale.CLIPPED, k == "long_run")
        self.assertEqual(len(set(map(scale.path, scale.TRAJECTORY))), 5)
        zero = np.zeros((2, 24))
        opposite = np.stack((np.arange(24), -np.arange(24)), axis=0)
        paired = scale.flight_budget(opposite, zero)
        self.assertEqual(paired["gain"], 0)
        self.assertEqual((paired["low"], paired["high"]), (0, 0))
        with self.assertRaises(ValueError):
            scale.flight_budget(zero.T, zero.T)
        scores = np.tile(np.arange(24) / 24, (2, 1))
        paired = scale.flight_budget(scores, zero)
        self.assertEqual(paired["by_start"], scores[0].tolist())
        self.assertLess(paired["low"], paired["gain"])
        self.assertGreater(paired["high"], paired["gain"])
        self.assertEqual(paired, scale.flight_budget(scores, zero))
        new = np.broadcast_to(np.array([1.0, 1e-17])[:, None], (2, 24))
        old = np.broadcast_to(np.array([1.0, 0.0])[:, None], (2, 24))
        self.assertEqual(scale.flight_budget(new, old)["gain"], 0)

    def test_report_uses_actual_switch_direction_and_feedback(self):
        n = len(scale.CASES)
        v = np.zeros((n, 11, 2, 24, 6))
        v[:, 0, 0, :, 0] = -0.5
        v[:, 0, 1, :9, 3] = 2
        v[:, scale.curves.BODIES.index("rover"), :, :, 0] = 0.8
        data = {"values": v, "tracker": np.zeros((n, 24, 4)), "goals": np.zeros((n, 24, 4, 2, 3))}
        data["tracker"][..., 0] = 0.25
        data["tracker"][..., 2] = 0.75
        data["goals"][:, :8, :, 0, -1] = 0.5
        data["tracker"][:, 8:, 0] = -0.5
        for k in scale.CASES[1:]:
            data["norms_" + k] = np.ones((scale.schedule(k).updates, 2))
        with patch.object(scale, "read", return_value=data):
            study = scale.summary()
        row = study["wide"]
        self.assertEqual(row["clear"], [24, 15])
        self.assertEqual(row["crashes"], [0, 18])
        self.assertEqual(row["flight"], [-0.5, 0])
        self.assertAlmostEqual(row["other"], 0.08)
        self.assertEqual(row["first_eight"]["motor"]["early"], 0.25)
        self.assertEqual(row["motor"]["early"], -0.25)
        self.assertEqual(row["first_eight"]["hidden"], 0.5)
        self.assertAlmostEqual(row["hidden"], 1 / 6)
        self.assertEqual(row["earlier"], 0)
        self.assertIn("vs_step_8192", study["long_run"])
        self.assertIn("vs_step_4096", study["step_8192"])
        self.assertIn("1,024 rows", scale.results(study))

    def test_tracker_and_all_goal_families_use_the_same_24_starts(self):
        starts = list(range(1280000, 1280024))
        with (
            patch.object(scale.guard_groups, "_switched") as tracker,
            patch.object(scale.guard_groups, "_reversed") as goals,
        ):
            scale._adapt(("actor", None))
            tracker.assert_called_once_with("actor", starts, "tracker")
            for name in scale.guards.ring.FAMILIES:
                scale._adapt(("actor", name))
                goals.assert_called_with("actor", starts, name)

    @skipUnless(find_spec("torch"), "Training environment required")
    def test_resume_preserves_limits_and_records_actual_norms(self):
        from lab.continual.loop import train

        cfg = replace(coverage.schedule("lag", 1240), updates=16, batch=4, steps=8, stream=8933333)
        opts = {
            "device": "cpu",
            "graph": False,
            "coverage": coverage.setting("lag"),
            "initial": coverage.path("parent", 1240),
            "resume": True,
            "report": 8,
            "record_clipping": True,
            "record_limits": True,
            "norm_limit": 0.14,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train.fit(cfg, root / "whole", **opts)
            train.fit(cfg, root / "pieces", stop=8, **opts)
            with self.assertRaisesRegex(ValueError, "recording changed"):
                train.fit(cfg, root / "pieces", **(opts | {"record_limits": False}))
            segment = root / "pieces" / "norms-8.npy"
            original = segment.read_bytes()
            segment.unlink()
            with self.assertRaisesRegex(ValueError, "missing at step 8"):
                train.fit(cfg, root / "pieces", **opts)
            segment.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "Incompatible training history"):
                train.fit(cfg, root / "pieces", **(opts | {"norm_limit": 0.5}))
            train.fit(cfg, root / "pieces", **opts)
            for name in ("norms-8.npy", "norms-16.npy", "step-16.npz"):
                self.assertEqual((root / "whole" / name).read_bytes(), (root / "pieces" / name).read_bytes())
            norms, ratios = np.load(root / "whole/norms-8.npy").T
            np.testing.assert_allclose(ratios, np.minimum(0.14 / (norms + 1e-6), 1), rtol=2e-6)


class Backend(TestCase):
    def test_aggregate_by_fit_and_keep_matched_lag_separate(self):
        values = np.zeros((len(coverage.FITS), 2, *trials.shapes()["values"][1:]))
        repeated = values.copy()
        repeated[:6, 0, archive.BODIES.index("raw_drone"), 0, :, 0] = 0.25
        repeated[6:, 0, archive.BODIES.index("raw_drone"), 0, :, 0] = -0.25
        repeated[:, 1, archive.BODIES.index("rover"), 1, :, 0] = 0.5
        rows = device.summarize(values, repeated)
        self.assertAlmostEqual(rows["lag"]["flight_0"]["mean"], 0)
        self.assertAlmostEqual(rows["lag"]["flight_0"]["mean_absolute"], 0.25)
        self.assertAlmostEqual(rows["focus"]["other"]["mean"], 0.025)
        self.assertAlmostEqual(rows["focus"]["rover"]["mean"], 0.25)
        self.assertIn("Mean absolute", device.results(rows))
        self.assertIn("1251", device.results(rows))
        with self.assertRaises(ValueError):
            device.summarize(values, repeated[:-1])

    def test_trials_cannot_use_unpaired_weights(self):
        data = {"values": np.zeros((2, *trials.shapes()["values"][1:])), "retrained": ["1", "2"]}
        device.check({"retrained": ["1", "2"]}, data)
        with self.assertRaisesRegex(ValueError, "Different training files"):
            device.check({"retrained": ["2", "1"]}, data)
        data["values"][0, 0, 0, 0, 3] = 1
        with self.assertRaisesRegex(ValueError, "Impossible"):
            device.check({"retrained": ["1", "2"]}, data)
