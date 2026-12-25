"""Grouping alone may change the score without preserving all outcomes."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import archive, coverage, coverage_eval, flight
from lab.continual.loop import batching_results as report


def artificial():
    plan = report.PLAN
    data = {k: np.zeros((12, *shape)) for k, shape in coverage_eval.shapes(plan=plan).items()}
    air = np.zeros((12, *flight.shapes(plan=plan)["values"]))
    air[..., 3:5] = np.array([1000, 3000])[None, :, None]
    air[..., 2] = [20, 60]
    v = data["values"]
    idx = plan.cases.index
    body = archive.BODIES.index("raw_drone")
    for k, x in [
        ("blended", 0.6),
        ("alternating", 0.40),
        ("reversed", 0.15),
        ("split", 0.35),
        ("matched_sum", 0.26),
        ("ramped", 0.28),
    ]:
        v[:, idx(k), ..., 0] = x
        v[:, idx(k), body, ..., 0] = 0
    v[:, idx("blended"), body, 0, :, 0] = 0.8
    v[:, idx("blended"), body, 1, :, 0] = -0.051
    v[:, idx("reversed"), archive.BODIES.index("tray"), ..., 0] = -0.095
    v[:, idx("matched_sum"), archive.BODIES.index("rover"), ..., 0] = 0.30
    data["lag"][:, :, :, 1, :, 0] = v[:, :, :7, 0, :, 0].swapaxes(2, 3)
    data["reversal"][:, idx("alternating"), :, :, 0, 2] = 0.34
    data["reversal"][:, idx("blended"), :, :, 0, 2] = 0.17
    return data, air


class BatchTests(TestCase):
    def test_isolation(self):
        plan = report.PLAN
        self.assertEqual(
            plan.cases,
            ("rank", "parent", "lag", "reversed", "alternating", "blended", "split", "ramped", "matched_sum"),
        )
        starts = np.concatenate([coverage_eval.starts(i, plan) for i in coverage.FITS])
        np.testing.assert_array_equal(starts, np.arange(1440000, 1440096))
        for i in coverage.FITS:
            for k in coverage.GROUPING:
                self.assertEqual(coverage.schedule(k, i), coverage.schedule("lag", i))
                self.assertEqual(coverage.setting(k).get("pairing", False), k in coverage.ORDERS)
                self.assertEqual(coverage.path(k, i).parent.parent, plan.root)
                self.assertNotEqual(coverage.path(k, i), coverage.path("lag", i))
            for other in (coverage_eval.PLAN, coverage_eval.REFINEMENT, coverage_eval.RECOVERY):
                self.assertEqual(np.intersect1d(starts, coverage_eval.starts(i, other)).size, 0)
                self.assertFalse(set(coverage.GROUPING) & set(other.learned))
        with self.assertRaises(ValueError):
            coverage.validate(followup=True, batching=True)

    def test_improvement_on_old_tasks_cannot_hide_a_lost_delay(self):
        data, air = artificial()
        study = report.summarize(data, air)
        self.assertEqual(len(study["tests"]), 8)
        self.assertEqual(len(study["restart_tests"]), 6)
        self.assertAlmostEqual(study["sensitivity"]["split-alternating"]["old"]["gain"], -0.05)
        self.assertAlmostEqual(study["sensitivity"]["blended-split"]["old"]["gain"], 0.25)
        self.assertTrue(study["restart_passed"]["old"]["joint"])
        self.assertTrue(study["restart_tests"]["ramped-lag-rover"]["passed"])
        self.assertFalse(study["restart_passed"]["rover"]["passed"])
        self.assertAlmostEqual(study["restart_tests"]["ramped-matched_sum-rover"]["gain"], -0.02)
        m = study["tests"]["blended-alternating-old"]
        self.assertAlmostEqual(m["gain"], 0.20)
        self.assertTrue(m["passed"])
        self.assertFalse(m["kept_flight"])
        self.assertFalse(m["joint"])
        self.assertTrue(study["tests"]["alternating-lag-reversal"]["joint"])
        self.assertFalse(study["tests"]["blended-alternating-reversal"]["passed"])
        self.assertAlmostEqual(study["tests"]["blended-alternating-reversal"]["gain"], -0.17)
        self.assertEqual(study["below"]["reversed"], ["tray"])
        self.assertEqual(study["below"]["blended"], [])
        self.assertIn("Blended − Alternating", report.results(study))
        with self.assertRaises(ValueError):
            report.summarize(data, air[:-1])
        with self.assertRaises(ValueError):
            report.summarize(data | {"values": data["values"][:11]}, air)

    def test_constant_multiplier_controls_for_total_nominal_rate(self):
        steps = coverage.UPDATES
        x = np.arange(steps)
        original = 0.0007 * (0.55 + 0.45 * np.cos(np.pi * x / steps))
        ramp, matched = (np.asarray(coverage.restart_multipliers(k, steps)) for k in coverage.RESTARTS)
        np.testing.assert_array_equal(ramp, np.minimum((x + 1) / 128, 1))
        np.testing.assert_array_equal(matched, np.full_like(matched, matched[0]))
        self.assertGreater(matched[0], 0.85)
        self.assertLess(matched[0], 0.95)
        self.assertAlmostEqual(float(ramp @ original), float(matched @ original), places=14)
        for args in (("ramped", 127), ("lag", 1024)):
            with self.assertRaises(ValueError):
                coverage.restart_multipliers(*args)

    @skipUnless(find_spec("torch"), "Requires the training environment")
    def test_trainer_changes_rate_only_after_the_first_gradient(self):
        import contextlib
        import io
        from unittest.mock import patch

        import torch

        from lab.continual.loop import train

        cfg = replace(coverage.schedule("lag", 1240), updates=128, steps=8, batch=6, stream=1729441)
        initial = {}
        actual = {}
        step = torch.optim.AdamW.step

        def tap(optimizer, *args, **kwargs):
            params = optimizer.param_groups[0]
            actual[k].append(params["lr"])
            if k not in initial:
                initial[k] = torch.cat([p.grad.ravel() for p in params["params"]]).clone()
            return step(optimizer, *args, **kwargs)

        with (
            TemporaryDirectory() as tmp,
            torch.random.fork_rng(devices=[]),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(torch.optim.AdamW, "step", tap),
        ):
            for k in ("lag", *coverage.RESTARTS):
                actual[k] = []
                train.fit(
                    cfg,
                    Path(tmp) / k,
                    device="cpu",
                    graph=False,
                    report=8,
                    stop=8,
                    initial=coverage.path("parent", 1240),
                    record_clipping=True,
                    coverage=coverage.setting(k),
                )
                self.assertTrue(torch.equal(initial[k], initial["lag"]))
        for k in coverage.RESTARTS:
            expected = np.array(actual["lag"]) * coverage.restart_multipliers(k, cfg.updates)[:8]
            np.testing.assert_array_equal(actual[k], expected)

    @skipUnless(find_spec("torch"), "Requires the training environment")
    def test_rolling_pair_and_optimizer_survive_an_interruption(self):
        import contextlib
        import io

        import torch

        from lab.continual.loop import train

        # Keep the whole sequence of layouts, including a change at the resume point.
        cfg = replace(coverage.schedule("lag", 1240), updates=16, steps=8, batch=6, stream=1729440)
        args = {
            "device": "cpu",
            "graph": False,
            "report": 8,
            "initial": coverage.path("parent", 1240),
            "resume": True,
            "record_clipping": True,
            "coverage": coverage.setting("blended"),
        }
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
            train.fit(cfg, Path(tmp) / "direct", **args)
            train.fit(cfg, Path(tmp) / "split", stop=8, **args)
            with self.assertRaises(ValueError):
                train.fit(cfg, Path(tmp) / "split", **(args | {"coverage": coverage.setting("alternating")}))
            train.fit(cfg, Path(tmp) / "split", **args)
            a, b = (Path(tmp) / d / "step-16.npz" for d in ("direct", "split"))
            self.assertEqual(a.read_bytes(), b.read_bytes())
