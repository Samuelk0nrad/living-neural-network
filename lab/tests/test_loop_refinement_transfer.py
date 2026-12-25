"""Verify the second external study with synthetic checkpoints and visits only."""

import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

from lab.continual.loop import coverage_transfer as transfer


class RefinementTransfer(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(transfer, "ROOT", root / "coverage-transfer"))
        self.enterContext(patch.object(transfer, "REFINEMENT_ROOT", root / "refinement-transfer"))
        self.enterContext(patch.object(transfer.cohort, "FOLDER", root))
        self.enterContext(patch.object(transfer.coverage, "path", lambda k, i: root / f"{k}-{i}"))
        self.fits = transfer.coverage.FITS
        self.cases = transfer.REFINEMENT_CASES
        for case, i in product(set(transfer.CASES[1:] + self.cases[1:] + ("gpu_lag", "gpu_focus")), self.fits):
            transfer.coverage.path(case, i).write_text(f"{case}-{i}")
        self.addCleanup(transfer._network.cache_clear)

    def test_registration_separates_checkpoints_and_draws(self):
        self.assertEqual(self.cases, ("idle", "parent", "lag", "focus", *transfer.coverage.FOLLOWUP))
        self.assertEqual(len(self.cases), 10)
        for suite, first in (("standard", 1410000), ("large", 1420000)):
            draws = []
            for i in self.fits:
                data = transfer.identity(suite, i, refinement=True)
                self.assertEqual(data["cases"], self.cases)
                self.assertEqual(data["delays"], (0, 40))
                self.assertEqual(data["tasks"], transfer.SUITES[suite][0].TASKS)
                self.assertEqual(data["sources"][0], transfer.archive.digest(transfer.external.__file__))
                for case, sha in zip(self.cases[1:], data["sources"][1:], strict=True):
                    key = "gpu_" + case if case in ("lag", "focus") else case
                    self.assertEqual(sha, transfer.archive.digest(transfer.coverage.path(key, i)))
                self.assertEqual(transfer.path(suite, i, refinement=True).parent, transfer.REFINEMENT_ROOT)
                self.assertNotEqual(transfer.path(suite, i, refinement=True), transfer.path(suite, i))
                self.assertTrue(set(data["seeds"]).isdisjoint(transfer.starts(suite, i)))
                draws.extend(data["seeds"])
            self.assertEqual(draws, list(range(first, first + 96)))

    def fixture(self, suite, i):
        data = transfer.identity(suite, i, refinement=True)
        shape = transfer.paired_transfer.dimensions(data)
        values = np.full((*shape, 4), 0.25)
        values[0, ..., 2] = 0
        values[..., 3] = 1
        # A gain on one task and one delay. Every start changes it differently.
        values[self.cases.index("varied"), 0, 1, :, 0] += (self.fits.index(i) + np.arange(8)) / 64
        return data | {"values": values, "initial": np.full(shape, "a" * 64), "actions": np.full(shape, "b" * 64)}

    def test_paired_contrast_includes_each_delay_start_and_task_once(self):
        for suite, i in product(transfer.SUITES, self.fits):
            transfer.archive.output(transfer.path(suite, i, refinement=True), **self.fixture(suite, i))
        transfer.archive.output(transfer.ROOT / "unrelated.npz")
        manifest = transfer.validate(refinement=True)
        self.assertEqual(len(manifest), 24)
        self.assertTrue(all(k.startswith("refinement-transfer/") for k in manifest))
        summary = transfer.summary(refinement=True)
        delta = (np.arange(12) + 3.5) / 64
        for suite, result in summary.items():
            nt = len(result["tasks"])
            row = result["records"]["varied"]
            both = np.full((12, nt, 2), 0.25)
            both[:, 0, 1] += delta
            np.testing.assert_array_equal(row["task_delay_blocks"], both)
            np.testing.assert_allclose(row["task_blocks"], both.mean(axis=2))
            np.testing.assert_allclose(row["delay_blocks"], both.mean(axis=1))
            np.testing.assert_allclose(row["task_margins"], both.mean(axis=0))
            np.testing.assert_allclose(row["blocks"], 0.25 + delta / (nt * 2))
            np.testing.assert_allclose(row["margins"], [0.25, 0.25 + delta.mean() / nt])
            self.assertAlmostEqual(row["mean"], 0.25 + delta.mean() / (nt * 2))
            contrast = result["comparisons"]["varied-preserve"]["tasks"]
            np.testing.assert_allclose(contrast["blocks"], delta / (nt * 2))
            self.assertEqual(contrast["positive"], 12)
            self.assertNotIn("adjusted", contrast)
            self.assertNotIn("passed", contrast)
        portable = json.loads(json.dumps(summary, allow_nan=False, sort_keys=True))
        report = transfer.results(portable, refinement=True)
        self.assertEqual(report, transfer.results(summary, refinement=True))
        self.assertIn("refinement-design.md", report)
        self.assertIn("Varied − Preserve", report)
        self.assertIn("| Acrobot · Swingup | 0 ms |", report)
        self.assertIn("| Manipulator · Bring ball | 40 ms |", report)
        with self.assertRaises(ValueError):
            transfer.results(summary)
        transfer.coverage.path("preserve", self.fits[-1]).write_text("different weights")
        with self.assertRaises(ValueError):
            transfer.validate(refinement=True)

    def test_measure_resume_and_replay_bind_the_same_controller_to_every_start(self):
        suite = "large"
        i = self.fits[0]
        self.enterContext(patch.dict(transfer.REFINEMENT_STARTS, {suite: 9986210}))
        self.enterContext(patch.object(transfer.coverage, "model", return_value=SimpleNamespace(count=101640)))
        pool = SimpleNamespace(map=map)
        received = []

        def fake(task, seed, delay, case, net):
            received.append((case, task, delay, seed))
            self.assertEqual(net is None, case == "idle")
            idx = self.cases.index(case)
            power = 0 if idx == 0 else delay / 40
            score = idx / len(self.cases)
            return (
                (score, score, power, score),
                transfer.external.fingerprint([seed]),
                transfer.external.fingerprint([idx, power, seed]),
            )

        self.enterContext(patch.object(transfer.external, "episode", side_effect=fake))
        calls = list(product(self.cases, transfer.unseen.TASKS, (0, 40), range(9986210, 9986218)))
        for resume, replay in ((False, False), (True, False), (False, True)):
            received.clear()
            transfer.measure(pool, suite, i, resume=resume, replay=replay, refinement=True)
            self.assertEqual(received, [] if resume else calls)
        self.assertFalse(transfer.path(suite, i).exists())
        target = transfer.path(suite, i, refinement=True)
        data = transfer.read(suite, i, refinement=True)
        data["actions"][-1, -1, -1, -1] = "d" * 64
        transfer.archive.output(target, **data)
        with self.assertRaises(AssertionError):
            transfer.measure(pool, suite, i, resume=False, replay=True, refinement=True)
        data["seeds"] = transfer.starts(suite, i)
        transfer.archive.output(target, **data)
        with self.assertRaises(ValueError):
            transfer.measure(pool, suite, i, resume=True, replay=False, refinement=True)

    def test_cli_selects_only_refinement_visits(self):
        self.enterContext(patch.object(transfer.unseen, "environment"))
        pool = self.enterContext(patch.object(transfer, "ProcessPoolExecutor"))
        measure = self.enterContext(patch.object(transfer, "measure"))
        transfer.main(["--fits", "1241", "--evaluate", "--resume", "--refinement", "--jobs", "1"])
        worker = pool.return_value.__enter__.return_value
        expected = [call(worker, s, 1241, resume=True, replay=False, refinement=True) for s in ("standard", "large")]
        self.assertEqual(measure.call_args_list, expected)
