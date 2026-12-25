"""Synthetic coverage transfer archives. No simulator or trained files required."""

import json
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

from lab.continual.loop import coverage_transfer as study


class CoverageTransfer(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(study, "ROOT", root / "coverage-transfer"))
        self.enterContext(patch.object(study.cohort, "FOLDER", root))
        self.enterContext(patch.object(study.coverage, "path", lambda k, i: root / f"{k}-{i}"))
        self.fits = study.coverage.FITS
        self.i = self.fits[0]
        self.variant = next(k for k in study.coverage.ALL if k != "parent")
        for case, i in product(study.coverage.ALL, self.fits):
            study.coverage.path(case, i).write_text(f"{case}-{i}")
        self.addCleanup(study._network.cache_clear)

    def fixture(self, suite, i):
        meta = study.identity(suite, i)
        shape = (len(study.CASES), len(meta["tasks"]), 2, 8)
        values = np.full((*shape, 4), 0.25)
        values[0, ..., 2] = 0
        return {**meta, "values": values, "initial": np.full(shape, "a" * 64), "actions": np.full(shape, "b" * 64)}

    def test_registration_and_source_identities(self):
        self.assertEqual(self.fits, tuple(range(1240, 1252)))
        self.assertEqual(study.CASES, ("idle", *study.coverage.ALL))
        self.assertEqual(len(set(study.CASES)), len(study.CASES))
        self.assertIn("parent", study.CASES)
        self.assertTrue(set(study.coverage.ALL).isdisjoint(("rank", "rank40", "random")))
        for suite, first, tasks in (("standard", 1310000, 14), ("large", 1320000, 6)):
            draws = [s for i in self.fits for s in study.starts(suite, i)]
            self.assertEqual(draws, list(range(first, first + 8 * len(self.fits))))
            meta = study.identity(suite, self.i)
            self.assertEqual(meta["cases"], study.CASES)
            self.assertEqual(meta["sources"][0], study.archive.digest(study.external.__file__))
            for case, sha in zip(study.coverage.ALL, meta["sources"][1:], strict=True):
                self.assertEqual(sha, study.archive.digest(study.coverage.path(case, self.i)))
            self.assertEqual((meta["delays"], meta["clock_ms"], meta["windows"]), ((0, 40), 40, 100))
            self.assertEqual(len(meta["tasks"]), tasks)
            self.assertEqual("interfaces" in meta, suite == "large")
        for suite, fit in (("bad", self.i), ("large", -1)):
            with self.assertRaises(ValueError):
                study.path(suite, fit)

    def test_invalid_zero_control_cannot_publish_and_a_valid_interruption_can_resume(self):
        suite = "large"
        target = study.path(suite, self.i)
        pending = target.with_suffix(".pending")
        data = self.fixture(suite, self.i)

        def faulty(pool, output, *args, **kwargs):
            data["values"][0, ..., 2] = 0.1
            study.archive.output(output, **data)

        with patch.object(study.paired_transfer, "measure", side_effect=faulty) as collect:
            with self.assertRaisesRegex(ValueError, "zero motor"):
                study.measure(None, suite, self.i, resume=False, replay=False)
            self.assertFalse(target.exists())
            self.assertFalse(pending.exists())
            data["values"][0, ..., 2] = 0
            study.archive.output(pending, **data)
            study.measure(None, suite, self.i, resume=True, replay=False)
            self.assertEqual(collect.call_count, 1)
            self.assertFalse(pending.exists())
            np.testing.assert_array_equal(study.read(suite, self.i)["values"], data["values"])

    def test_rejects_mismatched_metadata_rank_nonfinite_and_nonzero_idle(self):
        for suite in study.SUITES:
            data = self.fixture(suite, self.i)
            target = study.path(suite, self.i)

            def rejects(field, value, *, suite=suite, target=target, data=data):
                study.archive.output(target, **{**data, field: value})
                with self.subTest(suite=suite, field=field), self.assertRaises(ValueError):
                    study.read(suite, self.i)

            for field in ("seeds", "cases", "sources", "tasks", "delays"):
                rejects(field, data[field][::-1])
            rejects("version", ())
            rejects("seeds", np.asarray(data["seeds"], dtype=float))
            rejects("values", data["values"].reshape(-1, 4))
            rejects("values", data["values"].astype(np.float32))
            rejects("initial", data["initial"][:-1])
            rejects("actions", np.full_like(data["actions"], "x" * 64))
            for field, ix, value in (
                ("initial", (1, 0, 0, 2), "c" * 64),
                ("initial", (0, 1, 1, 7), "c" * 64),
                ("actions", (0, 1, 1, 7), "c" * 64),
                ("values", (1, 0, 0, 0, 1), np.nan),
                ("values", (1, 0, 0, 0, 3), 0.1),
                ("values", (0, 0, slice(None), 0, 2), 1e-14),
                ("values", (0, 1, 1, 2, 3), 0.5),
            ):
                changed = data[field].copy()
                changed[ix] = value
                rejects(field, changed)

    def test_idle_uses_no_network_and_each_checkpoint_is_verified(self):
        with patch.object(study.coverage, "model", return_value=SimpleNamespace(count=101640)) as model:
            self.assertIsNone(study._network("idle", self.i, study.archive.digest(study.external.__file__)))
            with self.assertRaisesRegex(ValueError, "implementation"):
                study._network("idle", self.i, "bad")
            model.assert_not_called()
            sha = study.archive.digest(study.coverage.path("parent", self.i))
            self.assertEqual(study._network("parent", self.i, sha).count, 101640)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study._network("parent", self.i, "bad")
            study._network.cache_clear()
            model.return_value = SimpleNamespace(count=34)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study._network("parent", self.i, sha)

    def test_both_delays_replay_resume_and_tape_verification_on_synthetic_starts(self):
        suite = "large"
        self.enterContext(patch.dict(study.SUITES, {suite: (study.unseen, 9913200)}))
        self.enterContext(patch.object(study.coverage, "model", return_value=SimpleNamespace(count=101640)))
        pool = SimpleNamespace(map=map)
        seen = []

        def fake(task, seed, delay, case, net):
            seen.append((case, task, delay, seed))
            start = study.external.fingerprint([seed, study.unseen.TASKS.index(task)])
            if case == "idle":
                self.assertIsNone(net)
                body = SimpleNamespace(motors=4, initial=start, commands=[], reward=[])

                def send(u):
                    body.commands.append(u)
                    body.reward.append(0.5)

                body.send = send
                row = study.external.drive(body, case, net, seed)
                np.testing.assert_array_equal(body.commands, np.zeros((200, 4)))
                return row
            self.assertEqual(net.count, 101640)
            score = study.CASES.index(case) / len(study.CASES)
            return (score, score, delay / 40, score), start, study.external.fingerprint([score, delay, seed])

        self.enterContext(patch.object(study.external, "episode", side_effect=fake))
        expected = list(product(study.CASES, study.unseen.TASKS, (0, 40), range(9913200, 9913208)))
        for resume, replay in ((False, False), (True, False), (False, True)):
            seen.clear()
            study.measure(pool, suite, self.i, resume=resume, replay=replay)
            self.assertEqual(seen, [] if resume else expected)
        with self.assertRaises(FileExistsError):
            study.measure(pool, suite, self.i, resume=False, replay=False)
        data = study.read(suite, self.i)
        self.assertTrue(np.all(data["values"][0, ..., 2] == 0))
        self.assertTrue(np.all(data["values"][0, ..., 0] == 0.5))
        data["actions"][-1, -1, -1, -1] = "a" * 64
        study.archive.output(study.path(suite, self.i), **data)
        with self.assertRaises(AssertionError):
            study.measure(pool, suite, self.i, resume=False, replay=True)
        data["values"][0, ..., 2] = 0.1
        study.archive.output(study.path(suite, self.i), **data)
        with self.assertRaisesRegex(ValueError, "zero motor"):
            study.measure(pool, suite, self.i, resume=True, replay=False)

    def test_task_and_domain_votes_block_pairing_and_descriptive_intervals(self):
        n = len(self.fits)
        for suite, (benchmark, _) in study.SUITES.items():
            values = np.zeros((n, *self.fixture(suite, self.i)["values"].shape))
            domain = "cartpole" if suite == "standard" else "fish"
            first = next(j for j, (d, _) in enumerate(benchmark.TASKS) if d == domain)
            x = np.arange(n) / n
            values[:, study.CASES.index(self.variant), first, :, :, :] = x[:, None, None, None]
            values[:, study.CASES.index("parent"), first] = 0.5
            result = study.summarize(suite, values)
            v = result["records"][self.variant]
            self.assertAlmostEqual(v["mean"], x.mean() / len(benchmark.TASKS))
            self.assertAlmostEqual(v["tasks"][first], x.mean())
            per_domain = sum(d == domain for d, _ in benchmark.TASKS) * len(benchmark.DOMAINS)
            self.assertAlmostEqual(v["equal_domains"], x.mean() / per_domain)
            comparisons = result["comparisons"]
            self.assertEqual(set(comparisons), {f"{k}-{ref}" for k, ref in study.PAIRS})
            for ref, baseline in (("idle", 0), ("parent", 0.5)):
                for field, weight in (("domains", per_domain), ("tasks", len(benchmark.TASKS))):
                    delta = (x - baseline) / weight
                    test = comparisons[self.variant + "-" + ref][field]
                    self.assertEqual(set(test), {"low", "high", "gain", "blocks", "positive", "negative"})
                    np.testing.assert_allclose(test["blocks"], delta, atol=1e-14)
                    self.assertEqual(test["positive"], int((delta > 0).sum()))
                    draws = np.random.default_rng(12009).integers(n, size=(20000, n))
                    bounds = np.quantile(delta[draws].mean(axis=1), (0.025, 0.975))
                    np.testing.assert_allclose([test["low"], test["high"]], bounds, atol=1e-14)
            with self.assertRaises(ValueError):
                study.summarize(suite, values[:, :, :, 0])
            values[-1, -1, -1, -1, -1, -1] = np.inf
            with self.assertRaises(ValueError):
                study.summarize(suite, values)

    def test_all_tasks_survive_portable_report_and_unrelated_files_are_ignored(self):
        for suite, i in product(study.SUITES, self.fits):
            study.archive.output(study.path(suite, i), **self.fixture(suite, i))
        study.archive.output(study.cohort.FOLDER / "another-test" / "ignored.npz")
        manifest = study.validate()
        self.assertEqual(len(manifest), 2 * len(self.fits))
        self.assertTrue(all(k.startswith("coverage-transfer/") for k in manifest))
        original = study.summary()
        portable = json.loads(json.dumps(original, allow_nan=False, sort_keys=True))
        text = study.results(portable)
        self.assertEqual(text, study.results(original))
        for label in (
            "Zero commands",
            "Equal tasks",
            "Equal domains",
            "Acrobot · Swingup sparse",
            "Manipulator · Bring ball",
        ):
            self.assertIn(label, text)
        for benchmark, _ in study.SUITES.values():
            self.assertEqual(len(benchmark.TASKS), len(set(benchmark.TASKS)))
        self.assertEqual(len([s for s in text.splitlines() if s.startswith("| ") and " · " in s]), 20)
        del portable["standard"]["comparisons"]["parent-idle"]
        with self.assertRaisesRegex(ValueError, "comparisons"):
            study.results(portable)
        study.archive.output(study.ROOT / "nested" / "unexpected.npz")
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_cli_checks_before_spawning_workers_and_selects_both_suites(self):
        env = self.enterContext(patch.object(study.unseen, "environment"))
        pool = self.enterContext(patch.object(study, "ProcessPoolExecutor"))
        measure = self.enterContext(patch.object(study, "measure"))
        self.enterContext(patch("sys.stderr", StringIO()))
        for args in (["--jobs", "0"], ["--resume"], ["--fits", str(self.i), str(self.i)], ["--fits", "-1"]):
            with self.assertRaises(SystemExit):
                study.main(["--replay", *args])
        env.assert_not_called()
        pool.assert_not_called()
        for mode, flags in (("--replay", []), ("--evaluate", ["--resume"])):
            measure.reset_mock()
            study.main([mode, *flags, "--fits", str(self.i), "--jobs", "2"])
            pool.assert_called_with(max_workers=2)
            worker = pool.return_value.__enter__.return_value
            expected = [call(worker, k, self.i, resume=bool(flags), replay=not flags) for k in ("standard", "large")]
            self.assertEqual(measure.call_args_list, expected)
        self.assertEqual(env.call_count, 2)
