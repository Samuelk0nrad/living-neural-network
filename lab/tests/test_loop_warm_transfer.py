"""Warm-up transfer protocol and replay tests using synthetic visits only."""

import json
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

from lab.continual.loop import warm_transfer as study


class WarmTransfer(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(study, "ROOT", root / "warm-transfer"))
        self.enterContext(patch.object(study.cohort, "FOLDER", root))
        self.enterContext(patch.object(study.warmup, "path", lambda case, i, stage: root / f"{case}-{i}-{stage}"))
        for case, i in product(study.CASES, study.warmup.FITS):
            study.warmup.path(case, i, "online").write_text(f"{case}-{i}")
        self.addCleanup(study._network.cache_clear)

    def fixture(self, suite, i=1240):
        meta = study.identity(suite, i)
        shape = (6, len(meta["tasks"]), 2, 8)
        return {
            **meta,
            "values": np.full((*shape, 4), 0.25),
            "initial": np.full(shape, "a" * 64),
            "actions": np.full(shape, "b" * 64),
        }

    def test_only_final_sources_and_disjoint_matched_draws(self):
        self.assertEqual(study.warmup.FITS, tuple(range(1240, 1252)))
        self.assertEqual(study.CASES, ("sequential", "joint", "freeze", "ramp", "rehearse", "joint_rehearse"))
        for suite, first, n in (("standard", 1160000, 14), ("large", 1161000, 6)):
            draws = [s for i in study.warmup.FITS for s in study.starts(suite, i)]
            self.assertEqual(draws, list(range(first, first + 96)))
            meta = study.identity(suite, 1241)
            self.assertEqual(meta["stage"], "online")
            self.assertEqual(meta["seeds"], tuple(draws[8:16]))
            self.assertEqual(len(meta["tasks"]), n)
            self.assertEqual((meta["delays"], meta["clock_ms"], meta["windows"]), ((0, 40), 40, 100))
            self.assertEqual("interfaces" in meta, suite == "large")
        for suite, i in (("other", 1240), ("large", 1252)):
            with self.assertRaises(ValueError):
                study.path(suite, i)

    def test_rejects_mismatched_metadata_fingerprints_and_impossible_scores(self):
        for suite in study.SUITES:
            data = self.fixture(suite)
            study.check(suite, 1240, data)
            for idx in ((1, 0, 0, 2), (0, 1, 1, 7)):
                altered = data["initial"].copy()
                altered[idx] = "c" * 64
                with self.assertRaisesRegex(ValueError, "Initial state"):
                    study.check(suite, 1240, {**data, "initial": altered})
            for key, value in (
                ("tasks", data["tasks"][::-1]),
                ("cases", data["cases"][::-1]),
                ("sources", data["sources"][::-1]),
                ("stage", "goals"),
                ("seeds", np.asarray(data["seeds"], dtype=float)),
                ("seeds", data["seeds"][::-1]),
                ("delays", (0, 0)),
                ("version", ()),
                ("clock_ms", 80),
                ("interfaces", ()),
                ("actions", np.full_like(data["actions"], "g" * 64)),
                ("initial", data["initial"][:-1]),
                ("values", data["values"].astype(np.float32)),
            ):
                with self.subTest(suite=suite, field=key), self.assertRaises(ValueError):
                    study.check(suite, 1240, {**data, key: value})
            for j, value in enumerate((0.4, 0.8, np.nan, 0.1)):
                scores = data["values"].copy()
                scores[0, 0, 0, 0, j] = value
                with self.assertRaises(ValueError):
                    study.check(suite, 1240, {**data, "values": scores})

    def test_worker_checks_source_file_and_model_size(self):
        case, i = "freeze", 1240
        sha = study.archive.digest(study.warmup.path(case, i, "online"))
        with patch.object(study.warmup, "model", return_value=SimpleNamespace(count=101640)) as model:
            with self.assertRaises(ValueError):
                study._network(case, i, "0" * 64)
            self.assertEqual(study._network(case, i, sha).count, 101640)
            model.assert_called_with(case, i, "online")
        study._network.cache_clear()
        with (
            patch.object(study.warmup, "model", return_value=SimpleNamespace(count=9999)),
            self.assertRaises(ValueError),
        ):
            study._network(case, i, sha)

    def test_ordered_visits_resume_and_exact_replay_on_other_seeds(self):
        suite = "large"
        self.enterContext(patch.dict(study.SUITES, {suite: (study.unseen, 9116700)}))
        self.enterContext(patch.object(study, "_network", lambda case, i, sha: case))
        pool = SimpleNamespace(map=map)
        seen = []

        def fake(task, seed, delay, case, net):
            self.assertEqual(case, net)
            seen.append((case, task, delay, seed))
            score = (study.CASES.index(case) + 1) / 8
            start = study.external.fingerprint([seed, study.unseen.TASKS.index(task)])
            return (score, score, delay / 40, score), start, study.external.fingerprint([score, delay, seed])

        self.enterContext(patch.object(study.external, "episode", side_effect=fake))
        expected = list(product(study.CASES, study.unseen.TASKS, (0, 40), range(9116700, 9116708)))
        for resume, replay in ((False, False), (True, False), (False, True)):
            seen.clear()
            study.measure(pool, suite, 1240, resume=resume, replay=replay)
            self.assertEqual(seen, [] if resume else expected)
        with self.assertRaises(FileExistsError):
            study.measure(pool, suite, 1240, resume=False, replay=False)
        data = study.read(suite, 1240)
        np.testing.assert_array_equal(data["values"][:, 2, 0, 1, 0], np.arange(1, 7) / 8)
        self.assertEqual(data["values"][0, 1, 1, 0, 2], 1.0)
        data["actions"][-1, -1, -1, -1] = "a" * 64
        study.archive.output(study.path(suite, 1240), **data)
        with self.assertRaises(AssertionError):
            study.measure(pool, suite, 1240, resume=False, replay=True)
        study.warmup.path("rehearse", 1240, "online").write_text("another source")
        with self.assertRaises(ValueError):
            study.measure(pool, suite, 1240, resume=True, replay=False)

    def test_all_contrasts_and_interaction_pair_before_resampling(self):
        for suite in study.SUITES:
            values = np.zeros((12, *self.fixture(suite)["values"].shape))
            x = np.arange(12) / 32
            values[:, :4] = np.array([0.125, 0.25, 0.375, 0.5])[:, None, None, None, None]
            values[:, 4] = (0.25 + 2 * x)[:, None, None, None, None]
            values[:, 5] = (0.375 + x)[:, None, None, None, None]
            tests = study.summarize(suite, values)["tests"]
            expected = {
                "freeze-joint": 0.125,
                "ramp-joint": 0.25,
                "joint-sequential": 0.125,
                "rehearse-joint_rehearse": x - 0.125,
                "joint_rehearse-joint": 0.125 + x,
                "rehearse-freeze": 2 * x - 0.125,
                "rehearse-joint": 2 * x,
                "interaction": x - 0.25,
            }
            self.assertEqual(set(tests), set(expected))
            for key, effect in expected.items():
                np.testing.assert_allclose(tests[key]["blocks"], effect, atol=1e-14)
                self.assertNotIn("p", tests[key])
            lo, hi = np.quantile((x - 0.25)[study.statistics.DRAWS].mean(axis=1), [0.025, 0.975])
            self.assertAlmostEqual(tests["interaction"]["low"], lo)
            self.assertAlmostEqual(tests["interaction"]["high"], hi)
            with self.assertRaises(ValueError):
                study.summarize(suite, values[:-1])

    def test_domain_and_task_weights_and_single_domain_sensitivity(self):
        for suite, (benchmark, _) in study.SUITES.items():
            values = np.zeros((12, *self.fixture(suite)["values"].shape))
            domain = "cartpole" if suite == "standard" else "fish"
            first = next(j for j, (d, _) in enumerate(benchmark.TASKS) if d == domain)
            values[:, 2, first] = 1
            row = study.summarize(suite, values)
            delta = row["tests"]["freeze-joint"]
            self.assertEqual(delta["tasks"][first], 1)
            self.assertEqual(delta["omit"][domain], 0)
            self.assertAlmostEqual(row["records"]["freeze"]["equal_tasks"], 1 / len(benchmark.TASKS))
            change = 1 / sum(d == domain for d, _ in benchmark.TASKS)
            self.assertAlmostEqual(delta["domains"][domain], change)
            self.assertAlmostEqual(delta["gain"], change / len(benchmark.DOMAINS))

    def test_portable_report_and_isolated_inventory(self):
        for suite, i in product(study.SUITES, study.warmup.FITS):
            study.archive.output(study.path(suite, i), **self.fixture(suite, i))
        study.archive.output(study.cohort.FOLDER / "duration-transfer" / "unrelated.npz")
        manifest = study.validate()
        self.assertEqual(len(manifest), 24)
        self.assertTrue(all(k.startswith("warm-transfer/") for k in manifest))
        original = study.summary()
        report = json.loads(json.dumps(original, allow_nan=False, sort_keys=True))
        text = study.results(report)
        self.assertEqual(text, study.results(original))
        self.assertEqual(text.count("| Interaction |"), 2)
        self.assertIn("warm-transfer-design.md", text)
        self.assertIn("Omit one domain", text)
        self.assertIn("Acrobot · Swingup sparse", text)
        self.assertIn("Manipulator · Bring ball", text)
        del report["standard"]["tests"]["interaction"]
        with self.assertRaisesRegex(ValueError, "comparisons"):
            study.results(report)
        study.archive.output(study.ROOT / "nested" / "unexpected.npz")
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_cli_selects_both_suites_and_checks_before_workers(self):
        env = self.enterContext(patch.object(study.unseen, "environment"))
        pool = self.enterContext(patch.object(study, "ProcessPoolExecutor"))
        measure = self.enterContext(patch.object(study, "measure"))
        self.enterContext(patch("sys.stderr", StringIO()))
        for arguments in (["--jobs", "0"], ["--resume"], ["--fits", "1240", "1240"], ["--fits", "1252"]):
            with self.assertRaises(SystemExit):
                study.main(["--replay", *arguments])
        env.assert_not_called()
        pool.assert_not_called()
        for mode, flags in (("--replay", []), ("--evaluate", ["--resume"])):
            measure.reset_mock()
            study.main([mode, *flags, "--fits", "1241", "1246", "--jobs", "2"])
            pool.assert_called_with(max_workers=2)
            worker = pool.return_value.__enter__.return_value
            expected = [
                call(worker, key, i, resume=bool(flags), replay=not flags)
                for i, key in product((1241, 1246), ("standard", "large"))
            ]
            self.assertEqual(measure.call_args_list, expected)
        self.assertEqual(env.call_count, 2)
