"""Pairing, replay and summaries for duration transfer, without the simulator dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import duration_transfer as study


class DurationTransfer(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(study, "ROOT", root / "trials"))
        self.enterContext(patch.object(study, "FREQUENCY_ROOT", root / "frequency-transfer"))
        self.enterContext(patch.object(study.cohort, "FOLDER", root))
        self.enterContext(patch.object(study.duration, "path", lambda case, i: root / case))
        for case in {*study.CASES, *study.duration.FREQUENCY}:
            (root / case).write_text(case)

    def fixture(self, suite, i=1240, *, frequency=False):
        data = study.identity(suite, i, frequency=frequency)
        shape = (len(data["cases"]), len(data["tasks"]), 2, 8)
        return {
            **data,
            "values": np.full((*shape, 4), 0.3),
            "actions": np.full(shape, "c" * 64),
            "initial": np.full(shape, "a" * 64),
        }

    def test_disjoint_seeds_complete_controller_set_and_clock(self):
        self.assertEqual(study.duration.FITS, tuple(range(1240, 1252)))
        self.assertEqual(study.CASES, ("short", "long", "short_visible", "short_mixed", "long_visible", "long_mixed"))
        for suite, first, n in (("standard", 1080000, 14), ("large", 1081000, 6)):
            self.assertEqual(
                [s for i in study.duration.FITS for s in study.starts(suite, i)], list(range(first, first + 96))
            )
            meta = study.identity(suite, 1240)
            self.assertEqual(len(meta["tasks"]), n)
            self.assertEqual(meta["delays"], (0, 40))
            self.assertEqual((meta["clock_ms"], meta["windows"]), (40, 100))
        with self.assertRaises(ValueError):
            study.path("large", 1252)

    def test_checks_every_controller_delay_digest_and_reward_identity(self):
        for suite in study.SUITES:
            data = self.fixture(suite)
            study.check(suite, 1240, data)
            for idx in ((1, 1, 0, 5), (5, 0, 1, 3)):
                altered = data["initial"].copy()
                altered[idx] = "d" * 64
                with self.assertRaisesRegex(ValueError, "Initial state"):
                    study.check(suite, 1240, {**data, "initial": altered})
            for key, value in (
                ("cases", data["cases"][::-1]),
                ("seeds", data["seeds"][::-1]),
                ("seeds", np.asarray(data["seeds"], dtype=float)),
                ("windows", 99),
                ("sources", data["sources"][::-1]),
                ("actions", np.full_like(data["actions"], "g" * 64)),
                ("values", data["values"].astype(np.float32)),
            ):
                with self.assertRaises(ValueError):
                    study.check(suite, 1240, {**data, key: value})
            for measure, x in enumerate((0.5, 0.8, np.nan, 0.1)):
                scores = data["values"].copy()
                scores[0, 0, 0, 0, measure] = x
                with self.assertRaises(ValueError):
                    study.check(suite, 1240, {**data, "values": scores})

    def test_worker_verifies_size_and_exact_source(self):
        digest = study.identity("large", 1240)["sources"][0]
        self.addCleanup(study._network.cache_clear)
        with (
            patch.object(study.duration, "model", return_value=SimpleNamespace(count=399880)),
            self.assertRaises(ValueError),
        ):
            study._network("short", 1240, digest)
        with patch.object(study.duration, "model", return_value=SimpleNamespace(count=101640)):
            with self.assertRaises(ValueError):
                study._network("short", 1240, "0" * 64)
            self.assertEqual(study._network("short", 1240, digest).count, 101640)

    def test_evaluate_resume_and_exact_replay(self):
        suite = "large"
        self.enterContext(patch.dict(study.SUITES, {suite: (study.unseen, 2124000)}))
        pool = SimpleNamespace(map=map)
        self.enterContext(patch.object(study, "_network", lambda case, i, source: case))

        def fake_episode(task, seed, delay, case, net):
            self.assertEqual(case, net)
            value = (study.CASES.index(case) + 1) / 10
            fingerprint = study.external.fingerprint([seed, study.unseen.TASKS.index(task)])
            return (value, value, delay / 40, value), fingerprint, study.external.fingerprint([value, seed, delay])

        episode = self.enterContext(patch.object(study.external, "episode", side_effect=fake_episode))
        study.measure(pool, suite, 1240, resume=False, replay=False)
        study.measure(pool, suite, 1240, resume=True, replay=False)
        self.assertEqual(episode.call_count, 6 * 6 * 2 * 8)
        with self.assertRaises(FileExistsError):
            study.measure(pool, suite, 1240, resume=False, replay=False)
        study.measure(pool, suite, 1240, resume=False, replay=True)
        data = study.read(suite, 1240)
        np.testing.assert_array_equal(data["values"][:, 1, 0, 1, 0], np.arange(1, 7) / 10)
        self.assertEqual(data["values"][1, 0, 1, 0, 2], 1.0)
        data["actions"][-1, -1, -1, -1] = "a" * 64
        study.archive.output(study.path(suite, 1240), **data)
        with self.assertRaises(AssertionError):
            study.measure(pool, suite, 1240, resume=False, replay=True)
        study.duration.path("long_mixed", 1240).write_text("different file")
        with self.assertRaises(ValueError):
            study.measure(pool, suite, 1240, resume=True, replay=False)

    def test_each_domain_counts_once_and_interaction_is_paired_before_resampling(self):
        summaries = {}
        for suite, (benchmark, _) in study.SUITES.items():
            a = np.zeros((12, *self.fixture(suite)["values"].shape))
            for name in benchmark.DOMAINS:
                v = a.copy()
                for j, (d, _) in enumerate(benchmark.TASKS):
                    if d == name:
                        v[:, 0, j] = 1
                self.assertAlmostEqual(benchmark.summarize(v[:, 0])["mean"], 1 / len(benchmark.DOMAINS))
            a[:, 2:5] = np.array([0.2, 0.3, 0.4])[:, None, None, None, None]
            a[:, 5] = np.arange(12)[:, None, None, None, None] / 16
            summaries[suite] = study.summarize(suite, a)
            tests = summaries[suite]["tests"]
            x = np.arange(12) / 16 - 0.5
            np.testing.assert_allclose(tests["interaction"]["blocks"], x, atol=1e-14)
            lo, hi = np.quantile(x[study.statistics.DRAWS].mean(axis=1), [0.025, 0.975])
            self.assertAlmostEqual(tests["interaction"]["low"], lo)
            self.assertAlmostEqual(tests["interaction"]["high"], hi)
            self.assertAlmostEqual(tests["long_mixed-short_mixed"]["gain"], x.mean() + 0.2)
            with self.assertRaises(ValueError):
                study.summarize(suite, a[:-1])
        report = study.results(summaries)
        self.assertEqual(report.count("| Interaction |"), 2)

    def test_archive_inventory(self):
        for suite in study.SUITES:
            for i in study.duration.FITS:
                study.archive.output(study.path(suite, i), **self.fixture(suite, i))
        self.assertEqual(len(study.validate()), 24)
        self.assertEqual(set(study.summary()), set(study.SUITES))
        study.archive.output(study.ROOT / "unexpected.npz")
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_frequency_uses_distinct_starts_checkpoints_and_storage(self):
        cases = ("short", "long", "short_mixed", "short_changing", "long_mixed", "long_changing")
        for suite, first in (("standard", 1110000), ("large", 1111000)):
            starts = [s for i in study.duration.FITS for s in study.starts(suite, i, frequency=True)]
            self.assertEqual(starts, list(range(first, first + 96)))
            self.assertNotEqual(study.path(suite, 1240), study.path(suite, 1240, frequency=True))
            fresh = self.fixture(suite, frequency=True)
            self.assertEqual(fresh["cases"], cases)
            study.check(suite, 1240, fresh, frequency=True)
            with self.assertRaises(ValueError):
                study.check(suite, 1240, fresh)
            with self.assertRaises(ValueError):
                study.check(suite, 1240, self.fixture(suite), frequency=True)
            with self.assertRaises(ValueError):
                study.check(suite, 1240, {**fresh, "seeds": study.starts(suite, 1240)}, frequency=True)

    def test_frequency_worker_keeps_followup_draws_on_replay(self):
        self.enterContext(patch.dict(study.FREQUENCY_STARTS, {"large": 2168000}))
        self.enterContext(patch.object(study, "_network", lambda case, i, source: case))
        pool = SimpleNamespace(map=map)
        seen = set()

        def fake_visit(task, seed, delay, case, net):
            self.assertEqual(case, net)
            seen.add((case, seed))
            return (
                (0.25, 0.25, 0.0, 0.25),
                study.external.fingerprint([seed]),
                study.external.fingerprint([seed, delay]),
            )

        self.enterContext(patch.object(study.external, "episode", side_effect=fake_visit))
        for resume, replay in ((False, False), (True, False), (False, True)):
            seen.clear()
            study.measure(pool, "large", 1240, resume=resume, replay=replay, frequency=True)
            expected = {(case, s) for case in study.duration.FREQUENCY for s in range(2168000, 2168008)}
            self.assertEqual(seen, set() if resume else expected)
        self.assertFalse(study.ROOT.exists())

    def test_frequency_summary_pairs_run_differences_without_pooling_other_experiments(self):
        for suite in study.SUITES:
            for block, i in enumerate(study.duration.FITS):
                data = self.fixture(suite, i, frequency=True)
                data["values"][:] = np.array([0.2, 0.25, 0.3, 0.34, 0.46, 0.35 + block / 40])[:, None, None, None, None]
                study.archive.output(study.path(suite, i, frequency=True), **data)
        study.archive.output(study.ROOT / "unrelated.npz")
        manifest = study.validate(frequency=True)
        self.assertEqual(len(manifest), 24)
        self.assertTrue(all(k.startswith("frequency-transfer/") for k in manifest))
        summaries = study.summary(frequency=True)
        for row in summaries.values():
            tests = row["tests"]
            x = 0.35 + np.arange(12) / 40
            for key, expected in {
                "long_changing-short_changing": x - 0.34,
                "long_changing-long_mixed": x - 0.46,
                "long_changing-long": x - 0.25,
                "interaction": (x - 0.46) - (0.34 - 0.3),
            }.items():
                np.testing.assert_allclose(tests[key]["blocks"], expected, atol=1e-14)
            self.assertNotIn("short_visible", row["records"])
        text = study.results(summaries, frequency=True)
        self.assertIn("frequency-transfer-design.md", text)
        self.assertIn("Changing advantage over Mixed", text)
        self.assertNotIn("Visible", text)
        with self.assertRaisesRegex(ValueError, "controller set"):
            study.results(summaries)
