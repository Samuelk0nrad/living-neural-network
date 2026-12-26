"""Synthetic, CPU-only checks of physics provenance, exact replay and paired inference."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

from lab.continual import loop
from lab.continual.loop import archive, capacity, cohort, policy, post, pretraining, statistics, streaming
from lab.continual.loop import pretrain_scale as study
from lab.continual.loop import pretrain_scale_results as results


def _checkpoint(file, cfg, step, *, initial=None, value=0.0):
    history = [[j, 0.125, 0, 0, 0, 0, 0] for j in range(512, step + 1, 512)]
    meta = {"recipe": asdict(cfg), "step": step, "history": history}
    if initial is not None:
        _, parent = policy.load(initial)
        meta["source"] = {"sha256": archive.digest(initial), "seed": cfg.seed, "step": parent["step"]}
    arrays = {"mix.weight": (256, 392), "mix.bias": (256,), "read.weight": (8, 128), "read.bias": (8,)}
    archive.output(file, meta=json.dumps(meta), **{k: np.full(shape, value, np.float32) for k, shape in arrays.items()})


def _parents(i):
    short, goals, online = (capacity.path("baseline", i, stage) for stage in capacity.STAGES)
    long = capacity.path("longer", i, "physics")
    _checkpoint(short, pretraining.schedule(i), 2048)
    _checkpoint(goals, pretraining.schedule(i), 8192)
    _checkpoint(online, post.schedule(i), 3072, initial=goals)
    _checkpoint(long, capacity.schedule("longer", i, "physics"), 8192)
    for case, sources in (
        ("baseline", [archive.digest(p) for p in (short, goals, online)]),
        ("longer", [archive.digest(long), "unused", "unused"]),
    ):
        archive.output(capacity.trial(case, i), case=case, fit=i, stages=capacity.STAGES, sources=sources)


def _fake_train(cfg, work, initial, *, stop=None):
    step = stop or cfg.updates
    _checkpoint(work / f"step-{step}.npz", cfg, step, initial=initial, value=float(cfg.clock == "online"))


def _values():
    x = np.zeros((2, 11, 2, 8, 8))
    x[..., 5] = 2
    return x


class Registration(TestCase):
    def test_exact_parents_and_paired_streams(self):
        self.assertEqual(study.FITS, tuple(range(1240, 1248)))
        self.assertEqual([s for i in study.FITS for s in study.starts(i)], list(range(2210000, 2210064)))
        for i in study.FITS:
            self.assertEqual(study.path("short", i, "physics"), pretraining.files(i, 2048))
            self.assertEqual(study.path("short", i, "goals"), pretraining.files(i, 8192))
            self.assertEqual(study.path("short", i, "online"), post.path("physics", i))
            self.assertEqual(study.path("long", i, "physics"), capacity.path("longer", i, "physics"))
            self.assertNotEqual(study.path("long", i, "goals"), capacity.path("longer", i, "goals"))
            self.assertEqual(study.schedule(i, "goals"), cohort.recipe("base", i))
            self.assertEqual(study.schedule(i, "online"), post.schedule(i))
        for i in (1239, 1240.0, 1248):
            with self.assertRaises(ValueError):
                study.starts(i)
        with self.assertRaises(ValueError):
            study.schedule(1240, "physics")
        with self.assertRaises(ValueError):
            study.path("longer", 1240, "online")

    def test_training_backend_receives_the_complete_recipe_and_recovery_settings(self):
        cfg = study.schedule(1240, "goals")
        with patch.object(loop, "train", create=True) as backend:
            study._train(cfg, Path("temporary"), Path("physics"), stop=512)
            backend.fit.assert_called_once_with(
                cfg,
                Path("temporary"),
                initial=Path("physics"),
                device="cuda",
                graph=True,
                report=512,
                resume=True,
                stop=512,
            )
            backend.release_graphs.assert_called_once_with()

    def test_command_line_subset_and_invalid_combinations(self):
        with patch.object(study, "fit") as fit, patch("sys.argv", ["study", "--train", "--resume", "--fits", "1247"]):
            study.main()
            fit.assert_called_once_with(1247, resume=True)
        with (
            patch.object(study, "ProcessPoolExecutor") as executor,
            patch.object(study, "collect") as collect,
            patch("sys.argv", ["study", "--replay", "--fits", "1241", "1240", "--jobs", "2"]),
        ):
            study.main()
            executor.assert_called_once_with(2)
            pool = executor.return_value.__enter__.return_value
            self.assertEqual(collect.call_args_list, [call(pool, i, resume=False, replay=True) for i in (1241, 1240)])
        for args in ("--replay --resume", "--evaluate --jobs 0", "--train --fits 1240 1240", "--verify --fits 1241"):
            with (
                patch("sys.argv", ["study", *args.split()]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                study.main()


class PortableStudy(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(cohort, "FOLDER", root))
        self.enterContext(patch.object(cohort, "MODELS", root / "models"))
        self.enterContext(patch.object(cohort, "TRAIN", root / "cache"))
        self.enterContext(patch.object(capacity, "ROOT", root / "capacity"))
        self.enterContext(patch.object(study, "ROOT", root / "pretrain-scale"))
        self.train = self.enterContext(patch.object(study, "_train", side_effect=_fake_train))
        _parents(1240)

    def test_temporary_short_replay_keeps_full_cosine_and_compares_weights(self):
        for i in study.FITS[1:]:
            _parents(i)
        ref = pretraining.files(1240, 2560, cache=True)
        _checkpoint(ref, pretraining.schedule(1240), 2560)
        with patch.object(study, "REFERENCE", archive.digest(ref)):
            study.verify()
            self.train.assert_called_once()
            cfg, work, initial = self.train.call_args.args
            self.assertEqual(cfg, cohort.recipe("base", 1240))
            self.assertEqual(initial, pretraining.files(1240, 2048))
            self.assertEqual(self.train.call_args.kwargs, {"stop": 512})
            self.assertFalse(work.exists())
            self.assertFalse(study.ROOT.exists())

            def wrong(cfg, work, initial, *, stop):
                _checkpoint(work / "step-512.npz", cfg, stop, initial=initial, value=1e-12)

            self.train.side_effect = wrong
            with self.assertRaisesRegex(ValueError, "CUDA replay"):
                study.verify()
        with self.assertRaisesRegex(ValueError, "reference changed"):
            study._reference()

    def test_goal_trained_file_at_same_step_cannot_be_a_physics_parent(self):
        long = study.path("long", 1240, "physics")
        long.write_bytes(pretraining.files(1240, 8192).read_bytes())
        with self.assertRaisesRegex(ValueError, "archived"):
            study.fit(1240, resume=True)
        self.train.assert_not_called()
        # Even if the source list is relabelled, the physics pretrain count must match.
        archive.output(
            capacity.trial("longer", 1240),
            case="longer",
            fit=1240,
            stages=study.STAGES,
            sources=[archive.digest(long), "unused", "unused"],
        )
        with self.assertRaisesRegex(ValueError, "scaling schedule"):
            study.model("long", 1240, "physics")

    def test_stage_boundaries_and_resume_validate_the_entire_chain(self):
        study.fit(1240, resume=False)
        self.assertEqual(self.train.call_count, 2)
        for invocation, previous, stage in zip(
            self.train.call_args_list, ("physics", "goals"), ("goals", "online"), strict=True
        ):
            self.assertEqual(invocation.args[0], study.schedule(1240, stage))
            self.assertEqual(invocation.args[2], study.path("long", 1240, previous))
            self.assertFalse(invocation.kwargs)
        with self.assertRaises(FileExistsError):
            study.fit(1240, resume=False)
        study.path("long", 1240, "online").unlink()
        study.fit(1240, resume=True)
        self.assertEqual(self.train.call_count, 2)
        dest = study.path("long", 1240, "goals")
        net, meta = policy.load(dest)
        self.assertEqual(meta["source"]["step"], 8192)
        self.assertEqual(meta["step"], 6144)
        for bad in (
            {"source": {**meta["source"], "sha256": archive.digest(pretraining.files(1240, 8192))}},
            {"source": {**meta["source"], "step": 2048}},
            {"step": 512},
            {"history": meta["history"][:-1]},
            {"recipe": {**meta["recipe"], "stream": 1440}},
        ):
            with (
                patch.object(policy, "load", return_value=(net, meta | bad)),
                self.assertRaisesRegex(ValueError, "continuation"),
            ):
                study._continuation(
                    dest, study.schedule(1240, "goals"), study.path("long", 1240, "physics"), 8192, 6144
                )
        _checkpoint(dest, study.schedule(1240, "goals"), 6144, initial=pretraining.files(1240, 8192))
        with self.assertRaisesRegex(ValueError, "continuation"):
            study.fit(1240, resume=True)

    def test_paired_visits_resume_and_byte_exact_read_only_replay(self):
        study.fit(1240, resume=True)

        def fake_visit(net, b, seeds, d, *, schedule, length, price):
            self.assertEqual(seeds, list(range(2210000, 2210008)))
            self.assertEqual((length, price), (250, 0.25))
            np.testing.assert_array_equal(schedule, np.full((250, 8), 2))
            row = np.zeros((8, 8))
            row[:, 0] = (archive.BODIES.index(b) + d + net.read_bias[0]) / 100
            row[:, 5] = 2
            return row, schedule

        pool = self.enterContext(ThreadPoolExecutor(1))
        visit = self.enterContext(patch.object(streaming, "rollout", side_effect=fake_visit))
        study.collect(pool, 1240, resume=False, replay=False)
        saved = study.read(1240)
        self.assertAlmostEqual(saved[1, 5, 1, 0, 0], 0.46)
        self.assertAlmostEqual(saved[0, 0, 0, 0, 0], 0.0)
        study.collect(pool, 1240, resume=True, replay=False)
        self.assertEqual(visit.call_count, 44)
        with self.assertRaises(FileExistsError):
            study.collect(pool, 1240, resume=False, replay=False)
        with patch.object(archive, "output") as write:
            study.collect(pool, 1240, resume=False, replay=True)
            self.assertEqual(visit.call_count, 88)
            write.assert_not_called()
        saved[0, 0, 0, 0, 0] = -0.0  # one changed sign bit
        dest = study.trial(1240)
        archive.output(dest, **study.metadata(1240), values=saved)
        digest = archive.digest(dest)
        with self.assertRaisesRegex(ValueError, "Different physics"):
            study.collect(pool, 1240, resume=False, replay=True)
        self.assertEqual(archive.digest(dest), digest)
        for bad in ({"starts": study.starts(1241)}, {"sources": ["swapped"]}, {"windows": 249}, {"extra": 0}):
            archive.output(dest, **(study.metadata(1240) | bad), values=saved)
            with self.assertRaisesRegex(ValueError, "measurement settings"):
                study.collect(pool, 1240, resume=True, replay=False)

    def test_inventory_and_report_need_all_eight_pairs(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            study.validate()
        for i in study.FITS:
            if i != 1240:
                _parents(i)
            study.fit(i, resume=True)
            archive.output(study.trial(i), **study.metadata(i), values=_values())
        with patch.object(cohort, "TRAIN", cohort.FOLDER / "missing-cache"):
            self.assertEqual(len(study.validate()), 24)
            self.assertFalse(results.summary()["primary"]["passed"])
        archive.output(study.ROOT / "extra.npz", extra=0)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            study.validate()


class MeasurementChecks(TestCase):
    def test_invalid_budget_or_visit(self):
        calls = np.full((250, 8), 2)
        calls[-1, -1] = 1
        with (
            patch.object(streaming, "rollout", return_value=(None, calls)),
            self.assertRaisesRegex(ValueError, "fresh readings"),
        ):
            study._visit(None, "quad", study.starts(1240), 40)
        for field, value in ((0, np.nan), (2, 1.1), (3, 0.5), (3, 501), (4, -0.1), (5, 1), (6, 1.1), (7, 2.1)):
            x = _values()
            x[1, 2, 1, 7, field] = value
            with self.assertRaises(ValueError):
                study.check_values(x)
        x = _values()
        x[0, 0, 0, 0, 3] = 1
        for bad in (x, _values().astype(np.float32), _values()[:, :-1]):
            with self.assertRaises(ValueError):
                study.check_values(bad)

    def test_bootstrap_signs_and_inclusive_mean_cutoff(self):
        failures = dict.fromkeys(statistics.FAILURES, 0)
        x = np.arange(8) / 100
        draws = np.random.default_rng(2210064).integers(8, size=(20000, 8))
        expected = np.quantile(x[draws].mean(1), (0.025, 0.975))
        good = results.primary(x, failures)
        self.assertTrue(good["passed"])
        self.assertEqual(good["positive"], 7)
        np.testing.assert_array_equal([good["low"], good["high"]], expected)
        for vec in ([0.1] * 6 + [0.0] * 2, [0.04] * 7 + [-0.18], [np.nextafter(0.01, 0)] * 8):
            self.assertFalse(results.primary(vec, failures)["passed"])
        for bad in (x[:7], np.full(8, np.nan), np.zeros((8, 1))):
            with self.assertRaises(ValueError):
                results.primary(bad, failures)
        with self.assertRaises(ValueError):
            results.primary(x, {"quad": 0})

    def test_separate_supplementary_bodies_and_pooled_per_body_failures(self):
        trials = {i: _values() for i in reversed(study.FITS)}
        for x in trials.values():
            x[1, :7, ..., 0] = 0.01
            x[1, 7:, 1, :, 0] = -1.0
        # A change in the delay split alone does not increase the aggregate.
        trials[1240][0, 2, 0, 0, 3] = 2
        trials[1247][1, 2, 1, 0, 3] = 2
        report = results.summarize(trials)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["primary"]["passed"])
        self.assertEqual(report["primary"]["gain"], 0.01)
        self.assertEqual(report["transfer_gain"], -0.5)
        self.assertEqual(report["records"]["long"]["body_delays"]["tray"], [0.0, -1.0])
        self.assertIn("Raw drone | 2 / 0 | 0 / 2 | 2 | 2 | 0", results.results(report))
        trials[1240][0, 2, 0, 0, 3] = 3
        trials[1240][1, 5, 0, 0, 3] = 1
        bad = results.summarize(trials)
        self.assertFalse(bad["primary"]["passed"])
        self.assertEqual(bad["primary"]["increased"], ["quad"])
        self.assertIn("Total failures increased for Quad", results.results(bad))
        del trials[1247]
        with self.assertRaisesRegex(ValueError, "all eight"):
            results.summarize(trials)
