"""Use synthetic weights and off-study starts to verify the paid private-call replication."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cohort, consequence, post, pretraining
from lab.continual.loop import private_timing as p


class Design(TestCase):
    def test_compare_three_ways_to_teach_private_updates(self):
        from lab.continual.loop import depth_return as study

        with patch.object(archive, "BODIES", ("polar", "tray")), patch.object(p.streaming, "MAIN", ("polar",)):
            dims = (len(cohort.FITS), 2, 2, len(p.ARMS))
            cases = {}
            for k, score in (("metered", 0.15), ("reassigned", 0.09), ("measured", 0.2)):
                v = np.zeros((*dims, 8, 5))
                c = np.zeros((*dims, 4, 8), np.uint8)
                v[:, 0, :, 0, :, 0] = score
                v[:, 1, :, 0, :, 0] = -score
                for tag in ("metered", *p.TAPES):
                    c[:, :, :, p.ARMS.index(tag)] = 1
                v[:, :, :, p.ARMS.index("practice"), :, 0] = 0.1
                cases[k] = (v, c)
            s = study.summarize(cases)
            self.assertEqual(len(s["tests"]), 7)
            self.assertAlmostEqual(s["tests"]["metered"]["gain"], 0.05)
            self.assertAlmostEqual(s["tests"]["reassigned"]["gain"], 0.11)
            self.assertAlmostEqual(s["tests"]["practice"]["gain"], 0.0975)
            self.assertAlmostEqual(s["transfer"]["metered"]["gain"], -0.05)
            self.assertAlmostEqual(s["without"]["main"]["gain"], -0.1)
            self.assertIn("Reassigned", study.results(s))
            json.dumps(s, allow_nan=False)
            cases["metered"][0][1, 0, 0, p.ARMS.index("parent"), 0, 0] = 1
            with self.assertRaises(AssertionError):
                study.summarize(cases)

    def test_registered_comparison_changes_only_clock_and_cost(self):
        chosen = []
        for i in cohort.FITS:
            cfg = p.schedule(i)
            cfg.shapes()
            self.assertEqual(cfg.stream, 930000 + i)
            self.assertEqual((cfg.clock, cfg.variety, cfg.cost), ("metered", 4, 0.01))
            self.assertEqual(replace(cfg, clock="motor_only", cost=0.0), consequence.FIRST.schedule("practice", i))
            self.assertEqual((cfg.updates, cfg.batch, cfg.steps), (3072, 48, 64))
            self.assertEqual(p.FIRST.path("parent", i), post.path("physics", i))
            chosen.extend(p.starts(i))
        self.assertEqual(chosen, list(range(720000, 720096)))
        for series in consequence.SERIES.values():
            for key in (*consequence.PARTS, "own"):
                for i in cohort.FITS:
                    self.assertFalse(set(chosen).intersection(series.starts(key, i)))
        for f in (p.path, p.folder, p.trial, p.starts, p.schedule):
            with self.assertRaises(ValueError):
                f(1252)

    def test_schedules_keep_both_margins_and_use_fresh_tapes_per_fit(self):
        x = np.random.default_rng(42).integers(3, size=(100, 8), dtype=np.uint8)
        a = p.plans(1240, "polar", 0, x)
        b = p.plans(1241, "polar", 0, x)
        self.assertEqual(set(a), set(p.ARMS) - {"metered"})
        for k in p.TAPES:
            self.assertFalse(np.array_equal(a[k], b[k]))
            for axis in (0, 1):
                np.testing.assert_array_equal(np.sort(a[k], axis), np.sort(x, axis))
        for k in p.REFERENCES:
            np.testing.assert_array_equal(a[k], 0)

    def test_net_cost_per_packet_and_family_unit_is_a_training_seed(self):
        # Two small stand-ins for the seven primary and four extra bodies.
        with patch.object(archive, "BODIES", ("polar", "tray")), patch.object(p.streaming, "MAIN", ("polar",)):
            dims = (len(cohort.FITS), 2, 2, len(p.ARMS))
            v = np.zeros((*dims, 8, 5))
            c = np.zeros((*dims, 4, 8), np.uint8)
            for k, score in (("metered", 0.5), ("one", 0.49), ("two", 0.5), ("none", 0.499), ("practice", 0.4)):
                v[:, :, :, p.ARMS.index(k), :, 0] = score
            v[:, 1, :, 0, :, 0] = -0.5
            c[:, :, :, 0] = 1
            c[:, :, :, p.ARMS.index("one")] = 1
            c[:, :, :, p.ARMS.index("two")] = 2
            for j, k in enumerate(p.TAPES):
                v[:, :, :, p.ARMS.index(k), :, 0] = (j + 1) / 10
                c[:, :, :, p.ARMS.index(k)] = 1
            study = p.summarize(v, c)
            json.dumps(study, allow_nan=False)
            a = study["records"]["metered"]
            self.assertEqual(a["main"]["calls"], 1.0)
            self.assertAlmostEqual(a["main"]["net"], 0.4975)
            self.assertAlmostEqual(a["transfer"]["net"], -0.5025)
            self.assertAlmostEqual(a["main"]["blocks"]["1241"]["cost"], 0.0025)
            self.assertAlmostEqual(a["transfer"]["bodies"]["tray"]["net"], -0.5025)
            self.assertAlmostEqual(a["main"]["delays"]["40"]["net"], 0.4975)
            self.assertAlmostEqual(study["records"]["exchanged"]["main"]["net"], 0.1975)
            self.assertEqual(len(study["tests"]), 5)
            for k, gain in zip(p.PRIMARY, [0.3, -0.0015, 0.01, 0.0025, 0.0975], strict=True):
                t = study["tests"]["metered-" + k]
                self.assertAlmostEqual(t["gain"], gain)
                self.assertEqual(len(t["blocks"]), 12)
                self.assertEqual(t["passed"], gain > 0)
                self.assertEqual(t["adjusted"], 5 / 4096 if gain > 0 else 1.0)
            self.assertIn("Metered − Practice", p.results(study))
            c[0, 0, 0, p.ARMS.index(p.TAPES[0]), 0, 0] = 2
            with self.assertRaisesRegex(ValueError, "budget"):
                p.summarize(v, c)


class CheckpointsAndReplay(TestCase):
    i = 1240

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for module, attribute, location in (
            (cohort, "FOLDER", root),
            (cohort, "MODELS", root / "models"),
            (cohort, "TRAIN", root / "cache"),
            (consequence, "ROOT", root / "consequences"),
            (p, "ROOT", root / "private-timing"),
        ):
            self.enterContext(patch.object(module, attribute, location))
        i = self.i
        self.initial = post.initial("physics", i)
        self.parent = post.path("physics", i)
        self.practice = p.FIRST.path("practice", i)
        self.checkpoint(self.initial, pretraining.schedule(i), 8192)
        self.checkpoint(self.parent, post.schedule(i), 3072, previous=self.initial, source_step=8192)

    def checkpoint(self, file, recipe, step, *, previous=None, source_step=3072):
        rng = np.random.default_rng(100 + len(recipe.clock))
        cfg = asdict(recipe)
        history = [[k, 0, 0, 0, 0, 0, 0] for k in range(512, step + 1, 512)]
        meta = {"recipe": cfg, "step": step, "history": history}
        if previous is not None:
            meta["source"] = {"sha256": archive.digest(previous), "seed": self.i, "step": source_step}
        arrays = {
            k: rng.normal(0, 0.05, shape).astype(np.float32)
            for k, shape in (
                ("mix.weight", (256, 392)),
                ("mix.bias", (256,)),
                ("read.weight", (8, 128)),
                ("read.bias", (8,)),
            )
        }
        archive.output(file, **arrays, meta=json.dumps(meta))

    def test_can_resume_before_practice_exists_and_reject_mismatched_training(self):
        i = self.i
        cfg = p.schedule(i)
        src = p.folder(i) / "step-3072.npz"
        self.checkpoint(src, cfg, 3072, previous=self.parent)
        with self.assertRaises(FileExistsError):
            p.fit(i, resume=False)
        p.fit(i, resume=True)
        self.assertEqual(archive.digest(src), archive.digest(p.path(i)))
        self.assertFalse(self.practice.exists())
        p.fit(i, resume=True)
        for key in ("seed", "stream", "history", "step", "cost"):
            with np.load(src, allow_pickle=False) as data:
                rows = dict(data)
            meta = json.loads(str(rows["meta"]))
            if key == "seed":
                meta["source"]["seed"] += 1
            elif key == "history":
                meta["history"][-2][0] += 1
            elif key == "step":
                meta["step"] -= 1
            else:
                meta["recipe"][key] += 1
            archive.output(p.path(i), **{**rows, "meta": json.dumps(meta)})
            with self.assertRaisesRegex(ValueError, "Metered"):
                p.fit(i, resume=True)

    def test_request_training_can_change_without_changing_the_visit_or_weights_format(self):
        from lab.continual.loop import depth_return as study

        class Jobs:
            map = staticmethod(map)

        i = self.i
        self.checkpoint(p.path(i), p.schedule(i), 3072, previous=self.parent)
        self.checkpoint(self.practice, p.FIRST.schedule("practice", i), 3072, previous=self.parent)
        self.assertTrue(set(p.starts(i)).isdisjoint(study.starts(i)))
        with (
            patch.object(study, "ROOT", cohort.FOLDER / "depth-return"),
            patch.object(cohort, "FITS", (i,)),
            patch.object(archive, "BODIES", ("cartpole",)),
            patch.object(p.between, "CYCLES", 5),
        ):
            for k in study.CLOCKS:
                cfg = study.schedule(k, i)
                self.assertEqual(cfg.shapes(), p.schedule(i).shapes())
                self.assertEqual({**asdict(cfg), "clock": "metered"}, asdict(p.schedule(i)))
                src = study.folder(k, i) / "step-3072.npz"
                self.checkpoint(src, cfg, 3072, previous=self.parent)
                study.fit(k, i, resume=True)
                self.assertEqual(archive.digest(src), archive.digest(study.path(k, i)))
                with self.assertRaises(ValueError):
                    study.model(k, i, file=p.path(i))
            for k in study.CASES:
                study.collect(Jobs(), k, i, resume=False, replay=False)
                study.collect(Jobs(), k, i, resume=True, replay=False)
                study.collect(Jobs(), k, i, resume=False, replay=True)
                rows = study.read(k, i)
                self.assertEqual(rows["starts"].tolist(), list(study.starts(i)))
                with self.assertRaises(ValueError):
                    study.check(k, i, {**rows, "starts": p.starts(i)})
                with self.assertRaises(ValueError):
                    study.check(k, i, {**rows, "subject": "unknown"})
            self.assertEqual(len(study.validate()), 5)
            archive.output(study.ROOT / "unexpected.npz", ignored=0)
            with self.assertRaises(ValueError):
                study.validate()

    def test_complete_replay_and_strict_archive_validation(self):
        class Jobs:
            map = staticmethod(map)

        i, jobs = self.i, Jobs()
        self.checkpoint(p.path(i), p.schedule(i), 3072, previous=self.parent)
        self.checkpoint(self.practice, p.FIRST.schedule("practice", i), 3072, previous=self.parent)
        with (
            patch.object(cohort, "FITS", (i,)),
            patch.object(p, "starts", return_value=tuple(range(874000, 874008))),
            patch.object(archive, "BODIES", ("cartpole",)),
            patch.object(p.between, "CYCLES", 5),
        ):
            p.collect(jobs, i, resume=False, replay=False)
            hashes = p.validate()
            self.assertEqual(len(hashes), 2)
            with self.assertRaises(FileExistsError):
                p.collect(jobs, i, resume=False, replay=False)
            with patch.object(p, "_run", side_effect=AssertionError):
                p.collect(jobs, i, resume=True, replay=False)
            with patch.object(p.between, "visit", wraps=p.between.visit) as fixed:
                p.collect(jobs, i, resume=False, replay=True)
                self.assertEqual(fixed.call_count, 10)
            self.assertEqual(hashes, p.validate())
            rows = p.read(i)
            for field in ("practice", "parent", "metered", "physics", "rate", "arms", "starts"):
                with self.assertRaises(ValueError):
                    p.check(i, {**rows, field: "unrelated"})
            x = rows["counts"].copy()
            x[0, 0, p.ARMS.index("one"), 0, 0] = 0
            with self.assertRaisesRegex(ValueError, "budget"):
                p.check(i, {**rows, "counts": x})
            v = rows["values"].copy()
            v[0, 0, p.ARMS.index("one"), 0, 3] -= 0.2
            with self.assertRaisesRegex(ValueError, "assignment"):
                p.check(i, {**rows, "counts": x, "values": v})
            v = rows["values"].copy()
            v[0, 0, -1, 0, 0] += 1e-10
            archive.output(p.trial(i), **{**rows, "values": v})
            with self.assertRaises(AssertionError):
                p.collect(jobs, i, resume=False, replay=True)
            (p.ROOT / "extra.npz").touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                p.validate()
            self.checkpoint(self.practice, p.schedule(i), 3072, previous=self.parent)
            with self.assertRaisesRegex(ValueError, "consequence"):
                p.read(i)
