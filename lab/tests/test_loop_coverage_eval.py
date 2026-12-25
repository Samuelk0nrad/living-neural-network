"""Exercise the native coverage panel without using its registered starts for practice."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    anchors,
    archive,
    cohort,
    coverage,
    duration,
    streaming,
    utility,
)
from lab.continual.loop import coverage_eval as e


class CoverageEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.i = e.FITS[0]

    def stub_sources(self):
        self.enterContext(patch.object(coverage, "path", side_effect=lambda k, i: Path(f"{k}-{i}.npz")))
        self.enterContext(patch.object(archive, "digest", side_effect=lambda f: f.stem.ljust(64, "0")))

    def fixture(self):
        self.stub_sources()
        rows = e.metadata(self.i) | {k: np.zeros(shape) for k, shape in e.shapes().items()}
        for k in e.ANCHORS:
            rows[k][..., 2] = 20
        return rows

    def test_registration_matches_duration_with_separate_references(self):
        self.stub_sources()
        self.assertEqual(e.FITS, cohort.FITS)
        self.assertEqual(e.CASES, ("rank", *coverage.ALL))
        self.assertEqual(e.CASES[1], "parent")
        self.assertEqual(tuple(s for i in e.FITS for s in e.starts(i)), tuple(range(1300000, 1300096)))
        self.assertEqual(e.path(self.i), coverage.ROOT / "trials" / "1240.npz")
        with self.assertRaises(ValueError):
            e.path(1239)
        meta = e.metadata(self.i)
        self.assertEqual(meta["reference"], 1020)
        self.assertEqual(meta["zero_bodies"], streaming.MAIN)
        self.assertEqual(meta["expert_bodies"], anchors.EXPERTS)
        self.assertEqual(meta["anchor_fields"], ("reward", "events", "seconds"))
        self.assertEqual(meta["sources"][1:], [f"{k}-1240".ljust(64, "0") for k in coverage.ALL])
        self.assertEqual(e.shapes()["values"], (len(e.CASES), 11, 2, 8, 5))
        self.assertEqual(e.shapes()["zero"], (7, 2, 8, 3))
        self.assertEqual(e.shapes()["expert"], (5, 2, 8, 3))

    def test_native_matching_and_identity_checks(self):
        data = self.fixture()
        e.check(self.i, data)
        for k, index, changed in (
            ("sources", 1, "b" * 64),
            ("starts", 0, 0),
            ("cases", 0, "parent"),
            ("expert_bodies", 0, "rover"),
            ("anchor_fields", 1, "reward"),
            ("lag", (1, 0, 1, 0, 1), 0.1),
            ("switch", (1, 0, 0, 3), 0.2),
            ("reversal", (1, 0, 0, 1, 0), 0.2),
            ("goals", (1, 0, 0, 3), 0.2),
            ("values", (1, 0, 0, 0, 3), 1),
            ("moving", (0, 0, 0), np.nan),
        ):
            modified = np.array(data[k], copy=True)
            modified[index] = changed
            with self.subTest(field=k), self.assertRaises(ValueError):
                e.check(self.i, data | {k: modified})

    def test_anchor_events_and_censoring(self):
        data = self.fixture()
        j = anchors.EXPERTS.index("raw_drone")
        data["expert"][j, 0, 0] = (-0.5, 2, 0.04)
        data["expert"][j, 0, 1] = (-0.2, 1, 20.0)
        e.check(self.i, data)
        for events, seconds in ((-1, 1), (0.5, 1), (0, 19.96), (1, 0), (1, 20.04), (1, 0.06), (2, 20)):
            modified = data["expert"].copy()
            modified[j, 0, 0, 1:] = (events, seconds)
            with self.subTest(events=events, seconds=seconds), self.assertRaises(ValueError):
                e.check(self.i, data | {"expert": modified})
        for invalid in (None, data["zero"][:-1], data["zero"].astype(np.float32)):
            with self.assertRaises(ValueError):
                e.check(self.i, data | {"zero": invalid})
        data["zero"][0, 1, 0, 0] = 0.1
        with self.assertRaisesRegex(ValueError, "all-zero"):
            e.check(self.i, data)

    def test_exact_replay_covers_every_stored_trajectory(self):
        self.stub_sources()

        class Local:
            map = staticmethod(map)

        def fake_visit(job, *, load):
            case, i, body, d, plan = job
            self.assertEqual(load, plan.model)
            self.assertEqual((i, plan), (self.i, e.PLAN))
            if body is None:
                self.assertEqual(case, "rank")
                self.assertIn(d, e.starts(i))
                return tuple(np.zeros(e.shapes()[k][2:]) for k in utility.RISK)
            row = np.zeros((8, 5))
            row[:, 4] = e.CASES.index(case) * 0.01 + d * 0.001
            return row

        def fake_risks(job):
            case, i, plan = job
            self.assertIn(case, plan.learned)
            self.assertEqual((i, plan), (self.i, e.PLAN))
            return tuple(np.zeros(e.shapes()[k][1:]) for k in utility.RISK)

        def fake_refs(body, seeds, delay):
            self.assertEqual(seeds, e.starts(self.i))
            row = np.tile([streaming.MAIN.index(body) * 0.01, 0, 20], (8, 1))
            return {"zero": row} | ({"expert": row + [delay * 0.001, 0, 0]} if body in anchors.EXPERTS else {})

        with (
            TemporaryDirectory() as root,
            patch.object(coverage, "ROOT", Path(root)),
            patch.object(duration, "measure", side_effect=fake_visit),
            patch.object(e, "_risks", side_effect=fake_risks),
            patch.object(anchors, "references", side_effect=fake_refs),
        ):
            e.collect(Local, self.i, resume=False, replay=False)
            with self.assertRaises(FileExistsError):
                e.collect(Local, self.i, resume=False, replay=False)
            with self.assertRaises(ValueError):
                e.collect(Local, self.i, resume=True, replay=True)
            e.collect(Local, self.i, resume=True, replay=False)
            e.collect(Local, self.i, resume=False, replay=True)
            data = e.read(self.i)
            self.assertAlmostEqual(data["values"][1, 0, 1, 0, 4], 0.05)
            self.assertAlmostEqual(data["expert"][anchors.EXPERTS.index("quad"), 1, 0, 0], 0.09)
            for name, index in (
                ("expert", (0, 0, 0, 0)),
                ("zero", (0, slice(None), 0, 0)),
                ("values", (1, 0, 1, 0, 4)),
                ("moving", (1, 0, 0)),
            ):
                altered = data[name].copy()
                altered[index] += 0.01
                archive.output(e.path(self.i), **(data | {name: altered}))
                with self.subTest(name=name), self.assertRaisesRegex(AssertionError, "Different coverage replay"):
                    e.collect(Local, self.i, resume=False, replay=True)
            with self.assertRaisesRegex(ValueError, "inventory"):
                e.validate()

    def test_unregistered_smoke_uses_full_rate_and_real_references(self):
        seeds = (9983144, 9983145)
        net = duration.model(coverage.PARENT, self.i)
        with patch.object(duration, "starts", return_value=seeds):
            rows = duration.measure(("parent", self.i, "raw_drone", 40, e.PLAN), load=e.PLAN.model)
        expected, calls = streaming.rollout(net, "raw_drone", list(seeds), 40, schedule=np.full((250, 2), 2))
        np.testing.assert_array_equal(rows, expected[:, :5])
        self.assertTrue((calls == 2).all())
        refs = e._references(("raw_drone", 40, seeds))
        self.assertEqual(set(refs), {"zero", "expert"})
        self.assertEqual(refs["zero"].shape, (len(seeds), 3))
        self.assertEqual(set(e._references(("polar", 0, seeds))), {"zero"})


if __name__ == "__main__":
    unittest.main()
