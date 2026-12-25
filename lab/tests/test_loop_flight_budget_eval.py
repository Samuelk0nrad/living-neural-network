"""Synthetic archive checks and a tiny untrained controller on unrelated development starts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import ring
from lab.continual.loop import (
    archive,
    cohort,
    coverage_curves,
    flight,
    guard_groups,
    policy,
)
from lab.continual.loop import flight_budget as study
from lab.continual.loop import flight_budget_eval as panel


def signal(seeds, case, fit, delay):
    offset = (*study.CASES, *panel.REFERENCES).index(case) / 40
    phase = (np.asarray(seeds) - panel.FIRST) / 10000
    return offset + phase + ((fit - 1240) / 40 if fit is not None else 0) + (0 if case == "zero" else delay / 2000)


def fake_flight(case, net, seeds, delay, *, plan):
    if plan.learned != study.CASES or (net is None) != (case in panel.REFERENCES):
        raise ValueError("Unexpected flight control")
    if net is not None and net[0] != case:
        raise ValueError("Checkpoint did not match its case")
    scores = np.zeros((len(seeds), 2, 6))
    scores[..., 0] = signal(seeds, case, net[1] if net else None, delay)[:, None]
    scores[..., 2] = flight.WINDOWS
    scores[..., 3] = scores[..., 4] = flight.TICKS
    scores[..., 5] = [3, 10]
    events = np.zeros((len(seeds), 3000), dtype=bool)
    if net or case == "expert":
        # A crash at 19.98 seconds. The native 40 ms visit records it at 20.
        events[0, 998] = True
        scores[0, :, 1] = 1
        scores[0, :, 2] = 999 * flight.DT
        scores[0, :, 3] = [999, 2950]
        scores[0, :, 4] = [998, 2949]
    return scores, events


def fake_controls(seeds, delay):
    rows = np.zeros((3, len(seeds), 3))
    for j, k in enumerate(panel.REFERENCES):
        rows[j, :, 0] = signal(seeds, k, None, delay)
    rows[1, 0, 1] = 1
    rows[..., 2] = 20
    return rows


def fake_native(args):
    (case, fit), body, seeds, delay = args
    values = np.zeros((len(seeds), 6))
    values[:, :3] = signal(seeds, case, fit, delay)[:, None]
    values[:, 4] = archive.BODIES.index(body) / 20
    if body == flight.BODY:
        values[0, 3] = 1
    return values


def fake_tracker(net, seeds, name):
    if name != "tracker":
        raise ValueError("Unexpected motor switch")
    return signal(seeds, *net, 0)[:, None] + np.array([0.06, 0.04, 0.02, 0])


def fake_goals(net, seeds, family):
    base = signal(seeds, *net, 0) + ring.FAMILIES.index(family) / 20
    return base[:, None, None] + np.array([[0, 0.01, 0.02], [0, -0.02, -0.03]])


class ArchiveTest(TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / ".cache" / "r12"
        cache.mkdir(exist_ok=True, parents=True)
        root = Path(self.enterContext(TemporaryDirectory(dir=cache, prefix="flight-eval-test-")))
        self.enterContext(patch.object(cohort, "FOLDER", root))
        self.enterContext(patch.object(study, "ROOT", root / "flight-budget"))
        self.enterContext(patch.object(study, "path", side_effect=lambda case, fit: root / f"{case}-{fit}.npz"))
        for fit, case in product((study.DISCOVERY, *study.FITS), study.CASES):
            study.path(case, fit).write_bytes(f"fixture {fit} {case}".encode())
        self.model = self.enterContext(patch.object(study, "model", side_effect=lambda case, fit: (case, fit)))
        self.enterContext(patch.object(flight, "same_sign", side_effect=lambda s: bool(s % 2)))
        self.flight = self.enterContext(patch.object(flight, "measure", side_effect=fake_flight))
        self.controls = self.enterContext(patch.object(panel, "_references", side_effect=fake_controls))
        self.native = self.enterContext(patch.object(coverage_curves, "_job", side_effect=fake_native))
        self.tracker = self.enterContext(patch.object(guard_groups, "_switched", side_effect=fake_tracker))
        self.goals = self.enterContext(patch.object(guard_groups, "_reversed", side_effect=fake_goals))
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.enterContext(redirect_stdout(StringIO()))
        self.fit = study.FITS[0]

    def collect(self, *, replay=False, resume=False):
        panel.collect(self.pool, self.fit, replay=replay, resume=resume)

    def test_registration_and_source_ownership(self):
        self.assertEqual([s for i in study.FITS for s in panel.starts(i)], list(range(1500000, 1500064)))
        for invalid in (1240, 1249, 1241.0):
            with self.subTest(fit=invalid), self.assertRaises(ValueError):
                panel.path(invalid)
        for module, name, value in (
            (archive, "DELAYS", (40, 0)),
            (archive, "BODIES", archive.BODIES[:-1]),
            (study, "DISCOVERY", 1248),
            (study, "FITS", study.FITS[::-1]),
            (ring, "FAMILIES", ring.FAMILIES[::-1]),
        ):
            with patch.object(module, name, value), self.subTest(name=name), self.assertRaises(ValueError):
                panel.metadata(self.fit)
        study.path("parent", 1240).write_bytes(study.path("parent", self.fit).read_bytes())
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.collect()

    def test_all_axes_and_one_set_of_references(self):
        self.collect()
        data = panel.read(self.fit)
        self.assertEqual(self.flight.call_count, 18)
        self.assertEqual(self.controls.call_count, 2)
        self.assertEqual(self.native.call_count, 132)
        self.assertEqual(self.tracker.call_count, 6)
        self.assertEqual(self.goals.call_count, 24)
        self.assertEqual(self.model.call_count, 6)
        self.assertEqual(data["flight"].shape, (2, 3, 2, 8, 2, 6))
        self.assertEqual(data["events"].shape, (2, 3, 2, 8, 3000))
        self.assertEqual(data["references"].shape, (3, 2, 8, 2, 6))
        self.assertEqual(data["reference_native"].shape, (3, 2, 8, 3))
        self.assertEqual(data["reference_events"].shape, (3, 2, 8, 3000))
        self.assertEqual(data["native"].shape, (2, 3, 11, 2, 8, 6))
        self.assertEqual(data["tracker"].shape, (2, 3, 8, 4))
        self.assertEqual(data["goals"].shape, (2, 3, 8, 4, 2, 3))
        np.testing.assert_array_equal(data["source_fits"], [self.fit, 1240])
        seeds = panel.starts(self.fit)
        for src, fit in enumerate((self.fit, study.DISCOVERY)):
            for idx, case in enumerate(study.CASES):
                net = (case, fit)
                self.assertEqual(data["sources"][src, idx], archive.digest(study.path(case, fit)))
                for d, delay in enumerate(archive.DELAYS):
                    for j, body in enumerate(archive.BODIES):
                        expected = fake_native((net, body, seeds, delay))
                        np.testing.assert_array_equal(data["native"][src, idx, j, d], expected)
                np.testing.assert_array_equal(data["tracker"][src, idx], fake_tracker(net, seeds, "tracker"))
                for j, family in enumerate(ring.FAMILIES):
                    np.testing.assert_array_equal(data["goals"][src, idx, :, j], fake_goals(net, seeds, family))

    def test_resume_replay_and_bitwise_verification(self):
        self.collect()
        f = panel.path(self.fit)
        before = archive.digest(f)
        with self.assertRaises(FileExistsError):
            self.collect()
        with self.assertRaisesRegex(ValueError, "recompute"):
            self.collect(resume=True, replay=True)
        self.collect(resume=True)
        self.assertEqual(self.flight.call_count, 18)
        self.collect(replay=True)
        self.assertEqual(self.flight.call_count, 36)
        self.assertEqual(self.native.call_count, 264)
        self.assertEqual(self.goals.call_count, 48)
        self.assertEqual(archive.digest(f), before)
        data = panel.read(self.fit)
        data["native"][1, 2, 0, 1, 7, 5] = -0.0
        archive.output(f, **data)
        altered = archive.digest(f)
        with self.assertRaisesRegex(ValueError, "replay.*native"):
            self.collect(replay=True)
        self.assertEqual(archive.digest(f), altered)

    def test_incomplete_or_inconsistent_measurements(self):
        self.collect()
        data = panel.read(self.fit)
        for field, index, value in (
            ("same_sign", 0, True),
            ("source_fits", 1, self.fit),
            ("delays", 0, 40),
            ("bodies", 1, "invalid"),
            ("events", (0, 1, 0, 0, 999), True),
            ("reference_events", (1, 0, 0, 998), False),
            ("references", (0, 1, 3, 1, -1), 8),
            ("reference_native", (1, 1, 0, 2), 19.96),
            ("reference_native", (2, 1, 0, 0), 0.78),
            ("native", (1, 1, archive.BODIES.index("rover"), 0, 1, 3), 1),
            ("native", (0, 0, 1, 0, 0, 5), 1),
            ("flight", (1, 1, 0, 4, 0, 0), -0.5),
            ("tracker", (0, 2, 0, 3), 0.7),
            ("goals", (1, 0, 1, 0, 1, 0), -0.9),
            ("goals", (0, 1, 0, 0, 1, 2), np.nan),
        ):
            changed = data[field].copy()
            changed[index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                panel.check(self.fit, data | {field: changed})
        for alternative in (
            {"extra": np.zeros(2)},
            {"goals": data["goals"][:-1]},
            {"events": data["events"].astype(np.uint8)},
        ):
            with self.assertRaises(ValueError):
                panel.check(self.fit, data | alternative)
        for fit in (self.fit, study.DISCOVERY):
            file = study.path("long_run", fit)
            saved = file.read_bytes()
            file.write_bytes(b"changed")
            with self.subTest(fit=fit), self.assertRaisesRegex(ValueError, "sources"):
                self.collect(resume=True)
            file.write_bytes(saved)

    def test_complete_portable_inventory(self):
        with self.assertRaisesRegex(ValueError, "inventory"):
            panel.validate()
        for fit in study.FITS:
            panel.collect(self.pool, fit, replay=False, resume=False)
        self.model.reset_mock()
        files = panel.validate()
        self.assertEqual(self.model.call_count, 27)
        self.assertEqual(files, {f"flight-budget/trials/{i}.npz": archive.digest(panel.path(i)) for i in study.FITS})
        archive.output(panel.path(self.fit).with_name("extra.npz"), extra=True)
        with self.assertRaisesRegex(ValueError, "inventory"):
            panel.validate()


class ControllerTest(TestCase):
    def test_synthetic_controller_and_ordinary_prefixes(self):
        rng = np.random.default_rng(954)

        def draw(*shape):
            return rng.uniform(-0.2, 0.2, shape).astype(np.float32)

        net = policy.Weights(draw(6, 17), draw(6), draw(8, 3), draw(8), attention=True, change=40.0)
        seeds = list(range(8910500, 8910508))
        ordinary = coverage_curves._job((net, flight.BODY, seeds, 40))
        scores, events = flight.measure("long_run", net, seeds, 40, plan=panel.PLAN)
        flight._check_ticks(scores, events)
        self.assertTrue(panel._same(scores[:, 0, :2], ordinary[:, [0, 3]]))
        tracker = guard_groups._switched(net, seeds, "tracker")
        steady = coverage_curves._job((net, "tracker", seeds, 0))
        np.testing.assert_allclose(tracker[:, 3], steady[:, 2], rtol=0, atol=1e-12)
        refs = panel._references(seeds[:1], 40)
        for j, case in enumerate(panel.REFERENCES):
            actual, _ = flight.measure(case, None, seeds[:1], 40, plan=panel.PLAN)
            self.assertTrue(panel._same(actual[:, 0, :2], refs[j, :, :2]))
            first = (np.rint(actual[:, 0, 2] / flight.DT) + 1) // 2
            self.assertTrue(panel._same(first * 0.04, refs[j, :, 2]))
