"""Verify cumulative flight records on development starts and synthetic event tapes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import anchors, archive, coverage, coverage_eval, streaming
from lab.continual.loop import flight as f
from lab.worlds.drone import Drone

STARTS = (9324483, 9324484)


class FlightTest(unittest.TestCase):
    def test_native_prefix_and_no_reset_at_20_seconds(self):
        net = coverage.model("parent", f.FITS[0])
        for delay in archive.DELAYS:
            seeds = [STARTS[delay // 40]]
            first, _ = streaming.rollout(net, f.BODY, seeds, delay, schedule=np.full((250, 1), 2))
            whole, _ = streaming.rollout(net, f.BODY, seeds, delay, schedule=np.full((750, 1), 2), length=750)
            results, events = f.measure("parent", net, seeds, delay)
            self.assertEqual(events.shape, (1, 3000))
            np.testing.assert_array_equal(results[:, 0, :2], first[:, [0, 3]])
            np.testing.assert_array_equal(results[:, 1, :2], whole[:, [0, 3]])
            f._check_ticks(results, events)

    def test_reference_prefixes_and_real_targets_in_hover(self):
        seed = STARTS[0]
        for case, row in anchors.references(f.BODY, [seed], 40).items():
            values, events = f.measure(case, None, [seed], 40)
            f._check_ticks(values, events)
            np.testing.assert_array_equal(values[:, 0, :2], row[:, :2])
            self.assertEqual((np.rint(values[0, 0, 2] / 0.02) + 1) // 2 * 0.04, row[0, 2])

        # With no delay an expert aimed at launch can remain exactly there.
        # Run the constant equal-thrust solution against the genuine target.
        expected = Drone(seed=1000 * seed, raw=True)
        rewards, distance = [], []
        targets = set()
        for _ in range(3000):
            rewards.append(expected.step({"rotors": np.full(2, 0.25)}))
            targets.add(tuple(expected.target))
            distance.append(np.linalg.norm(expected.target - expected.pos))
        self.assertGreater(len(targets), 2)
        self.assertGreater(min(distance), 0.0)
        hover, events = f.measure("hover", None, [seed], 0)
        self.assertFalse(events.any())
        for j, stop in enumerate(f.TICKS):
            np.testing.assert_allclose(
                hover[0, j],
                [np.mean(rewards[:stop]), 0, stop * 0.02, stop, stop, sum(distance[:stop])],
                rtol=1e-12,
            )

    def test_sign_is_read_only_and_predicts_initial_torque(self):
        strata = set()
        for seed in STARTS:
            visit = f._Flight(seed)
            with patch.object(f.motion_check, "body", return_value=visit.body):
                agree = f.same_sign(seed)
            self.assertEqual(visit.body._wiring.last, {})
            visit.move(np.ones(2), 0)
            self.assertEqual(agree, visit.body._world.spin == 0)
            strata.add(agree)
        self.assertEqual(strata, {True, False})

    def test_crash_counts_as_exposure_and_relaunch_does_not(self):
        visit = f._Flight(STARTS[0])
        body = visit.body
        world = body._world
        world.pos[1] = -1
        action = np.zeros(2)
        body.step(action, ticks=1, on_tick=visit._after_tick)
        self.assertEqual(visit.summary(), (1, 0.02, 1, 0, 0.0))
        body.step(action, ticks=50, on_tick=visit._after_tick)
        self.assertEqual(world.down, 0)
        self.assertEqual(visit.summary(), (1, 0.02, 1, 0, 0.0))
        body.step(action, ticks=1, on_tick=visit._after_tick)
        self.assertEqual(visit.summary(), (1, 0.02, 2, 1, np.linalg.norm(world.target - world.pos)))

    def test_boundary_and_impossible_recovery_tapes(self):
        events = np.zeros((2, 3000), dtype=bool)
        events[0, 999] = True
        events[1, 2999] = True
        rows = np.array(
            [
                [[0, 1, 20, 1000, 999, 300], [0, 1, 20, 2950, 2949, 900]],
                [[0, 0, 20, 1000, 1000, 300], [0, 1, 60, 3000, 2999, 900]],
            ],
            dtype=float,
        )
        f._check_ticks(rows, events)
        events[0, 1049] = True
        with self.assertRaisesRegex(ValueError, "during forced recovery"):
            f._check_ticks(rows, events)
        events[0, 1049] = False
        invalid = rows.copy()
        invalid[0, 0, 0] = 1.0
        with self.assertRaisesRegex(ValueError, "Impossible flight reward"):
            f._check_ticks(invalid, events)
        for field in range(6):
            invalid = rows.copy()
            invalid[0, 1, field] = -1
            with self.subTest(field=field), self.assertRaises(ValueError):
                f._check_ticks(invalid, events)

    def test_controller_and_reference_inputs_are_separate(self):
        for case, net, starts, delay in (
            ("parent", None, STARTS, 0),
            ("hover", object(), STARTS, 0),
            ("zero", None, (), 40),
            ("expert", None, STARTS, 20),
            ("rank", None, STARTS, 0),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                f.measure(case, net, starts, delay)

    def test_archive_replay_and_reference_checks(self):
        class Local:
            map = staticmethod(map)

        def fake_visit(job, *, plan=f.PLAN):
            self.assertEqual(plan, f.PLAN)
            case, _, delay = job
            rows = np.zeros(f.SHAPE[2:])
            rows[..., 0] = (f.CASES.index(case) + (0 if case == "zero" else delay)) / 100
            rows[..., 2] = f.WINDOWS
            rows[..., 3] = rows[..., 4] = f.TICKS
            rows[..., 5] = [500, 1400]
            return rows, np.zeros(f.EVENT_SHAPE[2:], dtype=bool)

        i = f.FITS[0]
        native = {k: np.zeros(shape) for k, shape in coverage_eval.shapes().items()}
        for case in f.CASES[:-1]:
            for d, delay in enumerate(archive.DELAYS):
                rows, _ = fake_visit((case, i, delay))
                if case in coverage.ALL:
                    native["values"][coverage_eval.CASES.index(case), archive.BODIES.index(f.BODY), d, :, 0] = rows[
                        :, 0, 0
                    ]
                else:
                    native[case][coverage_eval.ANCHORS[case].index(f.BODY), d] = rows[:, 0, :3]
        with (
            TemporaryDirectory() as root,
            patch.object(coverage, "ROOT", Path(root)),
            patch.object(archive, "digest", side_effect=lambda p: p.stem.ljust(64, "0")),
            patch.object(coverage_eval, "starts", return_value=tuple(range(9908000, 9908008))),
            patch.object(coverage_eval, "read", return_value=native),
            patch.object(f, "_job", side_effect=fake_visit),
        ):
            f.collect(Local, i, resume=False, replay=False)
            with self.assertRaises(FileExistsError):
                f.collect(Local, i, resume=False, replay=False)
            with self.assertRaises(ValueError):
                f.collect(Local, i, resume=True, replay=True)
            f.collect(Local, i, resume=True, replay=False)
            f.collect(Local, i, resume=False, replay=True)
            data = f.read(i)
            self.assertEqual(data["values"].shape, (10, 2, 8, 2, 6))
            self.assertEqual(data["events"].shape, (10, 2, 8, 3000))
            with self.assertRaisesRegex(ValueError, "signs"):
                f.check(i, data | {"same_sign": ~data["same_sign"]})
            for case in ("parent", "lag", "expert", "zero"):
                altered = data["values"].copy()
                altered[f.CASES.index(case), :, 0, 0, 0] += 0.01
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, "native panel"):
                    f.check(i, data | {"values": altered})
            data["values"][-1, 1, 0, 1, -1] += 0.5
            archive.output(f.path(i), **data)
            with self.assertRaisesRegex(AssertionError, "Different flight replay"):
                f.collect(Local, i, resume=False, replay=True)
            with self.assertRaisesRegex(ValueError, "inventory"):
                f.validate()
