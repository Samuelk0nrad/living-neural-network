"""Portable checks of matched arm goals, timing and motion accounting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import reach_matched as probe


class MatchedReach(TestCase):
    def test_offline_results_and_sources(self):
        with patch.object(probe.capacity, "model", side_effect=AssertionError("unexpected inference")):
            panel = probe.summary(probe.ROOT)
            self.assertEqual(probe.results(panel), probe.results(json.loads(json.dumps(panel, allow_nan=False))))
            self.assertEqual(
                probe.validate(probe.ROOT),
                {"local-study/reach-matched/visits.npz": probe.archive.digest(probe.path(probe.ROOT))},
            )
        self.assertEqual(panel["origin"], [23, 30])
        self.assertEqual(panel["excluded"], [4910301, 4910312, 4910323])
        self.assertEqual(panel["holds_per_fit"], [[28, 26, 29], [26, 29, 27]])
        self.assertEqual(panel["holds_by_origin"], [[37, 38], [46, 44]])
        for key, counts in (("hold", [83, 82]), ("touch", [85, 100]), ("late_only", [2, 2]), ("lost", [0, 16])):
            self.assertEqual(panel["scores"][key]["counts"], counts)
        with patch.object(probe.archive, "digest", return_value="wrong"), self.assertRaisesRegex(ValueError, "1240"):
            probe.read(probe.ROOT)

    def test_goals_and_paired_interval(self):
        data = probe.read(probe.ROOT)
        self.assertEqual(len(set(data["seeds"])), 53)
        self.assertGreater(data["bounds"].min(), 0.15)
        for m in (3, 5):
            poses = data[f"poses_{m}"]
            headings = poses.cumsum(1)
            tips = np.stack((np.cos(headings), np.sin(headings)), axis=-1).mean(1)
            np.testing.assert_allclose(tips, data["targets"], atol=1e-13, rtol=0)
            self.assertLess(data[f"error_{m}"].max(), 1e-12)
        held = data["full"][..., probe.reach_many.FIELDS.index("worst")] <= 0.1
        delta = (held[1].astype(float) - held[0]).mean(0)
        draws = np.random.default_rng(5012701).integers(53, size=(4096, 53))
        actual = probe.summary(probe.ROOT)["scores"]["hold"]
        np.testing.assert_allclose(actual["interval"], np.quantile(delta[draws].mean(1), [0.025, 0.975]))
        self.assertAlmostEqual(actual["delta"], -1 / 159)

    def test_arrival_and_packet_boundaries(self):
        hit = np.zeros((5, 400), bool)
        hit[0, 350:] = True
        hit[1, 351:] = True
        hit[2, 4] = True
        hit[3, 5] = True
        hit[3, -1] = True
        flags = probe._outcomes(hit)
        for key, expected in (
            ("hold", [0]),
            ("late_only", [1]),
            ("lost", [2, 3]),
            ("outside", [2]),
            ("touch", [0, 1, 2, 3]),
        ):
            self.assertEqual(np.flatnonzero(flags[key]).tolist(), expected)
        through, last = probe._windows(hit.T)
        np.testing.assert_array_equal(through.sum(0), [176, 176, 3, 3, 200])
        self.assertEqual(np.flatnonzero(last).tolist(), list(range(175, 200)))

    def test_motion_matches_independent_coast_and_endpoints(self):
        from copy import deepcopy

        seeds = [4910200, 4910202, 4910203]
        w, _ = probe.reach_many._world(5, seeds)
        w.angles[0] = w.limits[:, 1] - 0.001
        w.speed[:] = [2, -2, 1, 0.5, 1.7]
        coast = deepcopy(w)
        command = np.random.default_rng(110).uniform(-1, 1, size=w.angles.shape)
        start = np.linalg.norm(w.offset(), axis=1)
        old_offset = w.offset()
        q, speed = w.angles.copy(), w.speed.copy()
        order, signs = w.motors
        physical = np.take_along_axis(command, order, axis=1) * signs * probe.arm.JOINT_SPEED
        coast_distance = coast.step(np.zeros_like(command))[-1]
        end_distance = w.step(command)[-1]
        stats = probe._packet(q, speed, physical, w.angles, w.limits, w.targets)
        potential, free, executed, path, progress, carried = stats.T
        np.testing.assert_allclose(carried, start - coast_distance, atol=1e-14)
        np.testing.assert_allclose(progress, start - end_distance, atol=1e-14)
        np.testing.assert_allclose(path, np.linalg.norm(w.offset() - old_offset, axis=1), atol=1e-14)
        self.assertTrue((executed >= path - 1e-14).all())
        self.assertTrue((potential >= free - 1e-14).all())
        self.assertGreater(free[0], executed[0])

    def test_reject_modified_records(self):
        with TemporaryDirectory() as work, np.load(probe.path(probe.ROOT), allow_pickle=False) as file:
            root = Path(work)
            data = dict(file)
            for key, index, error in (
                ("pose_seeds", (0, 0), "pose_seeds"),
                ("seeds", 0, "seeds"),
                ("full", (0, 0, 0, 0), "original visits"),
                ("inside", (0, 0, 0, 0), "inside fraction|touch"),
                ("motion", (1, 0, 0, 0, 5), "evidence digest"),
            ):
                with self.subTest(key=key):
                    changed = data[key].copy()
                    changed[index] += 1
                    np.savez(probe.path(root), **(data | {key: changed}))
                    with self.assertRaisesRegex(ValueError, error):
                        probe.read(root)
