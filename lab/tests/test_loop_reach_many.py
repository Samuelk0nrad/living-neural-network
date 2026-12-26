"""Portable checks of the exploratory three- and five-joint reaches."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import reach_many as probe


class ReachMany(TestCase):
    def test_offline_report_and_identity(self):
        with patch.object(probe.capacity, "model", side_effect=AssertionError("unexpected inference")):
            data = probe.summary()
            read_back = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
            self.assertEqual(probe.results(read_back), probe.results(data))
            self.assertEqual([s["fit"] for s in data["sources"]], [1240, 1241, 1242])
            self.assertEqual(
                probe.validate(),
                {f"local-study/reach-many/arm-{m}.npz": probe.archive.digest(probe.path(m)) for m in (3, 5)},
            )
        with patch.object(probe.archive, "digest", return_value="changed"), self.assertRaisesRegex(ValueError, "1240"):
            probe.read(3)

    def test_geometry_and_feasibility(self):
        for m, first in ((3, 4910200), (5, 4910300)):
            data = probe.read(m)
            with np.load(probe.path(m), allow_pickle=False) as file:
                np.testing.assert_array_equal(file["seeds"], np.arange(first, first + probe.N))
            np.testing.assert_allclose(probe.arm.links(data["poses"]).sum(1), data["targets"], atol=1e-14)
            start = np.zeros(m)
            start[[0, m // 2]] = (0.5, 1.5)
            points = np.vstack((np.zeros(2), probe.arm.links(start))).cumsum(0)
            for i, pivot in enumerate(points[:-1]):
                r = np.linalg.norm(points[-1] - pivot)
                misses = abs(np.linalg.norm(data["targets"] - pivot, axis=1) - r)
                np.testing.assert_allclose(data["misses"][:, i], misses, atol=1e-14, rtol=0)
            self.assertGreater(data["misses"].min(), 0.15)
            self.assertLess(data["witness"][..., probe.FIELDS.index("worst")].max(), 1e-12)
            self.assertLess(data["witness"][..., probe.FIELDS.index("peak_command")].max(), 0.375)

    def test_shared_starts_and_first_fit_follow_up(self):
        panels = probe.summary()["arms"]
        for m, by_fit, none, all_three, frozen, other, fixed in (
            ("3", [41, 41, 42], 8, 33, 1, 5, 11),
            ("5", [29, 30, 30], 17, 22, 0, 8, 3),
        ):
            panel = panels[m]
            cases = panel["cases"]
            self.assertEqual(cases["full"]["held_by_fit"], by_fit)
            self.assertEqual(cases["full"]["visits"], 168)
            counts = panel["holds_per_start"]
            self.assertEqual((counts[0], counts[-1], sum(counts)), (none, all_three, 56))
            self.assertEqual([cases[k]["held"] for k in probe.MAIN], [sum(by_fit), frozen, 0, other])
            self.assertEqual([cases[k]["visits"] for k in (*probe.BASE, *probe.ABLATIONS)], [56] * 5)
            self.assertEqual([cases[k]["held"] for k in (*probe.BASE, *probe.ABLATIONS)], [0, 0, 56, 0, fixed])
            self.assertEqual(panel["min_moved"], int(m))
            self.assertNotIn("fixed_hand", panel["gaps"])

    def test_resample_whole_starts(self):
        for m in (3, 5):
            data = probe.read(m)
            held = {k: (data[k][..., probe.FIELDS.index("worst")] <= 0.1).astype(int) for k in ("full", "frozen_input")}
            delta = (held["full"] - held["frozen_input"]).mean(0)
            draws = np.random.default_rng([49104, m]).integers(len(delta), size=(4096, len(delta)))
            intervals = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            actual = probe._panel(m, data)["gaps"]["frozen_input"]["held"]
            np.testing.assert_allclose(actual, [delta.mean(), *intervals], atol=1e-12, rtol=0)

    def test_rotation_after_decoding_and_rescoring(self):
        seeds = [4910200, 4910201]
        w, _ = probe._world(3, seeds)
        u = np.random.default_rng(42).uniform(-1, 1, (probe.T, 2, 3))
        order, signs = w.motors
        physical = np.take_along_axis(u, order[None], 2) * signs
        shifted = np.take_along_axis(np.roll(physical, 1, axis=2) * signs, order.argsort(1)[None], 2)
        rotated, replay = probe._visit(w, seeds, "rotated", tape=u)
        expected, _ = probe._visit(w, seeds, "random", tape=shifted)
        np.testing.assert_array_equal(replay, u)
        np.testing.assert_allclose(rotated, expected, atol=1e-14, rtol=0)
        data = probe.read(3)
        for key in ("hand_path", "joint_path", "hand_net"):
            column = probe.FIELDS.index(key)
            np.testing.assert_allclose(data["full"][..., column], data["other_target"][..., column], atol=1e-13, rtol=0)

    def test_reject_modified_records(self):
        with TemporaryDirectory() as work, np.load(probe.path(3), allow_pickle=False) as original:
            root = Path(work)
            data = dict(original)
            for key, index, error in (
                ("seeds", 0, "seeds"),
                ("misses", (0, 0), "misses"),
                ("rotated", (0, 0, probe.FIELDS.index("power")), "replay power"),
                ("full", (0, 0, probe.FIELDS.index("reward")), "evidence digest"),
            ):
                with self.subTest(key=key):
                    changed = data[key].copy()
                    changed[index] += 1
                    np.savez(probe.path(3, root), **(data | {key: changed}))
                    with self.assertRaisesRegex(ValueError, error):
                        probe.read(3, root)
            with self.assertRaisesRegex(ValueError, "record set"):
                probe.validate(root)
