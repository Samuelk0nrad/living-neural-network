"""Random inputs as anonymous motor identifiers. All simulated starts here are off study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import motor_noise as m
from lab.tests.test_loop_allocation import net


class MotorNoise(TestCase):
    def test_draws_are_matched_by_physical_time_and_use_one_fixed_rng_budget(self):
        def stream():
            return m.policy.Stream(net(34), 4, 3, [879141, 879142])

        used = {}
        policies = {}
        for key in m.METHODS:
            s = stream()
            used[key] = m.schedule(s, key, 5)
            policies[key] = s._draw(None)
        default = stream()
        expected = np.stack([default._draw(None) for _ in range(10)])
        after = default._draw(None)
        for k, v in used.items():
            np.testing.assert_array_equal(policies[k], after)
            self.assertEqual(v.shape, (5, 2, 2, 3))
            if k != "fast":
                np.testing.assert_array_equal(v[:, 0], v[:, 1])
        np.testing.assert_array_equal(used["usual"][:, 0], expected[:5])
        np.testing.assert_array_equal(used["fast"][:, 0], expected[:5])
        np.testing.assert_array_equal(used["fast"][:, 1], expected[5:])
        np.testing.assert_array_equal(used["slow"][:, 0], expected[[0, 0, 2, 2, 4]])
        np.testing.assert_array_equal(used["fixed"][:, 0], expected[[0] * 5])
        np.testing.assert_array_equal(used["shared"][:, 0], np.repeat(expected[:5, :, :1], 3, axis=-1))
        np.testing.assert_array_equal(used["zero"], 0)
        for case, n in (("bad", 5), ("fast", 0)):
            with self.assertRaises(ValueError):
                m.schedule(stream(), case, n)

    def test_full_rate_matches_existing_physics_at_both_motor_lags(self):
        for d in m.archive.DELAYS:
            for body in ("quad", "cartpole", "rover"):
                with self.subTest(lag=d, body=body):
                    v, fingerprint = m.visit(net(9), body, [879151, 879152], d, "usual", cycles=9, replay=True)
                    self.assertEqual(len(fingerprint), 64)
                    np.testing.assert_array_equal(v[:, 5], 2)
                    if body == "cartpole":
                        _, same = m.visit(net(9), body, [879151, 879152], d, "shared", cycles=9)
                        self.assertEqual(fingerprint, same)

    def test_symmetric_wire_inputs_and_persistent_independent_values(self):
        for key in ("shared", "zero", "fixed"):
            v, _ = m.visit(net(6), "arm", [879153, 879154], 40, key, cycles=8)
            if key == "fixed":
                self.assertGreater(v[:, -2].min(), 0.0)
            else:
                np.testing.assert_allclose(v[:, -2:], 0, atol=1e-6, rtol=0.0)

    def test_archive_replay_and_source_integrity(self):
        class Jobs:
            map = staticmethod(map)

        with (
            TemporaryDirectory() as directory,
            patch.object(m, "ROOT", Path(directory)),
            patch.object(m, "CYCLES", 4),
            patch.object(m, "source", return_value=(net(44), "test-weight-hash")),
            patch.object(m, "starts", return_value=(879161, 879162)),
            patch.object(m.archive, "BODIES", ("arm", "wheel")),
        ):
            key = "physics"
            i = m.cohort.FITS[0]
            m.collect(Jobs(), key, i, resume=False, replay=False)
            data = m.read(key, i)
            m.collect(Jobs(), key, i, resume=False, replay=True)
            m.collect(Jobs(), key, i, resume=True, replay=False)
            with self.assertRaises(FileExistsError):
                m.collect(Jobs(), key, i, resume=False, replay=False)
            for change in ({"source": "other"}, {"starts": data["starts"][::-1]}, {"other": 0}, {"cycles": 15}):
                with self.assertRaises(ValueError):
                    m.check(key, i, {**data, **change})
            v = data["values"].copy()
            v[m.METHODS.index("shared"), 1, 1, 1, 0] += 0.01
            with self.assertRaises(ValueError):
                m.check(key, i, {**data, "values": v})
            data["values"][1, 0, 1, 0, 3] += 1
            m.archive.output(m.path(key, i), **data)
            with self.assertRaises(AssertionError):
                m.collect(Jobs(), key, i, resume=False, replay=True)

    def test_blocks_and_report_keep_the_two_body_partitions_distinct(self):
        n = len(m.cohort.FITS)
        self.assertEqual(
            [s for i in m.cohort.FITS for s in m.starts(i)], list(range(730000, 730000 + m.cohort.LIVES * n))
        )
        motors = np.asarray([m.motion_check.body(k, 879173).motors for k in m.archive.BODIES])
        x = np.zeros((n, len(m.METHODS), len(motors), 2, m.cohort.LIVES, len(m.FIELDS)))
        # A change in one training block on one single-motor transfer body.
        index = m.archive.BODIES.index("wheel")
        x[0, 1, index, :, :, 0] = 0.5
        out = m.summarize(x, motors)
        test = out["fast"]
        self.assertEqual(test["main"]["change"]["gain"], 0.0)
        self.assertEqual(test["multiple"]["change"]["gain"], 0.0)
        self.assertEqual(test["transfer"]["change"]["positive"], 1)
        self.assertAlmostEqual(test["transfer"]["change"]["gain"], 0.5 / (4 * n))
        self.assertAlmostEqual(test["single"]["change"]["gain"], 0.5 / (3 * n))
        self.assertIn("Fixed by wire", m.results({"physics": out}))
        json.dumps(out, allow_nan=False)
        with self.assertRaises(ValueError):
            m.summarize(x[:-1], motors)
