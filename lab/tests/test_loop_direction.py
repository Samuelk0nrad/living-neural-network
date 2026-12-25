"""The reader can inspect W's commands. It cannot change W's real visit."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import direction, effects, policy, streaming
from lab.tests.test_loop_ablation import weights


class Direction(TestCase):
    def setUp(self):
        self.net = weights()
        self.readers = {"different": weights(9), "w3072": self.net, "same": self.net}
        self.study = {"bodies": ("cartpole", "rover"), "starts": (117, 153), "length": 7, "checks": (0, 1, 3, 5)}

    def test_tape_is_independent_of_batch_order_and_respects_both_bounds(self):
        u = np.array([[1, 0, -0.95], [-1, 0.6, 0.95]], dtype=np.float32)
        choices = direction.commands(u, (77, 99), 8)
        np.testing.assert_array_equal(choices, direction.commands(u[::-1], (99, 77), 8)[::-1])
        np.testing.assert_array_equal(choices[:, 0], u)
        self.assertTrue((abs(choices) <= 1).all())
        np.testing.assert_allclose(abs(choices[:, 1] - choices[:, 2]), [[0.1, 0.2, 0.15]] * 2, atol=1e-7)
        np.testing.assert_allclose(choices[:, 1:, 1].mean(1), u[:, 1])
        self.assertFalse(np.array_equal(choices, direction.commands(u, (77, 99), 9)))

    def test_all_forecasts_precede_forks_and_rejected_scores_never_reach_the_actor(self):
        data = direction.collect(self.readers, 1, **self.study)
        log = []
        forecast, follow = policy.Stream.forecast, effects.follow

        def read(*args):
            log.append("forecast")
            return forecast(*args)

        def branch(*args):
            log.append("branch")
            rewards = follow(*args)
            # Corrupt only measurements on rejected commands, after the lag.
            if log.count("branch") % 3 != 1:
                rewards[:, 1:] *= -1
            return rewards

        with patch.object(policy.Stream, "forecast", read), patch.object(effects, "follow", branch):
            changed = direction.collect(self.readers, 1, **self.study)
        self.assertEqual(log, (["forecast"] * 9 + ["branch"] * 3) * (2 * 2 * len(self.study["checks"])))
        self.assertFalse(np.array_equal(data["trace"], changed["trace"]))
        for field in ("actual", "commands", "forecast"):
            np.testing.assert_array_equal(data[field], changed[field])

    def test_reader_reproduces_actor_forecasts_and_full_rate_control_at_both_timings(self):
        data = direction.collect(self.readers, 1, **self.study)
        solo = direction.collect({"w3072": self.net}, 1, **self.study)
        for field in ("actual", "commands", "trace"):
            np.testing.assert_array_equal(data[field], solo[field])
        np.testing.assert_array_equal(data["forecast"][1], solo["forecast"][0])
        np.testing.assert_array_equal(data["forecast"][1], data["forecast"][2])
        self.assertFalse(np.array_equal(data["forecast"][0], data["forecast"][1]))
        for b, body in enumerate(self.study["bodies"]):
            for d, lag in enumerate((0, 40)):
                starts, length = self.study["starts"], self.study["length"]
                visit, _ = streaming.rollout(
                    self.net, body, starts, lag, length=length, schedule=np.full((length, len(starts)), 2)
                )
                np.testing.assert_allclose(data["actual"][b, d].mean(1), visit[:, 0], atol=1e-12, rtol=0)
        report = direction.summary(data, **self.study)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["w3072"], report["same"])
        early = report["w3072"]["40"]["40"]
        self.assertEqual(early["neither"], 1.0)
        self.assertEqual(early["order"]["ties"], 16)
        self.assertEqual(early["vs_w"]["ties"], 32)
        for k in ("accuracy", "weighted"):
            self.assertIsNone(early["order"][k])
        for k in ("gain_w", "gain_random", "best_w", "best_random", "random_w"):
            self.assertEqual(early[k], 0.0)
        self.assertGreater(report["w3072"]["40"]["80"]["order"]["count"], 0)

    def test_gap_sign_skill_and_value_are_different_measurements(self):
        measured = np.array([[0.875, 0.5, 0.25], [0, 0, 1], [0.5, 0.75, 0.75], [0.5, 0.5, 0.25]])
        predicted = np.array([[0, 0.25, 0], [0, 0.25, 0], [0, 0, 0.25], [0, 0, 0]])
        row = direction.metrics(predicted, measured)
        self.assertEqual(row["order"]["accuracy"], 0.5)
        self.assertEqual(row["order"]["weighted"], 0.25)
        self.assertEqual(row["order"]["ties"], 1)
        self.assertEqual(row["order"]["forecast_ties"], 1)
        self.assertEqual(row["order"]["mae"], 0.4375)
        self.assertEqual(row["order"]["bias"], 0.1875)
        self.assertEqual(row["vs_w"]["ties"], 2)
        self.assertEqual(row["neither"], 0.5)
        self.assertEqual(row["gain_random"], -0.09375)
        self.assertEqual(row["gain_random"], (2 * row["order"]["weighted"] - 1) * row["best_random"])
        self.assertEqual(row["gain_w"], np.mean([0.5, 0, 0.75, 0.375]) - measured[:, 0].mean())
        self.assertEqual(row["gain_w"], row["gain_random"] + row["random_w"])
        perfect = direction.metrics(measured + 4, measured)
        self.assertEqual(perfect["gain_w"], row["best_w"])
        self.assertEqual(perfect["gain_random"], row["best_random"])
        self.assertEqual(perfect["vs_w"]["accuracy"], 1.0)
        self.assertEqual(perfect["order"]["mae"], 0.0)
        tied = direction.metrics(0 * measured, measured)
        self.assertEqual(tied["gain_random"], 0.0)
        self.assertEqual(tied["order"]["accuracy"], 0.5)
        harmful = direction.metrics(measured[:1], measured[:1])
        self.assertEqual(harmful["order"]["accuracy"], 1.0)
        self.assertGreater(harmful["gain_random"], 0)
        self.assertLess(harmful["gain_w"], 0)

    def test_rejects_bad_identity_tape_reclosure_and_lag(self):
        data = direction.collect(self.readers, 1, **self.study)
        with self.assertRaises(ValueError):
            direction.validate(data, reversed(self.readers), **self.study)
        with self.assertRaises(ValueError):
            direction.validate({**data, "motors": data["motors"].astype(float)}, self.readers, **self.study)
        for field, ix, value in (
            ("commands", (0, 0, 0, 0, 1, 0), 0.0),
            ("commands", (0, 0, 0, 0, 1, 1), 0.5),
            ("forecast", (0, 0, 0, 0, 0, 0), np.nan),
            ("trace", (0, 0, 0, 0, 0, 0), 0.125),
            ("trace", (0, 1, 0, 0, 1, 0), 0.125),
        ):
            damaged = {**data, field: data[field].copy()}
            damaged[field][ix] = value
            with self.subTest(field=field, ix=ix), self.assertRaises(ValueError):
                direction.validate(damaged, self.readers, **self.study)

    def test_checks_leave_time_for_all_four_events(self):
        for kw in ({"checks": (0, 6)}, {"checks": (1, 1)}, {"starts": (44, 44)}, {"actor": "missing"}):
            with self.assertRaises(ValueError):
                direction.collect(self.readers, 1, **(self.study | kw))
