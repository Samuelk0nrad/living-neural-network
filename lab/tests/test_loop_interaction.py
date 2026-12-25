"""Interaction between commands should require the proposed values to meet before readout."""

import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import effects, interaction, policy, streaming
from lab.tests.test_loop_ablation import weights


class MotorInteraction(TestCase):
    def setUp(self):
        self.net = weights()
        self.study = {"bodies": ("quad", "arm"), "starts": (130, 170), "checks": (0, 1, 4), "length": 6}
        self.readers = {"joint": replace(self.net, query="joint"), "w3072": self.net}

    def test_both_ranges_use_the_same_two_distinct_ports_and_leave_the_rest_alone(self):
        u = np.array([[0.95, -0.95, 1, -1], [1, -1, 1, -1]], np.float32)
        c = interaction.commands(u, (130, 170), 1)
        np.testing.assert_array_equal(c[:, 0], u)
        np.testing.assert_array_equal(interaction.commands(u[::-1], (170, 130), 1)[::-1], c)
        for row, original in zip(c, u, strict=True):
            (i,) = np.flatnonzero(row[1] != row[3])
            (j,) = np.flatnonzero(row[1] != row[2])
            self.assertNotEqual(i, j)
            for other in set(range(4)) - {i, j}:
                np.testing.assert_array_equal(row[:, other], original[other])
            np.testing.assert_allclose(row[1:5, [i, j]], interaction.SIGNS * 0.7)
            local = np.clip(original[[i, j]] + 0.1 * interaction.SIGNS, -1, 1)
            np.testing.assert_array_equal(row[5:, [i, j]], local)
        with self.assertRaises(ValueError):
            interaction.collect(self.readers, 1, **(self.study | {"bodies": ("cartpole",)}))

    def test_only_a_second_pass_that_has_seen_the_proposal_can_mix_motor_effects(self):
        # A single feature depends nonlinearly on both motor context and the local command.
        mix = np.zeros((2, 11), np.float32)
        mix[0, [2, 5]] = [1.3, 1.0]
        read = np.zeros((8, 1), np.float32)
        read[2, 0] = 2.0
        net = policy.Weights(mix, np.array([0.6, 2], np.float32), read, np.zeros(8, np.float32))
        sizes = {}
        for mode in ("single", "prepare", "joint"):
            agent = policy.Stream(replace(net, query=mode), 1, 2, [70])
            u = agent.receive([[0.0]], [0.0])
            h = agent.h.copy()
            corners = interaction.commands(u, [70], 0)[:, 1:5]
            forecast = np.stack([agent.forecast(c)[1] for c in corners.swapaxes(0, 1)], axis=-1)
            np.testing.assert_array_equal(h, agent.h)
            sizes[mode] = interaction.metrics(forecast, forecast)["max_abs_prediction"]
        self.assertLess(max(sizes["single"], sizes["prepare"]), 1e-6)
        self.assertGreater(sizes["joint"], 0.05)

    def test_flip_accuracy_counts_motor_pairs_and_actual_flips_separately(self):
        truth = np.array([[1, -1, -1, 1]])
        additive = np.array([[1, 0, 0, -1]])
        row = interaction.metrics(additive, truth)
        self.assertEqual(row["flip_count"], 2)
        self.assertEqual(row["case_flip_count"], 1)
        self.assertEqual(row["predicted_flips"], 0)
        self.assertEqual(row["mae"], 4)
        self.assertEqual(row["zero_mae"], row["mae"])
        self.assertEqual(row["flip_edge"], 0.5)
        self.assertEqual(row["flip_both"], 0)
        for scale, both, robust in ((0, 0.25, 0), (1e-8, 1, 0), (1, 1, 1)):
            test = interaction.metrics(scale * truth, truth)
            self.assertEqual(test["flip_both"], both)
            self.assertEqual(test["robust_both"], robust)
        small = interaction.metrics(truth, interaction.MIN_GAP * truth / 2)
        self.assertEqual(small["active_count"], 1)
        self.assertEqual(small["flip_count"], 0)
        self.assertIsNone(small["flip_edge"])
        one = interaction.metrics(additive, np.array([[0.8, -0.9, 0.2, -0.4]]))
        self.assertEqual(one["flip_fraction"], 0.5)
        self.assertEqual(one["case_flip_fraction"], 1)
        self.assertEqual(one["order"]["accuracy"], 0.75)
        self.assertAlmostEqual(one["order"]["weighted"], 2.9 / 3.4)

    def test_forecasts_are_locked_before_any_branch_and_rejected_scores_do_not_leak(self):
        data = interaction.collect(self.readers, 1, **self.study)
        forecast, follow = policy.Stream.forecast, effects.follow
        log = []

        def read(*args):
            log.append("estimate")
            return forecast(*args)

        def branch(*args):
            log.append("measure")
            rewards = follow(*args)
            if log.count("measure") % 9 != 1:
                rewards[:, 1:] *= -1
            return rewards

        with patch.object(policy.Stream, "forecast", read), patch.object(effects, "follow", branch):
            altered = interaction.collect(self.readers, 1, **self.study)
        self.assertEqual(log, (["estimate"] * 18 + ["measure"] * 9) * 12)
        self.assertFalse(np.array_equal(data["trace"], altered["trace"]))
        for key in ("commands", "forecast", "actual"):
            np.testing.assert_array_equal(data[key], altered[key])

    def test_full_rate_queue_and_reclosure(self):
        data = interaction.collect(self.readers, 1, **self.study)
        report = interaction.summary(data, **self.study)
        json.dumps(report, allow_nan=False)
        for b, body in enumerate(self.study["bodies"]):
            for d, delay in enumerate((0, 40)):
                visits, _ = streaming.rollout(
                    self.net, body, self.study["starts"], delay, length=6, schedule=np.full((6, 2), 2)
                )
                np.testing.assert_allclose(visits[:, 0], data["actual"][b, d].mean(1), atol=1e-12, rtol=0)
        for kind in ("wide", "local"):
            row = report["w3072"]["40"][kind]
            self.assertIsNone(row["40"]["order"]["accuracy"])
            self.assertEqual(row["40"]["zero_mae"], 0)
            self.assertEqual(row["40"]["order"]["ties"], 48)
            self.assertGreater(row["160"]["order"]["count"], 0)
            self.assertLess(row["160"]["max_abs_prediction"], 1e-6)
        for key, index in (
            ("commands", (0, 0, 0, 0, 8, 0)),
            ("trace", (0, 0, 0, 0, 0, 2)),
            ("trace", (0, 1, 0, 0, 3, 0)),
        ):
            damaged = {**data, key: data[key].copy()}
            damaged[key][index] = 0.125
            with self.assertRaises(ValueError):
                interaction.validate(damaged, self.readers, **self.study)
