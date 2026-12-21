"""Matched endpoint supervision with a measured or stop-gradient first movement."""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from lab.continual import (
    balanced,
    forecast_feedback,
    latency_training,
    rank_training,
    reached_branches,
)
from lab.transfer.model import SCALE


class ForecastFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.net = balanced.BalancedProbe(340, "motion", True, width=8, features=7)
        # Exercise the derivative through the gain network beyond its zero initialization.
        self.net.importance[-1][:] = np.linspace(-0.2, 0.2, 7)
        delay_ticks = latency_training.delays(340, 2, 8, "ends")
        labels = reached_branches.labelled(
            340, 2, 8, self.net.history, variant="future", ticks=4, delay_ticks=delay_ticks
        )
        self.data = tuple(x[::7] for x in rank_training.pack_branches(*labels, self.net.history, zero=True))

    def test_teacher_uses_measured_offset_and_clipped_history_but_no_new_reward_or_gain(self):
        packed, actions, target = self.data
        motors, sensors = actions.shape[-1], target.shape[-1] - 1
        split = motors + sensors
        target[0, 0, 0, 0] = 9 * SCALE
        changes = target[..., :-1].reshape(-1, 2, sensors)
        past = packed[:, :-1, :split].repeat(2, axis=0)
        commands = actions.reshape(-1, motors)
        updated = np.roll(past, -1, axis=1)
        updated[:, -1, :motors] = commands
        updated[:, -1, motors:] = np.clip(changes[:, 0] / SCALE, -4, 4)
        first = self.net.dynamics._forward(past, commands)[0]
        second = self.net.dynamics._forward(updated, commands)[0]
        objective = forecast_feedback.SeparateSteps(self.net, 60.0, case="teacher")
        with patch.object(objective, "_endpoint_loss", wraps=objective._endpoint_loss) as score:
            objective.loss_and_gradients(*self.data)
        context, position, memory, prediction, measured, rewards = score.call_args.args
        np.testing.assert_array_equal(context, past.repeat(2, axis=0))
        np.testing.assert_array_equal(position, packed[:, -1, motors:split].repeat(4, axis=0))
        np.testing.assert_array_equal(memory, packed[:, :-1, split:].repeat(4, axis=0))
        np.testing.assert_array_equal(prediction[::2], first)
        np.testing.assert_array_equal(prediction[1::2], changes[:, 0] / SCALE + second)
        np.testing.assert_array_equal(measured, changes.cumsum(axis=1).reshape(-1, sensors))
        np.testing.assert_array_equal(rewards, target[..., -1].ravel())

    def test_detached_forward_matches_path_but_changes_dynamics_gradient(self):
        path = rank_training.RankLoss(self.net, 60.0)
        detached = forecast_feedback.SeparateSteps(self.net, 60.0, case="detached")
        loss, grad = path.loss_and_gradients(*self.data)
        other, stopped = detached.loss_and_gradients(*self.data)
        self.assertEqual(loss, other)
        k = len(self.net.dynamics.weights)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(grad[:k], stopped[:k], strict=True)))
        for a, b in zip(grad[k:], stopped[k:], strict=True):
            np.testing.assert_array_equal(a, b)

    def test_finite_differences_including_the_fixed_bridge_for_detachment(self):
        rng = np.random.default_rng(340)
        packed, actions, target = self.data
        motors = actions.shape[-1]
        past = packed[:, :-1, : motors + target.shape[-1] - 1].repeat(2, axis=0)
        first = self.net.dynamics._forward(past, actions.reshape(-1, motors))[0]
        for case in ("teacher", "detached"):
            obj = forecast_feedback.SeparateSteps(self.net, 60.0, case=case)
            loss, gradient = obj.loss_and_gradients(*self.data)
            # A stop-gradient is a partial derivative with the anchor frozen
            # at the unperturbed prediction. The teacher needs no intervention.
            frozen = patch.object(obj, "_anchor", return_value=(first, SCALE * first))
            with frozen if case == "detached" else nullcontext():
                self.assertEqual(loss, obj.loss_and_gradients(*self.data)[0])
                for w, g in zip(self.net.weights, gradient, strict=True):
                    prior = w.copy()
                    d = rng.normal(size=w.shape)
                    step = 1e-6
                    w[:] = prior + step * d
                    hi = obj.loss_and_gradients(*self.data)[0]
                    w[:] = prior - step * d
                    lo = obj.loss_and_gradients(*self.data)[0]
                    w[:] = prior
                    analytic = np.sum(d * g)
                    self.assertAlmostEqual(analytic, (hi - lo) / (2 * step), delta=1e-7 + 1e-5 * abs(analytic))

    def test_worlds_branches_labels_and_optimizer_schedule_are_paired(self):
        with patch.object(latency_training, "train", return_value=0) as train:
            for case in forecast_feedback.CASES:
                forecast_feedback.fit(340, case, episodes=32, epochs=1)
        self.assertEqual(train.call_count, 3)
        reference = train.call_args_list[0].args[1]
        for call in train.call_args_list:
            obj, rows, init = call.args
            self.assertEqual((obj.strength, init, call.kwargs), (60.0, 340, {"epochs": 1, "batch": 32}))
            for original, paired in zip(reference, rows, strict=True):
                for a, b in zip(original, paired, strict=True):
                    np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            forecast_feedback.fit(340, "unknown", episodes=32, epochs=1)
