"""Verify that the ablations change only the requested physics or training signal."""

import unittest
from copy import deepcopy
from functools import partial

import numpy as np

from lab.continual import balanced, latency_training, motion_study, rank_training
from lab.continual.worlds import Batch


class MotionStudyTests(unittest.TestCase):
    def test_matched_command_streams_and_forks(self):
        def generate(factory):
            return rank_training.collect(
                330, 1, 0, 12, zero=True, ticks=4, delay_ticks=np.tile([0, 2], 6), batch_factory=factory
            )

        before, actions, _ = generate(Batch)
        for option in motion_study.GEOMETRY:
            factory = partial(motion_study.VariedBatch, variation=option)
            obs, commands, outcomes = generate(factory)
            np.testing.assert_array_equal(commands, actions)
            np.testing.assert_array_equal(obs[:, 0], before[:, 0])
            self.assertEqual(np.array_equal(before, obs), option == "base")
            np.testing.assert_array_equal(outcomes[:, :, 0], obs[:, rank_training.PREFIXES + 1])
            rng = np.random.default_rng([330, 30, 1, 0])
            body = factory(rng, 12, family="slide", sensors=2, motors=2, ticks=4, delay_ticks=np.tile([0, 2], 6))
            for i, j in enumerate(rank_training.PREFIXES):
                for command in commands[:, j - 3 : j].swapaxes(0, 1):
                    body.step(command)
                zero = deepcopy(body)
                held = deepcopy(body)
                for k in (0, 1):
                    zero.step(np.zeros_like(commands[:, j]))
                    held.step(commands[:, j])
                    np.testing.assert_array_equal(held.observation, outcomes[:, i, k])
                    np.testing.assert_array_equal(zero.observation, outcomes[:, i, k + 2])
                body.step(commands[:, j])

    def test_geometry_keeps_rotation_norm_and_limits_gain(self):
        for option in motion_study.GEOMETRY:
            body = motion_study.VariedBatch(np.random.default_rng(2026), 32, variation=option, family="slide")
            original = Batch(np.random.default_rng(2026), 32, family="slide")
            for _ in range(5):
                body.step(np.full((32, 2), 0.6))
            lengths = np.linalg.norm(body._axes, axis=1)
            if option in ("mixed", "compressed"):
                self.assertLess(float(lengths.min()), 0.85)
                self.assertLessEqual(float(lengths.max()), 1.0 + 1e-14)
            else:
                np.testing.assert_allclose(lengths, np.linalg.norm(original._axes, axis=1))
            if option == "turning":
                self.assertFalse(np.allclose(body._axes, body._initial_axes))
            if option == "weak":
                self.assertTrue((body._gain < original._gain).all())
            if option == "drag":
                self.assertTrue((body._drag > original._drag).all())

    def test_relative_gradient_matches_finite_differences(self):
        net = balanced.BalancedProbe(39, "motion", True, width=8, features=7)
        data = tuple(x[::5] for x in rank_training.dataset(30, 2, 4, net.history, zero=True))
        reference = rank_training.RankLoss(net, 60.0)
        base, _ = reference.loss_and_gradients(*data)
        rng = np.random.default_rng(518)
        for mode in ("fixed", "quiet", "small"):
            obj = motion_study.RelativeMotion(net, 60.0, coefficient=16.0, mode=mode)
            loss, gradients = obj.loss_and_gradients(*data)
            self.assertGreater(loss, base)
            for w, g in zip(net.weights, gradients, strict=True):
                prior = w.copy()
                direction = rng.normal(size=w.shape)
                step = 1e-6
                w[:] = prior + step * direction
                hi = obj.loss_and_gradients(*data)[0]
                w[:] = prior - step * direction
                lo = obj.loss_and_gradients(*data)[0]
                w[:] = prior
                actual = np.sum(direction * g)
                self.assertAlmostEqual(actual, (hi - lo) / (2 * step), delta=1e-7 + 1e-5 * abs(actual))

    def test_unmodified_weights_and_iterations(self):
        def unweighted(net, strength):
            return motion_study.RelativeMotion(net, strength, coefficient=0, mode="quiet")

        original, updates = latency_training.fit(330, "ends", episodes=64, epochs=1)
        control, n = motion_study.fit(330, "base", episodes=64, epochs=1, objective=unweighted)
        self.assertEqual(n, updates)
        for a, b in zip(original.weights, control.weights, strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            motion_study.fit(330, "unknown", episodes=64, epochs=1)
