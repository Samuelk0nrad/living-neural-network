"""Verify the complete two-step loss and the original motion controls."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import balanced, rank_training
from lab.continual.attention import retrieval, streams
from lab.continual.context import ContextAgent


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(625)
        self.arrays = streams.labelled(9, 2, 8, 64)

    def test_padding_and_distinct_real_zero_samples(self):
        for mode in ("attention", "signed"):
            net = retrieval.Predictor(341, 41, 32, 16, mode)
            z = self.rng.normal(size=(5, 6))
            valid = np.array([0] * 24 + [1] * 8, dtype=float)
            action = self.rng.normal(size=(5, 2))
            past = self.rng.normal(size=(32, 8))
            original = net.dynamics.predict(past, action, valid=valid)
            past[:24] = 100
            np.testing.assert_array_equal(original, net.dynamics.predict(past, action, valid=valid))
            a = net.dynamics.predict(past, action, valid=valid * 0)
            b = net.dynamics.local.predict(np.zeros_like(past[-8:]), action)
            np.testing.assert_allclose(a, b, atol=1e-14)
            z[:] = 0
            active = retrieval.normalize(z[:, None, :], np.ones((5, 6)), mode)
            expected = 1 / 6 if mode == "attention" else 0
            np.testing.assert_allclose(active, expected)
            np.testing.assert_array_equal(retrieval.normalize(z[:, None, :], np.zeros((5, 6)), mode), 0)

    def test_gradients_cover_every_matrix_and_both_predictive_steps(self):
        for mode in ("attention", "signed"):
            net = retrieval.Predictor(13, 9, 32, 8, mode)
            net.importance[2][:] = self.rng.normal(0, 0.1, size=24)
            batch = streams.pack(self.arrays, 32, rows=[0, 1, 5, 8, 10, 15, 32, 67, 87])
            objective = retrieval.Objective(net, 60)
            _, gradients = objective.loss_and_gradients(*batch)
            for i, (w, gradient) in enumerate(zip(net.weights, gradients, strict=True)):
                direction = self.rng.normal(size=w.shape)
                direction /= np.linalg.norm(direction)
                saved = w.copy()
                w[:] = saved + 1e-5 * direction
                plus = objective.loss_and_gradients(*batch)[0]
                w[:] = saved - 1e-5 * direction
                minus = objective.loss_and_gradients(*batch)[0]
                w[:] = saved
                self.assertAlmostEqual(
                    (plus - minus) / 2e-5, np.sum(gradient * direction), delta=2e-7, msg=f"{mode} w{i}"
                )

    def test_history_gradient_including_motor_queries_and_lagged_sensor_responses(self):
        for mode in ("attention", "signed"):
            dyn = retrieval.Predictor(341, 41, 32, 16, mode).dynamics
            x, a, g = (self.rng.normal(size=shape) for shape in ((3, 32, 8), (3, 3), (3, 5)))
            mask = np.stack([np.arange(32) >= start for start in (0, 8, 31)])
            _, cache = dyn._forward(x, a, valid=mask)
            _, dx = dyn._backward(cache, g, with_history=True)
            np.testing.assert_array_equal(dx[~mask], 0)
            for t in (0, 2, 6, 8, 16, 29, 30, 31):
                perturb = np.zeros_like(x)
                perturb[:, t] = self.rng.normal(size=(3, 8))
                outputs = [dyn._forward(x + step * perturb, a, valid=mask)[0] for step in (1e-6, -1e-6)]
                numeric = np.sum((outputs[0] - outputs[1]) * g) / 2e-6
                self.assertAlmostEqual(numeric, np.sum(perturb * dx), delta=1e-8)

    def test_original_and_longer_mask_do_not_change_the_eight_reward_rows(self):
        reference = balanced.BalancedProbe(341, "motion", True, width=41)
        original = rank_training.RankLoss(reference, 60)
        left = original.loss_and_gradients(*streams.pack(self.arrays, 8))
        for mode in ("original", "attention", "signed"):
            h, size = (8, 0) if mode == "original" else (32, 16)
            net = retrieval.Predictor(341, 41, h, size, mode)
            if size:
                net.dynamics.projections[-1].fill(0)
            right = retrieval.Objective(net, 60).loss_and_gradients(*streams.pack(self.arrays, h))
            self.assertAlmostEqual(right[0], left[0], delta=1e-12)
            base_grad = right[1][:9] + right[1][-7:]
            for grad, target in zip(base_grad, left[1], strict=True):
                np.testing.assert_allclose(grad, target, atol=1e-12)
            self.assertEqual(net.reward_window, 8)

    def test_reordering_wires_and_scoring_each_plan_separately(self):
        for mode in ("attention", "signed"):
            for h, s, m in ((8, 1, 1), (32, 4, 3), (128, 38, 4)):
                net = retrieval.Predictor(340, 41, h, 16, mode)
                net.penalty = 0.001
                agent = ContextAgent(net, "frozen", 22)
                agent.connect(s + 1, m)
                before = self.rng.normal(size=s + 1)
                for _ in range(10):
                    change = self.rng.normal(scale=0.1, size=s + 1)
                    agent.observe(self.rng.normal(size=m), change, before=before)
                    before = before + change
                commands = self.rng.normal(size=(5, m))
                saved = deepcopy(agent)
                actual = agent.forecasts(before, commands, horizon=2)
                single = np.vstack([agent.forecasts(before, a[None], horizon=2) for a in commands])
                np.testing.assert_allclose(actual, single, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(agent.past, saved.past)
                np.testing.assert_array_equal(agent.memory, saved.memory)
                ps, pm = self.rng.permutation(s), self.rng.permutation(m)
                agent.past = agent.past[:, np.r_[pm, m + ps]]
                agent.memory[:, :s] = agent.memory[:, ps]
                permuted = agent.forecasts(np.append(before[ps], before[-1]), commands[:, pm], horizon=2)
                np.testing.assert_allclose(actual, permuted, rtol=0, atol=1e-10)
