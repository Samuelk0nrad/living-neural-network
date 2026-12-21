"""Causality, parameter controls and exact alignment of online and training computations."""

import importlib.util
import unittest

import numpy as np

from lab.continual import balanced, branch_training, selection
from lab.continual.attention import examples, trust
from lab.continual.context import ContextAgent


class LearnedTrustTests(unittest.TestCase):
    def setUp(self):
        self.base = balanced.BalancedProbe(93, "motion", True)
        self.rng = np.random.default_rng(42)

    def fitted(self, case):
        w = trust.initialize(27, case)
        for value in w.values():
            value += self.rng.normal(scale=0.2, size=value.shape)
        return w

    def test_fair_parameter_counts_and_initialization(self):
        for case, expected in (("local", 5367), ("attention", 5367), ("age", 4076), ("short", 5367)):
            w = trust.initialize(0, case)
            model = trust.configure(self.base, case, w)
            self.assertEqual(sum(a.size for a in model.weights), expected)
            past = self.rng.normal(size=(8, 6))
            memory = self.rng.normal(size=(model.reward_window, 6))
            queries = self.rng.normal(size=(5, 4))
            ordinary = selection.configure(self.base, "p0.001")
            for n in (0, 1, 7, model.reward_window):
                memory[:, -1] = np.arange(len(memory)) >= len(memory) - n
                expected_scores = ordinary.score(queries, ordinary.adjust(memory, past))
                scores = model.score(queries, model.adjust(memory, past))
                np.testing.assert_allclose(scores, expected_scores, atol=1e-10, rtol=0)
        with self.assertRaises(ValueError):
            trust.configure(self.base, "short", {"wrong": np.zeros(2)})

    def test_design_for_varied_visits_and_stationary_control(self):
        for layout in range(4):
            rows = examples.visits(341, layout, 32, varied=True)
            fixed = examples.visits(341, layout, 32, varied=False)
            original = branch_training.base_dataset(341, layout, 32, 8)
            for a, b in zip(original, (fixed[0][:, -9:], *fixed[1:]), strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(rows[1], fixed[1])
            np.testing.assert_array_equal(rows[0][..., :-2], fixed[0][..., :-2])
            np.testing.assert_array_equal(rows[2][..., :-1], fixed[2][..., :-1])
            y = rows[2][..., -1]
            changed = (y != fixed[2][..., -1]).reshape(32, -1).any(axis=1)
            self.assertEqual(changed.sum(), 16)
            # Every recorded first endpoint becomes a real observation four steps back at the next fork.
            past = rows[0].reshape(32, 8, 19, -1)
            np.testing.assert_array_equal(y[:, 0, 0].reshape(32, 8)[:, :-1], past[:, 1:, -5, -2])

    def test_causal_predictions_match_two_step_online_forecasts(self):
        for layout in range(4):
            packed, actions, y = examples.visits(341, layout, 8, varied=True)
            rows = examples.prepare(self.base, packed, actions, y)
            changed = examples.prepare(self.base, packed, actions, self.rng.normal(size=y.shape))
            for k, a in rows.items():
                if k != "target":
                    np.testing.assert_array_equal(a, changed[k])
            altered = examples.prepare(self.base, packed, -actions, y)
            for k in ("base", "inputs", "reward", "valid", "gram"):
                np.testing.assert_array_equal(rows[k], altered[k])
            for case, (mode, h, _) in trust.LEARNED.items():
                weights = self.fitted(case)
                net = trust.configure(self.base, case, weights)
                agent = ContextAgent(net, "frozen", 11)
                m, s = actions.shape[-1], y.shape[-1] - 1
                agent.connect(s + 1, m)
                predicted = examples.predict(examples.window(rows, h), weights, mode, np.eye(h))
                for i in [0, 1, 2, 4, 7, len(y) - 1]:
                    obs = np.append(packed[i, -1, m : m + s], 0)
                    agent.past[:] = packed[i, -9:-1, : m + s]
                    agent.memory[:] = packed[i, -h - 1 : -1, m + s :]
                    memory = agent.memory.copy()
                    actual = agent.forecasts(obs, actions[i], horizon=2)
                    np.testing.assert_allclose(predicted[i], actual.ravel(), atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(agent.memory, memory)

    def test_mask_and_independent_motor_sensor_permutations(self):
        for s, m in ((1, 1), (6, 3), (38, 4)):
            net = trust.configure(self.base, "attention", self.fitted("attention"))
            a = ContextAgent(net, "frozen", 0)
            a.connect(s + 1, m)
            a.memory[-13:, :-1] = self.rng.normal(size=(13, s + 1))
            a.memory[-13:, -1] = 1
            a.past[:] = self.rng.normal(size=(8, s + m))
            observation = a.memory[-1, :-1].copy()
            commands = self.rng.normal(size=(21, m))
            predicted = a.forecasts(observation, commands, horizon=2)
            a.memory[:5, :-1] = 1e5
            np.testing.assert_array_equal(predicted, a.forecasts(observation, commands, horizon=2))
            sensor, motor = self.rng.permutation(s), self.rng.permutation(m)
            a.memory[:, :s] = a.memory[:, sensor]
            a.past = a.past[:, np.concatenate((motor, m + sensor))]
            obs = np.append(observation[sensor], observation[-1])
            actual = a.forecasts(obs, commands[:, motor], horizon=2)
            np.testing.assert_allclose(predicted, actual, atol=1e-10, rtol=0)
            self.assertEqual(np.argmax(predicted.sum(1)), np.argmax(actual.sum(1)))

    def test_direct_primal_fit_matches_weighted_kernel(self):
        for h in (1, 3, 18):
            x = self.rng.normal(size=(h, 5))
            weight = self.rng.uniform(0, 1, h)
            reward, base = self.rng.normal(size=(2, h))
            u, c = trust.solve(base, reward, 1 + x @ x.T, weight, np.eye(h))
            z = np.column_stack((x, np.ones(h)))
            system = z.T @ np.diag(weight) @ z + trust.PENALTY * np.eye(z.shape[1])
            coeff = np.linalg.solve(system, z.T @ (weight * (reward - base)))
            centered = base - np.average(base, weights=weight)
            s = np.clip((weight * centered) @ reward / (0.001 + weight @ (centered**2)), 0, 1)
            expected = (1 - s) * (z @ coeff) + s * np.average(z @ coeff, weights=weight)
            np.testing.assert_allclose((x @ x.T) @ u + c, expected, rtol=0, atol=1e-11)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_optional_gradient_against_numpy_finite_differences(self):
        import torch

        rows = examples.prepare(self.base, *examples.visits(341, 1, 8, varied=True))
        for case in ("age", "local", "attention", "short"):
            rule = self.fitted(case)
            mode, h, _ = trust.LEARNED[case]
            raw = examples.window(rows, h)
            data = {k: torch.tensor(a) for k, a in raw.items()}
            w = {k: torch.tensor(a, requires_grad=True) for k, a in rule.items()}
            y = examples.predict(data, w, mode, torch.eye(h, dtype=torch.float64), xp=torch)
            examples.loss(y, data["target"]).backward()
            for k, param in w.items():
                self.assertTrue(torch.isfinite(param.grad).all())
                direction = self.rng.normal(size=rule[k].shape)
                direction /= np.linalg.norm(direction)
                estimates = []
                for sign in (-1, 1):
                    moved = {**rule, k: rule[k] + sign * direction * 1e-5}
                    y = examples.predict(raw, moved, mode, np.eye(h))
                    estimates.append(examples.loss(y, raw["target"]))
                derivative = (estimates[1] - estimates[0]) / 2e-5
                self.assertAlmostEqual(derivative, np.sum(param.grad.numpy() * direction), delta=2e-7)
