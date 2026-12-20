import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import wire_probe as probe
from lab.continual.context import ContextAgent, ContextPredictor, examples
from lab.continual.data import with_reward
from lab.continual.goals import shifted_examples
from lab.continual.worlds import generate
from lab.transfer.model import SCALE


class WireProbeTests(unittest.TestCase):
    def setUp(self):
        self.obs, self.u, self.r = generate(np.random.default_rng(42), 3, 12, family="contact", sensors=5, motors=3)
        self.data = shifted_examples(examples, 21)(self.obs, self.u, self.r, 8)

    def test_padding_observed_zeros_and_scale(self):
        memory = np.zeros((8, 5))
        memory[:3, :-1] = 37
        memory[3:, :-2] = np.array([[0, -2, 0.1], [1, 0, 0.1], [3, 0, 0.1], [0, 1, 0.1], [-1, 0, 0.1]])
        memory[3:, -2] = [0, 1, 2, -2, 0]
        memory[3:, -1] = 1
        signal = probe.reward_products(memory)
        np.testing.assert_array_equal(signal[:3], 0)
        np.testing.assert_array_equal(signal[:, -1], 0)
        valid = memory[3:, [0, 1, 3]]
        z = (valid - valid.mean(axis=0)) / valid.std(axis=0)
        np.testing.assert_allclose(signal[3:, :2], z[:, :2] * z[:, -1:], atol=1e-14)
        altered = memory.copy()
        altered[:, :-1] *= [0.25, 4, 10, 0.5]
        altered[:, :-1] += [1, 0, -1, 2]
        np.testing.assert_allclose(probe.reward_products(altered), signal, atol=1e-14)
        for n in (0, 1):
            cold = np.zeros((8, 5))
            cold[:n] = memory[-1]
            np.testing.assert_array_equal(probe.reward_products(cold), 0)

    def test_matched_weights_and_original_motion_baseline(self):
        baseline = ContextPredictor(21, weighted=True)
        motion, reward = (probe.WireProbe(21, mode) for mode in ("motion", "reward"))
        for model in (motion, reward):
            self.assertEqual(sum(w.size for w in model.weights), 4058)
            for a, b in zip(model.weights, baseline.weights, strict=True):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(model.loss_and_gradients(*self.data)[0], baseline.loss_and_gradients(*self.data)[0])
        for model in (motion, baseline):
            model.importance[-1][:] = np.linspace(-0.2, 0.3, 24)
        loss, gradients = baseline.loss_and_gradients(*self.data)
        trial, actual = motion.loss_and_gradients(*self.data)
        self.assertEqual(loss, trial)
        for a, b in zip(gradients, actual, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_gradients_and_training_scores_match_frozen_planning(self):
        rng = np.random.default_rng(1)
        model = probe.WireProbe(21, "reward", width=8, features=7)
        model.importance[-1][:] = rng.normal(0, 0.3, 7)
        packed, commands, targets = self.data
        loss, grads = model.loss_and_gradients(*self.data)
        for w, g in zip(model.weights, grads, strict=True):
            initial = w.copy()
            direction = rng.normal(size=w.shape)
            eps = 1e-6
            w[:] = initial + eps * direction
            high = model.loss_and_gradients(*self.data)[0]
            w[:] = initial - eps * direction
            low = model.loss_and_gradients(*self.data)[0]
            w[:] = initial
            self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=2e-8)
        delta, scores = [], []
        for record, action in zip(packed, commands, strict=True):
            past, memory = record[:-1, :8], record[:-1, 8:]
            change = model.dynamics.predict(past, action[None])
            delta.append(change[0])
            scores.append(model.score(record[-1, 3:8] + change, model.adjust(memory, past))[0])
        residual = (np.array(delta) - targets[:, :-1]) / SCALE
        expected = np.mean(np.hypot(1, residual) - 1) + 0.5 * np.mean((scores - targets[:, -1]) ** 2)
        self.assertAlmostEqual(loss, expected, places=12)

    def test_only_completed_rewards_affect_a_query_and_wire_order_is_anonymous(self):
        model = probe.WireProbe(21, "reward")
        model.importance[-1][:] = np.linspace(-0.3, 0.3, 24)
        agent = ContextAgent(model, "frozen", 21)
        agent.connect(6, 3)
        frames = with_reward(self.obs, self.r)[0]
        for t, command in enumerate(self.u[0]):
            changed = self.r.copy()
            changed[:, t:] += 17
            packed, _, _ = examples(self.obs, self.u, changed, 8)
            np.testing.assert_allclose(agent.memory, packed[t, :-1, 8:], atol=1e-14)
            before = agent.memory.copy()
            scores = agent.forecasts(frames[t], self.u[1], horizon=2)
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_array_equal(agent.memory, before)
            # Changing all labels from this query onward must preserve its scores.
            past, memory = packed[t, :-1, :8], packed[t, :-1, 8:]
            readings = packed[t, -1, 3:8] + model.dynamics.predict(past, self.u[1])
            expected = model.score(readings, model.adjust(memory, past))
            np.testing.assert_allclose(scores[:, 0], expected, atol=1e-12)
            agent.observe(command, frames[t + 1] - frames[t], before=frames[t])
        order = [4, 0, 2, 1, 3]
        original = model.adjust(agent.memory, agent.past)
        swapped = model.adjust(
            agent.memory[:, order + [5, 6]], np.hstack((agent.past[:, :3], agent.past[:, 3:][:, order]))
        )
        np.testing.assert_allclose(swapped[2], original[2][order], atol=1e-14)
        np.testing.assert_allclose(
            model.score(self.obs[0][:, order], swapped), model.score(self.obs[0], original), atol=1e-12
        )

    def test_interventions_change_only_the_gain_input(self):
        packed = self.data[0]
        for mode, diagnostic in probe.DIAGNOSTICS.items():
            net = probe.WireProbe(21, mode)
            net.importance[-1][:] = np.linspace(-0.4, 0.4, 24)
            altered = net.diagnostic()
            self.assertEqual(altered.mode, diagnostic)
            with self.assertRaises(ValueError):
                altered.loss_and_gradients(*self.data)
            with self.assertRaises(ValueError):
                probe.WireProbe(21, diagnostic)
            self.assertTrue(all(a is b for a, b in zip(net.weights, altered.weights, strict=True)))
            for t in (0, 1, 5, 10):
                past, memory = packed[t, :-1, :8], packed[t, :-1, 8:]
                working = memory.copy()
                n = min(t, 8)
                signal = np.zeros((8, 5))
                if n and mode == "motion":
                    signal[-n:] = np.sqrt(np.mean(past[-n:, 3:] ** 2, axis=0))
                elif n:
                    working[-n:, -2] = memory[-n:, -2][::-1]
                    signal = probe.reward_products(working)
                reference = ContextPredictor.adjust(net, memory, signal)
                actual = altered.adjust(memory, past)
                for a, b in zip(actual, reference, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12)
                if n == 8:
                    self.assertFalse(np.allclose(actual[2], net.adjust(memory, past)[2]))

    def test_paired_trial_inventory_without_fitting(self):
        for init in (90, 95):
            first = 16000 + 4 * (init - 90)
            trials = set(product(probe.FAMILIES, range(first, first + 4), probe.TESTS))
            native = set(product(("tracker", "arm"), range(first + 100, first + 104)))
            self.assertEqual(len(trials), 48)
            self.assertNotIn("cable", probe.FAMILIES)
            with (
                patch.object(probe, "fit", return_value=(probe.WireProbe(init, "reward"), 8192)) as fit,
                patch.object(probe, "visit", return_value={"mean": 0.0}),
            ):
                rows = probe.measure(init, "reward")
            fit.assert_called_once_with(init, "reward")
            self.assertEqual([r["mode"] for r in rows], ["reward", "reversed"])
            for row in rows:
                self.assertEqual(len(row["trials"]), len(trials))
                self.assertEqual({(r["body"], r["seed"], r["test"]) for r in row["trials"]}, trials)
                self.assertEqual(len(row["native"]), len(native))
                self.assertEqual({(r["body"], r["seed"]) for r in row["native"]}, native)
