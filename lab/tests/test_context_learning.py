import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, context_learning, screen
from lab.continual.context import ContextAgent
from lab.continual.data import with_reward
from lab.continual.worlds import generate


class ContextLearningTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.net = balanced.BalancedProbe(23, "motion", True, width=8, features=7)
        self.net.importance[2][:] = rng.normal(0, 0.2, 7)
        self.past = rng.normal(size=(8, 7))  # three motors, four sensors
        self.memory = np.column_stack((rng.normal(size=(8, 5)), np.ones(8)))

    def test_slope_is_bounded_and_only_depends_on_relative_values(self):
        f = np.array([-1.0, 0.0, 1.0])
        r = 0.4 * f + 0.3
        keep = context_learning.fraction
        self.assertAlmostEqual(keep(f, r, "slope"), 1 - 0.4 / 2.001)
        self.assertAlmostEqual(keep(f, r, "slope"), keep(f + 6.0, r - 2.0, "slope"))
        self.assertAlmostEqual(keep(f, r, "full-slope"), 1 - 0.8 / 2.001)
        self.assertAlmostEqual(keep(f, r, "correlation"), 0.0)
        for variant in ("slope", "full-slope", "correlation"):
            self.assertEqual(keep(f, -r, variant), 1.0)
            self.assertEqual(keep(np.ones(3), r, variant), 1.0)
            self.assertEqual(keep(f, np.zeros(3), variant), 1.0)
            self.assertEqual(keep(f[:1], r[:1], variant), 1.0)
        self.assertEqual(keep(f, f * 5, "slope"), 0.0)

    def test_adjustment_preserves_history_mean_and_reacts_to_reward_alignment(self):
        probe = context_learning.calibrate(self.net)
        rows = self.memory[:, :-2]
        gain, _ = self.net._gain(self.past, rows.shape[1])
        base = self.net._features(rows, gain)[0]
        self.memory[:, -2] = 4 * base
        original = self.net.adjust(self.memory, self.past)
        adjusted = probe.adjust(self.memory, self.past)
        np.testing.assert_array_equal(adjusted[2], original[2])
        self.assertLess(np.linalg.norm(adjusted[0]), np.linalg.norm(original[0]))
        self.assertAlmostEqual(probe.score(rows, adjusted).mean(), self.net.score(rows, original).mean(), places=13)
        self.memory[:, -2] *= -1
        negative = probe.adjust(self.memory, self.past)
        reference = self.net.adjust(self.memory, self.past)
        for x, y in zip(negative, reference, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_partial_correction_matches_an_independent_calculation_on_new_queries(self):
        memory = self.memory.copy()
        memory[:2] = 0
        x = memory[2:, :-2]
        gain, _ = self.net._gain(self.past, x.shape[1])
        base = self.net._features(x, gain)[0]
        memory[2:, -2] = base + 0.3
        original = self.net.adjust(memory, self.past)
        cold = self.net.adjust(np.zeros_like(memory), self.past)
        queries = -x * 1.15
        mean_correction = np.mean(self.net.score(x, original) - base)
        slope = np.sum((base - base.mean()) ** 2)
        retained = 1 - 0.5 * slope / (slope + 0.001)
        original_scores = self.net.score(queries, original)
        from_prior = self.net.score(queries, cold) + mean_correction
        expected = retained * original_scores + (1 - retained) * from_prior
        net = context_learning.calibrate(self.net, "slope")
        observed = net.score(queries, net.adjust(memory, self.past))
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-13)

    def test_padding_and_sensor_permutations_preserve_scores(self):
        perm = [3, 0, 2, 1]
        perm_past = np.hstack((self.past[:, :3], self.past[:, 3:][:, perm]))
        queries = self.memory[:, :-2] * 1.2
        self.memory[:3, -1] = 0
        padded = self.memory.copy()
        padded[:3, :-1] = 0
        for variant in context_learning.VARIANTS:
            with self.subTest(variant=variant):
                net = context_learning.calibrate(self.net, variant)
                expected = net.score(queries, net.adjust(padded, self.past))
                np.testing.assert_allclose(net.score(queries, net.adjust(self.memory, self.past)), expected)
                permuted = net.adjust(self.memory[:, perm + [4, 5]], perm_past)
                np.testing.assert_allclose(net.score(queries[:, perm], permuted), expected, atol=1e-12)
                cold = net.adjust(np.zeros_like(self.memory), self.past)
                self.assertEqual(np.linalg.norm(cold[0]), 0.0)
                self.assertEqual(cold[1], 0.0)

    def test_fixed_controls_and_independent_weights(self):
        w, bias, gain = self.net.adjust(self.memory, self.past)
        for variant, fraction in (("tenth", 0.1), ("prior", 0.0)):
            probe = context_learning.calibrate(self.net, variant)
            a, b, g = probe.adjust(self.memory, self.past)
            np.testing.assert_array_equal(g, gain)
            np.testing.assert_array_equal(a, w * fraction)
            self.assertEqual(b, bias * fraction)
        ridge = context_learning.calibrate(self.net, "ridge")
        self.assertEqual(ridge.penalty, 1.0)
        self.assertEqual(self.net.penalty, 0.01)
        for old, new in zip(self.net.weights, ridge.weights, strict=True):
            np.testing.assert_array_equal(old, new)
            self.assertFalse(np.shares_memory(old, new))
        with self.assertRaises(ValueError):
            context_learning.calibrate(self.net, "unrecognized")
        with self.assertRaises(ValueError):
            context_learning.calibrate(balanced.BalancedProbe(1, "reward", True))

    def test_private_context_survives_candidate_queries_without_changing(self):
        obs, actions, rewards = generate(np.random.default_rng(101), 2, 12, family="contact", sensors=4, motors=3)
        observations = with_reward(obs, rewards)[0]
        model = context_learning.calibrate(self.net)
        agent = ContextAgent(model, "frozen", 80)
        agent.connect(5, 3)
        for i, action in enumerate(actions[0]):
            agent.observe(action, observations[i + 1] - observations[i], before=observations[i])
        before = agent.memory.copy(), agent.past.copy()
        forecasts = agent.forecasts(observations[-1], actions[1], horizon=2)
        reversed_scores = agent.forecasts(observations[-1], actions[1, ::-1], horizon=2)
        np.testing.assert_allclose(reversed_scores[::-1], forecasts, atol=1e-12)
        np.testing.assert_array_equal(agent.memory, before[0])
        np.testing.assert_array_equal(agent.past, before[1])
        np.testing.assert_allclose(agent.memory[:, :-1], observations[-8:], atol=1e-14)
        self.assertEqual(agent.learning.seen, 12)

    def test_training_is_the_original_recipe_and_evaluation_uses_private_weights(self):
        with patch.object(screen, "fit", return_value=(self.net, 8192)) as source:
            model, steps = context_learning.fit(330)
        source.assert_called_once_with(330, "path")
        self.assertEqual(steps, 8192)
        self.assertEqual(model.variant, "slope")
        self.assertIsNot(model, self.net)
        self.assertEqual(
            sum(w.size for w in context_learning.calibrate(balanced.BalancedProbe(4, "motion", True)).weights), 4058
        )

    def test_no_reward_correction_cannot_distinguish_two_goals(self):
        probe = context_learning.calibrate(self.net, "prior")
        row = context_learning.goals(probe, "slide", 43000)
        self.assertEqual(row["ring"], row["cross"])
        self.assertEqual(row["seed"], 43000)
        self.assertTrue(all(np.isfinite(row[k]) for k in ("center", "ring", "reversal", "rescaled")))
