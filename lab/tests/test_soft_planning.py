import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, screen, selection
from lab.continual import soft_planning as soft
from lab.continual.lifetime import STEPS, schedule


class SoftPlanningTests(unittest.TestCase):
    def setUp(self):
        net = balanced.BalancedProbe(330, "motion", True, width=8, features=7)
        self.model = selection.configure(net, "p0.001")
        self.proposals = schedule(43000, 0, 3, 1, grid=False)[0][2]
        self.scores = np.random.default_rng(330).normal(0, 0.02, (25, 2))

    def command(self, scores, temperature, proposals=None):
        agent = soft.SoftAgent(self.model, 43000, temperature)
        with patch.object(agent, "forecasts", return_value=scores) as forecast:
            action = agent.choose(np.zeros(6), self.proposals if proposals is None else proposals, horizon=2)
        forecast.assert_called_once()
        return action

    def test_weighted_mean_uses_both_steps_and_is_stable(self):
        weight = np.exp(self.scores.mean(1) / 0.01)
        expected = np.average(self.proposals, axis=0, weights=weight)
        actual = self.command(self.scores, 0.01)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_allclose(self.command(self.scores + 100, 0.01), expected, atol=1e-11)
        self.assertFalse(np.any(np.all(actual == self.proposals, axis=1)))
        self.assertTrue(np.all(np.abs(actual) <= 1))
        np.testing.assert_array_equal(self.command(self.scores * 1e5, 0.0001), self.command(self.scores, 0.0))

    def test_tied_antithetic_proposals_cancel_exactly(self):
        scores = self.scores.copy()
        scores[13:] = scores[1:13]
        np.testing.assert_array_equal(self.command(scores, 0.003), np.zeros(3))

    def test_permutation_and_non_symmetric_commands(self):
        order = np.random.default_rng(332).permutation(len(self.scores))
        original = self.command(self.scores, 0.01)
        actual = self.command(self.scores[order], 0.01, self.proposals[order])
        np.testing.assert_allclose(actual, original, atol=1e-14)
        selected = order[:6]
        weights = np.exp(self.scores[selected].mean(1) / 0.01)
        expected = np.average(self.proposals[selected], axis=0, weights=weights)
        np.testing.assert_allclose(self.command(self.scores[selected], 0.01, self.proposals[selected]), expected)

    def test_adaptive_temperatures_use_only_measured_feedback_or_forward_scores(self):
        for mode, scale in (("reward", 0.25), ("forecast", self.scores.mean(1).std())):
            agent = soft.SoftAgent(self.model, 43000, 0.02, mode)
            agent.connect(6, 3)
            with patch.object(agent, "forecasts", return_value=self.scores):
                if mode == "reward":
                    empty = agent.choose(np.zeros(6), self.proposals, horizon=2)
                    np.testing.assert_array_equal(empty, self.command(self.scores, 0.0))
                agent.memory[:-2, -2] = 100.0  # Invalid rows must be excluded.
                agent.memory[-2:, -2:] = [[-0.25, 1], [0.25, 1]]
                history = agent.memory.copy()
                action = agent.choose(np.zeros(6), self.proposals, horizon=2)
                np.testing.assert_array_equal(action, self.command(self.scores, scale * 0.02))
                np.testing.assert_array_equal(history, agent.memory)

    def test_schedule_changes_exploration_mask_only(self):
        scheduled = schedule(43000, 0, 3, STEPS, grid=False)
        for mode, count in (("scheduled", sum(bool(z[0]) for z in scheduled)), ("eight", 8), ("none", 0)):
            draws = soft.commands(43000, 3, mode)
            self.assertEqual(sum(bool(z[0]) for z in draws), count)
            for i, (actual, expected) in enumerate(zip(draws, scheduled, strict=True)):
                random, action, proposals = actual
                flag, command, candidates = expected
                self.assertEqual(random, flag if mode == "scheduled" else i < count)
                np.testing.assert_array_equal(action, command)
                np.testing.assert_array_equal(proposals, candidates)

    def test_greedy_reproduces_original_visit_and_keeps_weights_frozen(self):
        model = self.model
        weights = [w.copy() for w in model.weights]
        original = balanced.visit(model, screen.body("tracker", 43000), 43000)
        greedy = soft.visit(model, screen.body("tracker", 43000), 43000, 0.0)
        for key in ("mean", "crashes", "early", "late"):
            self.assertEqual(original[key], greedy[key])
        visit = soft.visit(model, screen.body("tracker", 43000), 43000, 0.01, "none")
        self.assertEqual(visit["plans"], STEPS)
        zero = soft.visit(model, screen.body("tracker", 43000), 43000, None, "none")
        self.assertEqual(zero["planned_power"], 0.0)
        for w, expected in zip(model.weights, weights, strict=True):
            np.testing.assert_array_equal(w, expected)

    def test_goal_scoring_uses_fresh_matching_feedback_visits(self):
        baseline = soft.changed(self.model, "slide", 43000, None, "none")
        self.assertEqual(baseline["ring"], baseline["cross"])
        expected = selection.evaluate(self.model, [43000], bodies=())["goals"][0]
        replay = soft.changed(self.model, expected["family"], 43000, 0.0, "scheduled")
        for key in ("center", "ring", "cross", "reversal"):
            self.assertEqual(replay[key], expected[key])

    def test_invalid_inputs(self):
        for temperature in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                soft.SoftAgent(self.model, 43000, temperature)
        with self.assertRaises(ValueError):
            soft.commands(43000, 3, "unknown")
        with self.assertRaises(ValueError):
            soft.SoftAgent(self.model, 43000, 0.1, "unknown")
        with self.assertRaises(ValueError):
            soft.measure(329, 0.1, "scheduled")
