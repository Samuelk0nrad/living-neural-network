"""Prediction errors are the only evidence for mixing more reward history into the temporary fit."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import (
    adaptive_choice,
    adaptive_reward,
    context,
    context_learning,
    demo,
    file_trials,
    selection,
    window_choice,
)


def model(case):
    return adaptive_reward.configure(demo.load(file_trials.FOLDER / "ends-4-341.npz", centered=True), case)


class AdaptiveRewardTests(unittest.TestCase):
    def test_least_squares_coefficient_and_ties(self):
        fit = adaptive_reward.coefficient
        a = np.array([0.3, -0.5, 0.2])
        b = np.array([0.1, 0.6, 0.2])
        for x in (-0.3, 0, 0.1, 0.98, 1, 1.3):
            self.assertAlmostEqual(fit(a, b, a + (b - a) * x), np.clip(x, 0, 1))
        self.assertEqual(fit(a, a, b), 0)
        data = np.random.default_rng(16).normal(size=(3, 12))
        a, b, y = data
        c = fit(a, b, y)
        error = np.mean((a + c * (b - a) - y) ** 2)
        for t in np.linspace(0, 1, 51):
            self.assertLessEqual(error, np.mean((a + t * (b - a) - y) ** 2) + 1e-14)

    def test_the_first_real_steps_match_the_short_reference(self):
        baseline = selection.configure(demo.load(file_trials.FOLDER / "ends-4-341.npz", centered=True), "p0.001")
        rng = np.random.default_rng(2)
        for case in ("last16-check1", "last24-check4"):
            net = model(case)
            trained = context.ContextAgent(net, "frozen", 33)
            control = context.ContextAgent(baseline, "frozen", 33)
            for agent in (trained, control):
                agent.connect(3, 2)
            before = np.zeros(3)
            for _ in range(8 + net.held + 1):
                proposals = rng.uniform(-1, 1, size=(19, 2))
                np.testing.assert_array_equal(
                    trained.forecasts(before, proposals, horizon=2), control.forecasts(before, proposals, horizon=2)
                )
                change = rng.normal(size=3)
                for agent in (trained, control):
                    agent.observe(proposals[1], change, before=before)
                before += change

    def test_holdout_timing_and_interpolation_are_exact(self):
        rng = np.random.default_rng(1)
        for case in ("last16-check2", "last24-check4"):
            net = model(case)
            memory = rng.normal(size=(net.reward_window, 5))
            memory[:, -1] = 1
            memory[:, -2] = np.linspace(-1, 1, len(memory))
            x = memory.copy()
            past = rng.normal(size=(8, 5))
            queries = rng.normal(size=(8, 3))
            seen = []

            def trace(history, context, seen=seen, net=net):
                seen.append(history.copy())
                return context_learning.CalibratedProbe.adjust(net, history, context)

            with patch.object(adaptive_reward, "coefficient", return_value=0.25) as fitted:
                fit = adaptive_reward.adjusted(net, memory, past, trace)
            before = memory[: -net.held]
            for a, b in zip(seen, (before[-8:], before, memory[-8:], memory[-net.window :]), strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(memory, x)
            np.testing.assert_array_equal(fitted.call_args.args[-1], memory[-net.held :, -2])
            p1 = net.score(queries, trace(memory[-8:], past))
            p2 = net.score(queries, trace(memory[-net.window :], past))
            np.testing.assert_allclose(net.score(queries, fit), p1 * 0.75 + p2 * 0.25, rtol=0, atol=2e-14)

    def test_selection_reproduces_baseline_and_pairs(self):
        raw = json.loads(adaptive_reward.SOURCE.read_text())
        selected, rows = adaptive_choice.summarize(raw)
        self.assertEqual(adaptive_choice.report(selected, rows), adaptive_choice.OUTPUT.read_text())
        self.assertEqual(rows["fixed8"]["feedback"], 0)
        self.assertEqual(window_choice.choose(rows, windows=adaptive_reward.CASES), selected)
        raw["runs"][0]["setting"] = [8, 2]
        with self.assertRaises(ValueError):
            adaptive_choice.summarize(raw)
