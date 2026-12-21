"""Reward fitting and motion history have separate lengths and share no imagined outcomes."""

import json
import unittest

import numpy as np

from lab.continual import file_trials, reward_window, window_choice
from lab.continual.context import ContextAgent
import itertools


class WindowTests(unittest.TestCase):
    def test_only_real_outcomes_reach_the_fit_and_motion_history_stays_at_eight(self):
        path = file_trials.FOLDER / file_trials.FILES[341][0]
        for window in reward_window.WINDOWS:
            model = reward_window.model(path, window)
            original = [w.copy() for w in model.weights]
            agent = ContextAgent(model, "frozen", 100)
            agent.connect(3, 2)
            rng = np.random.default_rng(92)
            sample = rng.normal(size=3)
            for _ in range(35):
                after = rng.normal(size=3)
                agent.observe(rng.uniform(-1, 1, size=2), after - sample, before=sample)
                sample = after
            memory = agent.memory.copy()
            past = agent.past.copy()
            commands = rng.uniform(-1, 1, size=(19, 2))
            self.assertEqual(past.shape, (8, 4))
            self.assertEqual(memory.shape, (max(8, window), 4))
            adjustment = model.adjust(memory[-window:], past)
            predicted = model.dynamics.predict(past, commands)
            forecast = agent.forecasts(sample, commands, horizon=2)
            np.testing.assert_array_equal(forecast[:, 0], model.score(sample[:-1] + predicted, adjustment))
            np.testing.assert_array_equal(memory, agent.memory)
            np.testing.assert_array_equal(past, agent.past)
            for a, b in zip(model.weights, original, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_learning_records_still_match_pretraining_shape(self):
        path = file_trials.FOLDER / file_trials.FILES[341][0]
        for window in (4, 8, 24):
            model = reward_window.model(path, window)
            agent = ContextAgent(model, "slow", 40)
            agent.connect(4, 2)
            states = np.random.default_rng(0).normal(size=(14, 4))
            for x, y in itertools.pairwise(states):
                agent.observe(np.ones(2), y - x, before=x)
            self.assertEqual(agent.past.shape, (8, 5))
            self.assertTrue(all(np.isfinite(w).all() for w in model.weights))
            agent.connect(3, 2)
            self.assertFalse(agent.memory.any())
        with self.assertRaises(ValueError):
            reward_window.model(path, 0)
        model.reward_window = -1
        with self.assertRaises(ValueError):
            ContextAgent(model, "frozen", 40).connect(4, 2)

    def test_selection_rejects_bad_tradeoffs_and_prefers_shorter_ties(self):
        good = {
            "ring": 0.08,
            "feedback": 0.10,
            "ahead": 5,
            "main": 0.01,
            "delayed": -0.01,
            "reversal": 0.01,
            "moving": -0.02,
            "moving_benefit": -0.02,
        }
        self.assertEqual(window_choice.choose({"w16": good, "w10": good}), "w10")
        for field in good:
            bad = {**good, field: 4 if field == "ahead" else -0.07}
            self.assertIsNone(window_choice.choose({"w12": bad}))

    def test_selection_matches_measured_records(self):
        raw = json.loads(reward_window.SOURCE.read_text())
        values = window_choice.scores(raw)
        rows = window_choice.describe(values)
        self.assertEqual(window_choice.report(rows), window_choice.OUTPUT.read_text())
        self.assertEqual(set(rows), set(reward_window.CASES))
        for key in ("main", "delayed", "ring", "feedback", "reversal", "moving"):
            self.assertEqual(rows["w8"][key], 0)
        raw["runs"][0]["reward_window"] += 1
        with self.assertRaises(ValueError):
            window_choice.scores(raw)
