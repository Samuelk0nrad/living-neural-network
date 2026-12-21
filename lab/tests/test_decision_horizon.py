"""Check that the offline horizon audit neither steers nor learns from the measured visit."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, candidates, context_learning, screen
from lab.continual import decision_horizon as dh
from lab.continual.context import ContextAgent
from lab.continual.lifetime import STEPS, schedule


class DecisionHorizonTests(unittest.TestCase):
    def setUp(self):
        self.seed = 43000
        self.body = screen.body("tracker", self.seed)
        old = balanced.BalancedProbe(330, "motion", True, width=8)
        new = balanced.BalancedProbe(331, "motion", True, width=8)
        self.models = {"centered": old, "combined": context_learning.calibrate(new, "full-slope")}

    def test_matched_sampling_uses_ordinary_visit_and_never_looks_ahead(self):
        old = self.models["centered"]
        baseline = balanced.visit(old, deepcopy(self.body), self.seed)
        weights = [w.copy() for model in self.models.values() for w in model.weights]
        with (
            patch.object(dh, "branch_scores", side_effect=AssertionError),
            patch.object(dh, "replan", side_effect=AssertionError),
        ):
            actions, rewards, states = dh.record(self.models, self.body, self.seed)
        self.assertEqual(rewards.mean(), baseline["mean"])
        self.assertEqual(self.body.crashes, baseline["crashes"])
        draws = schedule(self.seed, 0, self.body.motors, STEPS, grid=False)
        self.assertEqual([x[0] for x in states], sorted(candidates.sample_steps(draws[: STEPS - dh.WINDOW + 1])))
        for t, body, proposals, state, choices in states:
            np.testing.assert_array_equal(proposals[choices["centered"]], actions[t])
            np.testing.assert_array_equal(state[-1][:-1], body.observation)
            self.assertEqual(state[-1][-1], rewards[t - 1])
            tail = actions[t : t + dh.WINDOW]
            predicted = dh.forecast(self.models["combined"], state, proposals, tail)
            self.assertEqual(choices["combined"], predicted[:, :2].mean(axis=1).argmax())
            changed = dh.forecast(self.models["combined"], state, proposals, -tail)
            np.testing.assert_array_equal(changed[:, :2], predicted[:, :2])
        for before, after in zip(weights, [w for model in self.models.values() for w in model.weights], strict=True):
            np.testing.assert_array_equal(before, after)

    def test_forks_match_two_step_oracle_and_restore_feedback_history(self):
        actions, rewards, states = dh.record(self.models, self.body, self.seed)
        t, body, proposals, state, choices = states[2]
        options = proposals[[choices["centered"], 0, 3]]
        recorded = actions[t : t + dh.WINDOW]
        held = dh.branch_scores(body, options, recorded, 2)
        single = dh.branch_scores(body, options, recorded, 1)
        np.testing.assert_array_equal(held[:, :2], candidates.evaluate_candidates(body, options))
        np.testing.assert_array_equal(single[0], rewards[t : t + dh.WINDOW])
        draws = schedule(self.seed, 0, body.motors, STEPS, grid=False)[t : t + dh.WINDOW]
        old = self.models["centered"]
        saved = deepcopy(state)
        feedback = dh.replan(body, old, state, options, draws, self.seed)
        np.testing.assert_array_equal(feedback[:, :2], held[:, :2])
        for actual, untouched in zip(state, saved, strict=True):
            np.testing.assert_array_equal(actual, untouched)
        # Reconstruct the controller from the beginning, without restoring a snapshot.
        live = screen.body("tracker", self.seed)
        agent = ContextAgent(old, "frozen", self.seed)
        before = np.append(live.observation, 0)
        agent.connect(len(before), live.motors)
        for k in range(t + dh.WINDOW):
            if k < t:
                command = actions[k]
            elif k < t + 2:
                command = options[2]
            else:
                exploring, command, candidates_at_step = draws[k - t]
                if not exploring:
                    command = agent.choose(before, candidates_at_step, horizon=2)
            reward = live.step(command)
            if k >= t:
                self.assertEqual(reward, feedback[2, k - t])
            after = np.append(live.observation, reward)
            agent.observe(command, after - before, before=before)
            before = after

    def test_ties_favor_short_horizon_and_count_only_costly_misses(self):
        def sample(short, long):
            return {
                "choices": {"centered": 0, "combined": 1},
                "predicted": {"10": 2},
                "held": {"2": short, "10": long},
            }

        rows = [
            sample([1, 1, 0], [0, 1, 0]),
            sample([1, 0, 0], [0, 0.1, 0.2]),
            sample([1, 0, 0], [0, 0.01, 0]),
            sample([1, 1, 1], [1, 1, 1]),
        ]
        self.assertIsNone(dh.summarize([]))
        stats = dh.summarize(rows)
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["disjoint"], 2)
        self.assertEqual(stats["costly"], 1)
        self.assertEqual(stats["old_gap"], 0)
        self.assertEqual(stats["new_gap"], 0.5)
        self.assertAlmostEqual(stats["short_loss"], 0.21 / 4)
        self.assertAlmostEqual(stats["forecast_gain"], -0.91 / 4)
        self.assertAlmostEqual(stats["long_old_gap"], 1.21 / 4)
        self.assertAlmostEqual(stats["long_new_gap"], 0.1 / 4)

    def test_development_only_and_invalid_windows(self):
        with patch.object(screen, "fit", side_effect=AssertionError), self.assertRaises(ValueError):
            dh.measure(-1)
        for length, hold in ((9, 2), (10, 0), (10, 3)):
            with self.assertRaises(ValueError):
                dh.branch_scores(self.body, np.zeros((2, 2)), np.zeros((length, 2)), hold)
        with self.assertRaises(ValueError):
            dh.branch_scores(self.body, np.zeros((2, 3)), np.zeros((10, 2)), 1)

    def test_transfer_averages_replay_ties_without_looking_at_feedback(self):
        sample = {
            "choices": {"centered": 0, "combined": 1},
            "predicted": {"5": 0, "10": 0},
            "held": {"2": [0, 0, 1], "5": [1, 0, 1], "10": [1, 0, 1]},
            "feedback": {"2": [0, 0, 1], "5": [1, 0, 0], "10": [1, 0, 0]},
            "single": {"2": [0, 0, 1], "5": [1, 0, 0], "10": [1, 0, 0]},
            "down": False,
        }
        visits = [{"body": "quad", "samples": [sample, {**sample, "down": True}]}]
        for active in (False, True):
            report = {(n, k, h): r for n, k, h, r in dh.report([{"trials": visits}], active=active)}
            stats = report["quad", "feedback", 10]
            self.assertEqual(stats["replay_gain"], 0.5)
            self.assertEqual(stats["short_cost"], 1)
            self.assertEqual(stats["n"], 1 if active else 2)
