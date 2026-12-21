"""Verify proposal agreement and simulator isolation in the ensemble study."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, screen, selection
from lab.continual import ensemble_planning as ep
from lab.continual.context import ContextAgent
from lab.continual.lifetime import STEPS, schedule


class EnsembleTests(TestCase):
    def setUp(self):
        self.models = [
            selection.configure(balanced.BalancedProbe(i, "motion", True, width=8), "p0.001") for i in screen.INITS
        ]
        self.seed = 43000

    def test_pair_before_spread_and_invariance_to_member_offsets(self):
        # The risky option is better on average. The reliable advantage has no
        # dispersion despite the members disagreeing about the reward level.
        values = np.array([[0, -1, 0.5], [10, 11, 10.5], [-2, 1, -1.5]])
        self.assertEqual(ep.paired_scores(values, 0).argmax(), 1)
        scores = ep.paired_scores(values, 1)
        np.testing.assert_allclose(scores, [0, 1 - np.sqrt(8 / 3), 0.5])
        np.testing.assert_allclose(scores, ep.paired_scores(values[::-1], 1))
        np.testing.assert_allclose(scores, ep.paired_scores(values + np.array([[5], [10], [2]]), 1))
        self.assertEqual(ep.paired_scores(values[:, :2], 1).argmax(), 0)
        np.testing.assert_array_equal(ep.paired_scores(np.ones((3, 5)), 2), 0)

    def test_regret_matches_explicit_worst_pair_and_has_no_privileged_candidate(self):
        values = np.random.default_rng(42).normal(size=(3, 25))
        expected = []
        for candidate in values.T:
            advantages = [candidate - other for other in values.T]
            expected.append(min(d.mean() - 0.5 * d.std() for d in advantages))
        np.testing.assert_allclose(ep.paired_scores(values, 0.5, "regret"), expected)
        np.testing.assert_allclose(ep.paired_scores(values[:, ::-1], 0.5, "regret"), expected[::-1])
        self.assertEqual(ep.paired_scores(values, 0, "regret").argmax(), values.mean(axis=0).argmax())

    def test_same_proposals_for_all_schedules(self):
        standard = schedule(self.seed, 0, 2, STEPS, grid=False)
        for setting in (False, True, "eight"):
            draws = ep.commands(self.seed, 2, setting)
            for i, (actual, original) in enumerate(zip(draws, standard, strict=True)):
                self.assertEqual(actual[0], original[0] if setting is True else (setting == "eight" and i < 8))
                np.testing.assert_array_equal(actual[1], original[1])
                np.testing.assert_array_equal(actual[2], original[2])
                np.testing.assert_array_equal(actual[2][0], 0)
                np.testing.assert_array_equal(actual[2][1:13], -actual[2][13:])

    def test_singleton_matches_prior_and_indices_count_only_planned_steps(self):
        body = screen.body("tracker", self.seed)
        old = balanced.visit(self.models[0], deepcopy(body), self.seed)
        new = ep.visit(self.models[:1], body, self.seed)
        for key in ("mean", "crashes", "early", "late"):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new["plans"], sum(not row[0] for row in ep.commands(self.seed, body.motors, True)))
        self.assertEqual(new["changed"], 0)

    def test_shared_history_matches_three_independent_agents(self):
        body = screen.body("cartpole", self.seed)
        before = np.append(body.observation, 0)
        weights = [w.copy() for model in self.models for w in model.weights]
        observers = [ContextAgent(model, "frozen", self.seed) for model in self.models]
        combined = ep.EnsembleAgent(self.models, self.seed, risk=0.5, criterion="regret")
        for agent in [*observers, combined]:
            agent.connect(len(before), body.motors)
        for random, command, options in ep.commands(self.seed, body.motors, "eight")[:25]:
            if not random:
                forecasts = np.stack([agent.forecasts(before, options, horizon=2).mean(axis=1) for agent in observers])
                expected = ep.paired_scores(forecasts, 0.5, "regret").argmax()
                command = combined.choose(before, options, horizon=2)
                np.testing.assert_array_equal(command, options[expected])
                self.assertFalse(np.shares_memory(command, options))
            reward = body.step(command)
            after = np.append(body.observation, reward)
            for agent in [*observers, combined]:
                agent.observe(command, after - before, before=before)
                np.testing.assert_array_equal(agent.memory, observers[0].memory)
                np.testing.assert_array_equal(agent.past, observers[0].past)
            before = after
        self.assertEqual(combined.plans, 17)
        self.assertEqual(combined.learning.seen, 25)
        for w, original in zip([w for model in self.models for w in model.weights], weights, strict=True):
            np.testing.assert_array_equal(w, original)

    def test_guards_and_development_seed_scope(self):
        with patch.object(ep, "load_models", side_effect=AssertionError), self.assertRaises(ValueError):
            ep.measure(-1, None, False)
        with patch.object(ep, "load_models", side_effect=AssertionError), self.assertRaises(ValueError):
            ep.measure(330, None, False, single_init=-1)
        with patch.object(ep, "load_models", side_effect=AssertionError), self.assertRaises(ValueError):
            ep.measure(330, 1.0, False, single_init=331)
        with self.assertRaises(ValueError):
            ep.commands(self.seed, 2, "arbitrary")
        for bad in (-1.0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                ep.EnsembleAgent(self.models, self.seed, risk=bad)
        with self.assertRaises(ValueError):
            ep.paired_scores(np.array([[np.nan]]), 1.0)
        with self.assertRaises(ValueError):
            ep.paired_scores(np.ones((3, 4)), 1.0, "arbitrary")
        with self.assertRaises(ValueError):
            ep.EnsembleAgent([], self.seed, risk=0.0)
        agent = ep.EnsembleAgent(self.models, self.seed, risk=1.0)
        with self.assertRaises(ValueError):
            agent.choose(np.zeros(4), np.ones((3, 1)), horizon=2)

    def test_summary_uses_planned_steps_for_rates_and_rejects_repeated_visits(self):
        trial = {"body": "quad", "seed": 43000, "mean": -0.5, "crashes": 3, "plans": 100, "zero": 100, "changed": 20}
        other = {**trial, "body": "cartpole", "seed": 43004, "mean": 0.5, "plans": 200, "changed": 10}
        row = {"explore": False, "criterion": "zero", "risk": 1.0, "trials": [trial, other]}
        (metrics,) = ep.summarize([row])
        self.assertEqual(metrics["n"], 2)
        self.assertEqual(metrics["mean"], 0.0)
        self.assertEqual(metrics["zero_rate"], 2 / 3)
        self.assertEqual(metrics["changed_rate"], 0.1)
        self.assertEqual(metrics["always_zero"], 1)
        self.assertEqual(metrics["crashes"], 6)
        self.assertEqual(metrics["bodies"]["cartpole"]["mean"], 0.5)
        self.assertEqual(metrics["blocks"][330]["mean"], -0.5)
        with self.assertRaises(ValueError):
            list(ep.summarize([row, row]))
        singles = [{**row, "risk": None, "single_init": i} for i in screen.INITS]
        self.assertEqual([r["single_init"] for r in ep.summarize(singles)], list(screen.INITS))
