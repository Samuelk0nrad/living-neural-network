"""Safe comparisons on one proposal budget, with labels from generated bodies only."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, screen, selection
from lab.continual import command_scale as cs
from lab.continual.context import ContextAgent
from lab.continual.lifetime import STEPS, schedule, visit_body
from lab.continual.worlds import Batch


class CommandScaleTests(TestCase):
    def setUp(self):
        self.seed = 43000
        self.model = selection.configure(balanced.BalancedProbe(330, "motion", True, width=8), "p0.001")
        self.menu = schedule(self.seed, 0, 3, STEPS, grid=False)[0][2]

    def test_scales_keep_zero_and_antithetic_pairs_without_extra_proposals(self):
        saved = self.menu.copy()
        for rule in cs.RULES + cs.CALIBRATED:
            actual = cs.proposals(self.menu, rule)
            self.assertEqual(actual.shape, (25, 3))
            np.testing.assert_array_equal(actual[0], 0)
            np.testing.assert_array_equal(actual[1:13], -actual[13:])
            if rule in cs.MIXES:
                for i, original in enumerate(saved[1:]):
                    np.testing.assert_array_equal(actual[i + 1], original * cs.MIXES[rule][i % 3])
            else:
                np.testing.assert_array_equal(actual, saved * cs.SCALES.get(rule, 1))
            np.testing.assert_array_equal(saved, self.menu)

    def test_greedy_matches_unchanged_planner_and_zero_matches_passive_body(self):
        body = screen.body("cartpole", self.seed)
        draws = [(False, u, menu) for _, u, menu in schedule(self.seed, 0, body.motors, STEPS, grid=False)]
        agent = ContextAgent(self.model, "frozen", self.seed)
        old, _ = visit_body(agent, deepcopy(body), draws, horizon=2, reward=True, last_reward=0)
        observed = cs.visit(self.model, deepcopy(body), self.seed)
        self.assertEqual(old, {key: observed[key] for key in old})
        neutral = cs.visit(None, deepcopy(body), self.seed, "zero")
        expected = [body.step(np.zeros(body.motors)) for _ in range(STEPS)]
        self.assertEqual(neutral["mean"], np.mean(expected))
        self.assertEqual(neutral["crashes"], body.crashes)
        self.assertEqual(neutral["power"], 0)
        self.assertEqual(neutral["zero"], STEPS)

    def test_surprise_uses_previous_chosen_predictions_and_one_real_observation(self):
        body = screen.body("tracker", self.seed)
        weights = [w.copy() for w in self.model.weights]
        coeff = np.zeros(18)
        coeff[[0, 13]] = [1, -1]
        agent = cs.ScaleAgent(self.model, self.seed, "sensor2-5", coeff)
        before = np.append(body.observation, 0)
        agent.connect(len(before), body.motors)
        errors = []
        for t, (_, _, menu) in enumerate(schedule(self.seed, 0, body.motors, STEPS, grid=False)[:16]):
            expected_error = np.mean(errors, axis=0) if errors else np.zeros(2)
            np.testing.assert_allclose(agent.error, expected_error)
            reference = agent.forecasts(before, menu, horizon=2)
            predictions = self.model.dynamics.predict(agent.past, menu)
            expected = (reference.mean(axis=1) - expected_error[0] * np.mean(menu**2, axis=1)).argmax()
            with patch.object(self.model.dynamics, "predict", wraps=self.model.dynamics.predict) as forecast:
                action = agent.choose(before, menu, horizon=2)
                self.assertEqual(forecast.call_count, 2)
            np.testing.assert_array_equal(action, menu[expected])
            self.assertEqual(agent.learning.seen, t)
            reward = body.step(action)
            after = np.append(body.observation, reward)
            errors.append(
                (
                    np.mean((after[:-1] - before[:-1] - predictions[expected]) ** 2),
                    (reward - reference[expected, 0]) ** 2,
                )
            )
            agent.observe(action, after - before, before=before)
            before = after
        np.testing.assert_allclose(agent.error, np.mean(errors, axis=0))
        for w, original in zip(self.model.weights, weights, strict=True):
            np.testing.assert_array_equal(w, original)

    def test_generated_batch_branches_are_causal_and_leave_original_unchanged(self):
        count = 4
        body = Batch(np.random.default_rng(42), count, family="contact", sensors=4, motors=3)
        original = deepcopy(body)
        menus = np.stack([self.menu] * count)
        measured = cs.outcomes(body, menus)
        self.assertEqual(measured.shape, (count, 25, 5))
        for j in (0, 1, 13):
            fork = deepcopy(original)
            for t in range(5):
                expected = fork.step(menus[:, j] if t < 2 else np.zeros((count, 3)))
                np.testing.assert_array_equal(measured[:, j, t], expected)
        np.testing.assert_array_equal(body.step(menus[:, 1]), original.step(menus[:, 1]))
        with patch.object(screen, "body", side_effect=AssertionError):
            x, y = cs.collect(self.model, 330, 2, 0, count)
            with patch.object(cs, "outcomes", return_value=np.zeros((count, 25, 5))):
                altered, _ = cs.collect(self.model, 330, 2, 0, count)
        np.testing.assert_array_equal(x, altered)
        self.assertEqual(x.shape, (count * len(cs.PREFIXES), 25, 21))
        self.assertEqual(y.shape, (len(x), 25, 5))
        np.testing.assert_array_equal(x[:, 0], 0)
        np.testing.assert_array_equal(x[:count, :, 13:], 0)

    def test_grid_maximizes_generated_returns_and_ignores_common_reward_offsets(self):
        rng = np.random.default_rng(330)
        x = rng.normal(size=(64, 25, 21))
        x[:, 0] = 0
        y = np.repeat((x[:, :, 0] - 0.01 * x[:, :, 1])[:, :, None], 5, axis=2)
        w = cs.calibrate(x, y, "global-2")
        np.testing.assert_array_equal((x[:, :, : len(w)] @ w).argmax(axis=1), y[:, :, 0].argmax(axis=1))
        changes = rng.normal(size=(64, 1, 5))
        for rule in cs.CALIBRATED:
            original = cs.calibrate(x, y, rule)
            other = cs.calibrate(x, y + changes, rule)
            np.testing.assert_allclose(original, other, atol=1e-10)
            self.assertTrue(np.isfinite(original).all())

    def test_relative_joint_cost_uses_both_past_errors_and_ignores_reward_offsets(self):
        rng = np.random.default_rng(42)
        scores = rng.normal(size=25)
        past = rng.normal(size=(8, 7))
        memory = np.zeros((8, 6))
        error = np.array([0.03, 0.06])
        x = cs.features(scores, self.menu, past, memory, error)
        penalty = np.mean(self.menu**2, axis=1) * scores.std() * np.prod(error)
        np.testing.assert_allclose(x[:, -1], penalty)
        np.testing.assert_allclose(x, cs.features(scores + 1, self.menu, past, memory, error))
        weights = np.zeros(x.shape[-1])
        weights[[0, -1]] = 1, -1778
        expected = scores - scores[0] - 1778 * penalty
        np.testing.assert_allclose(x @ weights, expected)
        for missing in ([0, 0.06], [0.03, 0]):
            np.testing.assert_array_equal(cs.features(scores, self.menu, past, memory, missing)[:, -1], 0)

    def test_crossed_summary_does_not_pool_different_fits_or_repeat_a_visit(self):
        trial = {"body": "quad", "seed": 43000, "mean": -0.5, "crashes": 3, "power": 0.0, "zero": STEPS}
        row = {"rule": "greedy", "trials": [trial], "single_init": 330}
        other = {**row, "single_init": 331, "trials": [{**trial, "zero": 0, "crashes": 2}]}
        first, second = cs.summarize([row, other])
        self.assertEqual(first["all_zero"], 1)
        self.assertEqual(first["bodies"]["quad"]["crashes"], 3)
        self.assertEqual(second["blocks"][330]["crashes"], 2)
        self.assertEqual(second["zero_rate"], 0)
        with self.assertRaises(ValueError):
            list(cs.summarize([row, row]))

    def test_rejects_out_of_scope_seeds_and_unfitted_rules(self):
        with patch.object(cs, "load", side_effect=AssertionError), self.assertRaises(ValueError):
            cs.measure(-1, "greedy")
        with self.assertRaises(ValueError):
            cs.ScaleAgent(self.model, self.seed, "relative-2")
        with self.assertRaises(ValueError):
            cs.ScaleAgent(self.model, self.seed, "greedy", [1])
        with self.assertRaises(ValueError):
            cs.ScaleAgent(self.model, self.seed, "joint-2", [1])
        with self.assertRaises(ValueError):
            cs.proposals(self.menu[:-1], "mixed")
        with self.assertRaises(ValueError):
            cs.features(np.zeros(25), self.menu[::-1], np.zeros((8, 7)), np.zeros((8, 6)))
