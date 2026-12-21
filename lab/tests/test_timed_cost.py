"""Check the transfer of a generated error penalty between decision intervals."""

import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, command_interval, command_scale, screen, selection
from lab.continual import timed_cost as tc


class TimedCostTests(TestCase):
    def setUp(self):
        self.model = selection.configure(balanced.BalancedProbe(330, "motion", True, width=8), "p0.001")
        self.seed = 43000

    def test_exact_budget_and_zero_penalty_reproduces_ordinary_controller(self):
        for ticks, mode, sizes in ((4, "budget", (19, 21)), (5, "fixed", (25, 25))):
            menus = list(command_interval.proposals(self.seed, 2, ticks, mode))
            self.assertEqual([len(menu) for menu in menus], list(sizes) * (500 // ticks))
            self.assertEqual(sum(map(len, menus)), 5000)
            for menu in menus[:2]:
                split = 1 + len(menu) // 2
                np.testing.assert_array_equal(menu[0], 0)
                np.testing.assert_array_equal(menu[1:split], -menu[split:])
            initial = screen.body("tracker", self.seed)
            ordinary = command_interval.visit(self.model, initial, self.seed, ticks, mode)
            for cost in (None, 0.0):
                body = screen.body("tracker", self.seed)
                actual = tc.visit(self.model, body, self.seed, ticks, cost)
                self.assertEqual(tc.encode(ordinary), tc.encode(actual))
                np.testing.assert_array_equal(body.observation, initial.observation)

    def test_features_use_actual_menu_size_and_retain_viewer_decision(self):
        body = screen.body("tracker", self.seed)
        agent = command_scale.ScaleAgent(self.model, self.seed, tc.RULE, tc.coefficients(tc.prior()))
        before = np.append(body.observation, 0)
        agent.connect(len(before), body.motors)
        for t, menu in enumerate(command_interval.proposals(self.seed, body.motors, 4, "budget")):
            before_error = agent.error.copy()
            predicted = agent.forecasts(before, menu, horizon=2).mean(axis=1)
            mean_square = np.mean(menu**2, axis=1)
            gap = predicted - predicted[0]
            expected = gap - tc.prior() * gap.std() * np.prod(before_error) * mean_square
            action = agent.choose(before, menu, horizon=2)
            index, raw, adjusted = agent.decision
            self.assertEqual(index, int(expected.argmax()))
            np.testing.assert_array_equal(raw, predicted)
            np.testing.assert_allclose(adjusted, expected, atol=1e-14)
            np.testing.assert_array_equal(action, menu[index])
            np.testing.assert_array_equal(agent.error, before_error)
            reward = body.step(action, ticks=4)
            after = np.append(body.observation, reward)
            agent.observe(action, after - before, before=before)
            before = after
            if t == 5:
                break

    def test_branch_calibration_really_uses_four_tick_worlds_and_both_phases(self):
        original = command_scale.outcomes
        calls = []

        def recording(body, menus):
            calls.append((body.ticks, menus.shape[1]))
            return original(body, menus)

        with (
            patch.object(screen, "body", side_effect=AssertionError),
            patch.object(command_scale, "outcomes", side_effect=recording),
        ):
            for pairs in ((9, 10), (10, 9)):
                x, y = command_scale.collect(self.model, 330, 1, 0, count=2, ticks=4, pairs=pairs)
                n = 1 + 2 * pairs[0]
                self.assertEqual(x.shape, (8, n, 21))
                self.assertEqual(y.shape, (8, n, 5))
                self.assertTrue(np.isfinite(tc.quality(x, y)).all())
        self.assertEqual(calls, [(4, 19)] * 4 + [(4, 21)] * 4)

    def test_grid_matches_unpadded_explicit_comparisons_and_ties(self):
        rng = np.random.default_rng(42)
        total = np.zeros((4, len(tc.GRID)))
        direct = np.zeros_like(total)
        for size in (19, 21):
            x = rng.normal(size=(5, size, 21))
            x[:, :, -1] = abs(x[:, :, -1]) / 1000
            x[:, 0] = 0
            y = rng.normal(size=(5, size, 5))
            total += tc.quality(x, y)
            for i, cost in enumerate(tc.GRID):
                choice = np.argmax(x @ tc.coefficients(cost), axis=1)
                for j, horizon in enumerate(tc.TARGETS):
                    direct[j, i] += y[np.arange(len(y)), choice, :horizon].mean(axis=-1).sum()
        np.testing.assert_allclose(total, direct)
        picked = tc.calibrate([total] * 3)
        self.assertEqual(list(picked.values()), tc.GRID[direct.argmax(axis=1)].tolist())
        self.assertEqual(set(tc.calibrate([np.zeros_like(total)] * 3).values()), {0.0})

    def test_shrinkage_uses_only_completed_steps_and_deduplicates_unchanged_rules(self):
        rng = np.random.default_rng(413)
        seen = np.repeat(command_scale.PREFIXES, 2)
        x = rng.normal(size=(len(seen), 19, 21))
        y = rng.normal(size=(len(seen), 19, 5))
        x[:, 0] = 0
        x[:, :, -1] = abs(x[:, :, -1]) / 1000
        x[seen == 0, :, -1] = 0
        table = tc.shrink_quality(x, y, 2)
        for i, pseudo in enumerate(tc.PSEUDO):
            shrunk = x.copy()
            if pseudo:
                shrunk[:, :, -1] *= (seen[:, None] / (seen[:, None] + pseudo)) ** 2
            np.testing.assert_allclose(table[:, i], tc.quality(shrunk, y)[-1])
        costs = {"published": tc.prior(), "fit-5": tc.GRID[-1]}
        table.fill(0)
        table[-1, 1] = 1
        selected = tc.shrink_calibration(costs, [table] * 3)
        self.assertEqual(selected, {"published": 0, "fit-5": 1})
        settings = tc.conditions(costs, selected)
        self.assertEqual(settings["published"], settings["shrink-published"])
        self.assertNotEqual(settings["fit-5"], settings["shrink-fit-5"])

    def test_development_guards(self):
        with patch.object(tc.interval_training, "fit", side_effect=AssertionError):
            for init, ticks in ((-1, 4), (330, 1)):
                with self.assertRaises(ValueError):
                    tc.train(init, ticks)
        for bad in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                tc.coefficients(bad)
        with self.assertRaises(ValueError):
            command_scale.collect(self.model, 330, 1, 0, count=2, pairs=(9, 0))
        with self.assertRaises(ValueError):
            tc.calibrate([])
        with self.assertRaises(ValueError):
            tc.shrink_calibration({}, [])
        for cost, pseudo in ((None, 1), (tc.prior(), -1)):
            with self.assertRaises(ValueError):
                tc.visit(self.model, None, self.seed, 4, cost, pseudo)

    def test_saved_records_are_paired_and_check_both_development_baselines(self):
        path = tc.DATA / "timed-cost.json"
        data = json.loads(path.read_text())
        self.assertEqual(path.read_bytes(), tc.encode(data))
        tc.compare_references(data)
        for row in data["runs"]:
            self.assertIn(row["init"], screen.INITS)
            self.assertEqual(len(row["trials"]), 28)
            for visit in row["trials"]:
                self.assertIn(visit["seed"], screen.seeds(row["init"]))
                self.assertIn(visit["body"], screen.BODIES)
                self.assertEqual(visit["decisions"] * row["ticks"], 1000)
                self.assertEqual(visit["proposals"], 5000)
        metrics = list(tc.summarize(data))
        policies = tc.conditions(data["costs"], data["shrinkage"])
        self.assertEqual(len(metrics), len(tc.TIMES) * len(set(policies.values())))
        self.assertTrue(all(row["n"] == 84 for row in metrics))
        data["runs"].append(data["runs"][0])
        with self.assertRaises(ValueError):
            list(tc.summarize(data))
