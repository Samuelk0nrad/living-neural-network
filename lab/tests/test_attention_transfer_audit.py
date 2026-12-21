"""Verify the development rerun, held branches, crossed readouts and aggregation."""

import json
import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from lab.continual import (
    command_interval,
    goals,
    proposal_sampling,
    screen,
    timing_check,
)
from lab.continual.attention import motion
from lab.continual.attention import transfer_audit as audit
from lab.continual.attention import transfer_audit_results as results
from lab.continual.attention import transfer_audit_study as study
from lab.continual.context import ContextAgent


class TransferAuditTests(unittest.TestCase):
    def test_exact_frozen_forecasts_with_partial_and_complete_context(self):
        rng = np.random.default_rng(411)
        seen = rng.uniform(-1, 1, (224, 6))
        seen[0, -1] = 0
        actions = rng.uniform(-1, 1, (223, 3))
        for case in audit.DRIVERS:
            net = motion.model(51, case)
            net.penalty = 0.001
            agent = ContextAgent(net, "frozen", 27)
            agent.connect(6, 3)
            for t, action in enumerate(actions, 1):
                agent.observe(action, seen[t] - seen[t - 1], before=seen[t - 1])
                if t in audit.CHECKS:
                    observer = audit._restore(net, seen[: t + 1], actions[:t])
                    np.testing.assert_array_equal(agent.past, observer.past)
                    np.testing.assert_array_equal(agent.memory, observer.memory)
                    menu = rng.uniform(-1, 1, (19 + 2 * (t % 2), 3))
                    x, adjustment = audit.forecast(observer, seen[t], menu)
                    predicted = audit.score(net, adjustment, x)
                    np.testing.assert_array_equal(predicted, agent.forecasts(seen[t], menu, horizon=2))

    def test_delayed_branches_keep_pending_command_and_random_state(self):
        for name in screen.BODIES:
            plant = screen.body(name, 19)
            body = timing_check.Delay(deepcopy(plant))
            command = np.linspace(-0.9, 0.8, plant.motors)
            body.step(command, ticks=4)
            plant.step(np.zeros(plant.motors), ticks=2)
            plant.step(command, ticks=2)
            original = body.observation.copy()
            menu = np.stack((np.zeros_like(command), command, -command))
            readings, scores, failures = audit.branches(body, menu)
            for i, act in enumerate(menu):
                copy = deepcopy(plant)
                previous = command
                for step in (0, 1):
                    a = copy.step(previous, ticks=2)
                    b = copy.step(act, ticks=2)
                    np.testing.assert_array_equal(readings[i, step], copy.observation)
                    self.assertEqual(scores[i, step], (a + b) / 2)
                    previous = act
                self.assertEqual(failures[i], copy.crashes - body.crashes)
            np.testing.assert_array_equal(original, body.observation)
            np.testing.assert_array_equal(body.pending, command)

    def test_offline_rankings_and_replans_preserve_the_driver(self):
        models = {case: motion.model(46, case) for case in (*audit.DRIVERS, "original")}
        owner = audit.DRIVERS[1]
        for name, delay in (("polar", 0), ("cartpole", 40)):
            body = screen.body(name, 17)
            if delay:
                body = timing_check.Delay(body)
            original = command_interval.visit(
                models[owner],
                body,
                17,
                4,
                "budget",
                transform=lambda m: proposal_sampling.transform(m, "radius-square"),
            )
            stats, part, forks = audit.visit(models, owner, name, 17, delay)
            self.assertEqual(stats, {"body": name, "seed": 17, **original})
            self.assertLessEqual(part[1], original["crashes"])
            self.assertEqual(len(forks), 4)
            for measured, predictions in forks:
                shared = dict(zip(audit.SHARED, measured, strict=True))
                rows = [dict(zip(audit.METRICS, values, strict=True)) for values in predictions]
                best = [r["held"] + r["menu_regret"] for r in rows]
                np.testing.assert_allclose(best, best[0], rtol=0, atol=1e-14)
                if not shared["eligible"]:
                    self.assertEqual(sum(r["eligible_regret"] for r in rows), 0)

    def test_proxy_scores_use_only_measured_visible_pairs(self):
        rng = np.random.default_rng(65)
        for sensors in (2, 5, 38):
            x = rng.normal(size=(21, 2, sensors))
            target = audit.proxy_targets("arm", 87, sensors)
            wires, goals_used = target
            self.assertTrue(np.all(wires[:, 0] != wires[:, 1]))
            self.assertLessEqual(np.abs(goals_used).max(), 0.55)
            values = np.column_stack(
                [goals._score(x[..., pair], g).mean(1) for pair, g in zip(wires, goals_used, strict=True)]
            )
            np.testing.assert_array_equal(audit.proxy_values(x, target), values)


class SavedTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())
        cls.data = results.summarize(cls.raw)

    def test_primary_scores_and_duration_are_matched(self):
        self.assertEqual(len(self.raw["runs"]), 42)
        self.assertEqual(len(study.reference()), 1344)
        self.assertEqual(results.report(self.raw), results.OUTPUT.read_text())
        for case, delay in product(audit.DRIVERS, study.DELAYS):
            i = audit.DRIVERS.index(case)
            means, costs = [], []
            for r in self.raw["runs"]:
                for (driver, d), (visits, _, cells) in zip(study.GROUPS, r["rows"], strict=True):
                    if d != delay:
                        continue
                    if case == driver:
                        means.extend(v[0] for v in visits)
                    for j in (1, 2):
                        costs.append(cells[j][i][audit.METRICS.index("menu_regret")])
            self.assertEqual(len(means), 6 * 7 * 4)
            self.assertEqual(len(costs), 6 * 7 * 4 * 2)
            np.testing.assert_allclose(
                results.scores(self.data, "mean128", source=case, delay=delay), np.reshape(means, (6, -1)).mean(1)
            )
            np.testing.assert_allclose(
                results.scores(self.data, "menu_regret", case, delay=delay), np.reshape(costs, (6, -1)).mean(1)
            )

    def test_symmetric_decomposition(self):
        for body, delay, pair in product(screen.BODIES, study.DELAYS, range(2)):
            total, motion_part, readout = results.components(self.data, pair, body=body, delay=delay)
            direct = results.difference(self.data, pair, "menu_regret", body=body, delay=delay)
            np.testing.assert_allclose(total, direct, atol=1e-15, rtol=0)
            np.testing.assert_allclose(total, motion_part + readout, atol=1e-15, rtol=0)
        # If both readouts are equivalent, only motion can contribute.
        motion_only = {**self.data, "cross": self.data["menu_regret"]}
        _, _, readout = results.components(motion_only, 0)
        np.testing.assert_array_equal(readout, 0)
        # If motion is identical, the partner score is the other model's native score.
        reward_only = {**self.data, "cross": self.data["menu_regret"][..., [1, 0, 3, 2]]}
        _, motion_part, _ = results.components(reward_only, 0)
        np.testing.assert_array_equal(motion_part, 0)

    def test_reject_broken_controls(self):
        for fault in ("body", "identity", "visit", "failure", "held", "frequency", "subset"):
            raw = {**self.raw, "runs": list(self.raw["runs"])}
            record = raw["runs"][0] = deepcopy(raw["runs"][0])
            visits, shared, scores = record["rows"][0]
            if fault == "body":
                record["body"] = "unknown"
            elif fault == "identity":
                record["sha256"]["original"] = "0" * 64
            elif fault == "visit":
                visits[0][2] += 0.02
            elif fault == "failure":
                visits[0][1] = visits[0][3] + 1
            elif fault == "held":
                scores[0][0][audit.METRICS.index("held")] += 0.001
            elif fault == "frequency":
                shared[0][audit.SHARED.index("recent_failure")] = 0.125
            elif fault == "subset":
                scores[0][0][audit.METRICS.index("eligible_regret")] = 2.5
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                results.summarize(raw)
