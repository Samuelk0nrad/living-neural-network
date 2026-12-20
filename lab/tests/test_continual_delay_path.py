"""Verify matched training on the original varied-delay rows and fresh frozen trials."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import delay_check, lifetime, mixed_horizon, multistep
from lab.continual import delay_path as study
from lab.continual.core import advance
from lab.continual.ports import PortPredictor
from lab.transfer.heldout import Trial
from lab.transfer.model import GRID, Adam


class DelayPathTests(unittest.TestCase):
    def test_each_fit_matches_one_optimizer_on_the_original_varied_delay_rows(self):
        seed = 984
        models = study.fit(seed, episodes=16, epochs=2)
        self.assertEqual(tuple(models), ("teacher", "mixed", "path"))
        past, actions, delta = delay_check.training_data(seed, "varied", 16)
        data = (past[::4], actions.reshape(-1, 4, 2), delta.reshape(-1, 4, 2))
        plans = mixed_horizon.schedules(seed, 2, 4)
        for case, (model, steps) in models.items():
            self.assertEqual(steps, 8)
            self.assertEqual(sum(w.size for w in model.weights), 3745)
            control = PortPredictor(seed, history=8, width=48)
            objective = multistep.BlockLoss(control, "teacher")
            optimizer = Adam(objective, 0.002)
            shuffle = np.random.default_rng([seed, 2])
            for plan in plans[case]:
                batches = shuffle.permutation(len(data[0])).reshape(4, 32)
                for use_path, batch in zip(plan, batches, strict=True):
                    objective.case = "path" if use_path else "teacher"
                    optimizer.update(*(column[batch] for column in data))
            for actual, expected in zip(model.weights, control.weights, strict=True):
                np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            study.fit(seed, episodes=17, epochs=2)

    def test_defaults_pair_all_48_trials_at_equal_budget(self):
        with patch.object(study, "fit") as fit, patch.object(study, "evaluate") as evaluate:
            for i, init in enumerate(study.INITS):
                self.assertIs(study.measure(init), evaluate.return_value)
                fit.assert_called_with(init, episodes=4096, epochs=8)
                evaluate.assert_called_with(
                    init, fit.return_value, 29000 + i * 8, episodes=4096, trials=8, probes=32
                )
        self.assertEqual(list(study.INITS), list(range(220, 226)))
        self.assertEqual((study.DEPTH, study.BATCH, study.STEPS), (4, 32, 32))
        plans = mixed_horizon.schedules(984, 8, 1024)
        for case, count in zip(study.CASES, (0, 512, 1024), strict=True):
            self.assertEqual(plans[case].size, 8192)
            np.testing.assert_array_equal(plans[case].sum(axis=1), count)

    def test_private_probes_and_all_six_frozen_visits_share_the_declared_starts(self):
        init, seed = 985, 991
        models = study.fit(init, episodes=16, epochs=2)
        initial = {case: deepcopy(m.weights) for case, (m, _) in models.items()}
        starts = []
        visit = lifetime.visit_body

        def capture(agent, body, draws, **options):
            self.assertIsNone(agent.past)
            self.assertEqual(agent.learning.method, "frozen")
            self.assertEqual(body._world.time, 0)
            self.assertEqual(options, {"horizon": 2, "reward": False, "last_reward": 0})
            starts.append((body, draws))
            return visit(agent, body, draws, **options)

        with patch.object(lifetime, "visit_body", capture):
            result = study.evaluate(init, models, seed, episodes=16, trials=1, probes=3)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(starts), 6)
        self.assertEqual(len({id(body) for body, _ in starts}), 6)
        self.assertTrue(all(draws is starts[0][1] for _, draws in starts))
        primary = delay_check.collect(seed, 3)
        matched = delay_check.collect(seed, 3, matched=True)
        for case, (model, _) in models.items():
            record = result["cases"][case]
            self.assertEqual((record["parameters"], record["updates"], record["physical"]), (3745, 8, 512))
            (row,) = record["trials"]
            controls = row["control"]
            self.assertEqual(
                row,
                {
                    "seed": seed,
                    **delay_check.score(model, *primary),
                    "matched": delay_check.score(model, *matched),
                    "control": controls,
                },
            )
            self.assertEqual(tuple(controls), ("arm", "delayed_arm"))
            for name in controls:
                self.assertEqual(controls[name], self.independent_control(model, seed, name))
            for before, after in zip(initial[case], model.weights, strict=True):
                np.testing.assert_array_equal(before, after)

    def independent_control(self, model, seed, name):
        # Replay every visit from the same unprobed start using direct two-step forecasts.
        body = Trial(name, seed)
        history = np.zeros((8, 4))
        held = np.repeat(GRID[:, None], 2, axis=1)
        rewards = []
        for explore, command, _ in lifetime.schedule(seed, 0, 2, 200, grid=True):
            before = body.observation
            if not explore:
                endpoint = before + model.rollout(history, held).sum(axis=1)
                command = GRID[np.argmin(np.sum(endpoint**2, axis=1))]
            rewards.append(body.step(command))
            history = advance(history, command, body.observation - before)
        return {
            "mean": np.mean(rewards),
            "early": np.mean(rewards[:50]),
            "late": np.mean(rewards[100:]),
            "crashes": 0,
        }
