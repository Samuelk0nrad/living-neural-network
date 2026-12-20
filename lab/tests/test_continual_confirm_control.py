"""Contract checks for the reserved study using only small synthetic stand-ins."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import confirm_control as study
from lab.continual.generalize import Baseline
from lab.continual.lifetime import ROUTE, lifetime, schedule


class Tape:
    """The same visible trajectory for every policy, recording actual actions."""

    def __init__(self, sensors, motors):
        self.start = np.linspace(-0.2, 0.3, sensors)
        self.motors = motors
        self.crashes = 0
        self.actions = []

    @property
    def observation(self):
        return self.start + 0.001 * len(self.actions)

    def step(self, action):
        self.actions.append(action.copy())
        return float(action.mean())


class ConfirmControlTests(unittest.TestCase):
    def test_paired_seeds_layouts_and_training_reuse(self):
        with (
            patch.object(study, "fit", return_value=None) as fit,
            patch.object(study, "switching", side_effect=lambda net, m, seed: seed),
            patch.object(study, "reversal", side_effect=lambda net, m, seed, s, a: (seed, s, a)),
        ):
            rows = [r for init in study.INITS for recipe in study.RECIPES for r in study.measure(init, recipe)]
        self.assertEqual(fit.call_count, 6 * len(study.RECIPES))
        self.assertEqual(len(rows), 48)
        self.assertEqual({r["init"] for r in rows}, set(range(20, 26)))
        expected = {
            "motion",
            "motion_frozen",
            "scratch",
            "delta",
            "neutral",
            "random",
            "fixed_varied",
            "temporary_varied",
        }
        self.assertEqual({r["method"] for r in rows}, expected)
        for row in rows:
            start = (row["init"] - 20) * 8
            indices = range(start, start + 8)
            lives = [9000 + i for i in indices] if row["method"] != "fixed_varied" else []
            reversals = []
            if row["method"] in ("fixed_varied", "temporary_varied"):
                reversals = [(9100 + i, *shape) for i in indices for shape in [(2, 2), (5, 3)]]
            self.assertEqual(row["lives"], lives)
            self.assertEqual(row["reversals"], reversals)

    def test_all_baseline_draws_including_warmup_and_returns(self):
        for baseline in (None, "random", "neutral"):
            body = Tape(5, 3)
            rows = lifetime(Baseline(), 3, [body], grid=False, reward=True, route=(0, 0), steps=18, baseline=baseline)
            expected = []
            for visit in (0, 1):
                for explore, command, _ in schedule(3, visit, 3, 18, grid=False):
                    random = baseline == "random" or (baseline is None and explore)
                    expected.append(command if random else np.zeros(3))
            np.testing.assert_array_equal(body.actions, expected)
            self.assertEqual(rows[1]["early"], rows[1]["no_gap"])
        with self.assertRaises(ValueError):
            lifetime(Baseline(), 3, [Tape(2, 2)], baseline="typo")

    def test_small_trained_models_cross_three_interfaces_without_resetting_weights(self):
        with patch.object(study, "EPISODES", 16), patch.object(study, "EPOCHS", 1):
            for recipe, methods in study.RECIPES.items():
                model = study.fit(2, recipe)
                if model is None:
                    continue
                birth = [w.copy() for w in model.weights]
                self.assertEqual((model.history, model.width), (8, 48))
                for method in methods:
                    agent = study.agent_for(model, method, 7)
                    update = {"motion_frozen": "frozen", "scratch": "online"}.get(method, "slow")
                    self.assertEqual(agent.learning.method, update)
                    bodies = [Tape(5, 3), Tape(8, 2), Tape(5, 1)]
                    with (
                        patch.object(study, "GeneratedBody", return_value=bodies[0]) as generated,
                        patch.object(study, "Wired", side_effect=bodies[1:]) as wired,
                        patch.object(study, "agent_for", return_value=agent),
                        patch.object(study, "lifetime", side_effect=lambda *a, **k: lifetime(*a, **k, steps=12)),
                    ):
                        results = study.switching(model, method, 7)
                    generated.assert_called_once_with(study.HOLDOUT, 7, sensors=5, motors=3)
                    self.assertEqual([c.args for c in wired.call_args_list], [("arm", 100007), ("cartpole", 200007)])
                    self.assertEqual([t["body"] for t in results["visits"]], list(ROUTE))
                    self.assertEqual(agent.learning.seen, 72)
                    if update == "frozen":
                        self.assertIsNone(agent.learning.optimizer)
                    else:
                        self.assertEqual(agent.learning.optimizer.steps, 72)
                    for w, original in zip(model.weights, birth, strict=True):
                        np.testing.assert_array_equal(w, original)

    def test_reversal_starts_at_command_101_and_both_late_quarters_are_saved(self):
        for sensors, motors in study.REVERSALS:
            body = Tape(sensors, motors)
            with patch.object(study, "GeneratedBody", return_value=body) as generated:
                row = study.reversal(None, "neutral", 11, sensors, motors)
            generated.assert_called_once_with(study.HOLDOUT, 11, sensors=sensors, motors=motors)
            self.assertEqual(len(body.actions), 200)
            self.assertEqual((row["seed"], row["sensors"], row["motors"]), (11, sensors, motors))
            sign = np.random.default_rng([11, 612, sensors, motors]).choice([-0.45, 0.45], size=2)
            target = np.tile(sign, (200, 1))
            target[100:] *= -1
            readings = body.start[:2] + np.arange(1, 201)[:, None] * 0.001
            expected = 2 / (1 + np.sum((readings - target) ** 2, axis=1) / 0.6**2) - 1
            self.assertAlmostEqual(row["quarter3"], np.mean(expected[100:150]))
            self.assertAlmostEqual(row["quarter4"], np.mean(expected[150:]))
            self.assertAlmostEqual(row["late"], np.mean(expected[100:]))
            self.assertAlmostEqual(row["mean"], np.mean(expected))


if __name__ == "__main__":
    unittest.main()
