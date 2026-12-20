import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, center_check, units
from lab.continual.worlds import FAMILIES


class CenterCheckTests(unittest.TestCase):
    def test_pair_is_a_separate_draw_shared_across_families(self):
        for seed in (3, 5, 6):
            expected = sorted(np.random.default_rng([seed, 754]).choice(5, size=2, replace=False))
            for name in FAMILIES:
                body = center_check.ReassignedBody(name, seed)
                self.assertEqual(body.reward_pair.tolist(), expected)
                self.assertLess(*body.reward_pair)
                self.assertEqual((body.sensors, body.motors, body.units), (5, 3, 1.0))
                np.testing.assert_array_equal(body.order, np.random.default_rng([seed, 707]).permutation(5))

    def test_matching_commands_leave_all_visible_readings_intact_through_reversal(self):
        for name in FAMILIES:
            seed = 5
            standard = units.UnitBody(name, seed, "original")
            reassigned = center_check.ReassignedBody(name, seed)
            self.assertEqual(reassigned.reward_pair.tolist(), [2, 4])
            np.testing.assert_array_equal(standard.observation, reassigned.observation)
            np.testing.assert_array_equal(standard.body.target, reassigned.body.target)
            np.testing.assert_array_equal(standard.order, reassigned.order)
            different = False
            for t, action in enumerate(np.random.default_rng(seed).uniform(-1, 1, (200, 3))):
                old = standard.step(action)
                new = reassigned.step(action)
                different |= new != old
                np.testing.assert_array_equal(standard.observation, reassigned.observation)
                raw = standard.observation[np.argsort(standard.order)]
                target = standard.body.target if t < 100 else -standard.body.target
                expected = 2 / (1 + np.sum((raw[[2, 4]] - target) ** 2) / 0.6**2) - 1
                self.assertEqual(new, expected)
                self.assertEqual(reassigned.body.scores[-1], expected)
                self.assertEqual(len(reassigned.body.scores), t + 1)
            self.assertTrue(different)

    def test_the_original_pair_is_retained_and_reproduces_every_reward(self):
        standard = units.UnitBody("slide", 3, "original")
        reassigned = center_check.ReassignedBody("slide", 3)
        self.assertEqual(reassigned.reward_pair.tolist(), [0, 1])
        for command in np.random.default_rng(6).uniform(-1.5, 1.5, (200, 3)):
            self.assertEqual(standard.step(command), reassigned.step(command))
            np.testing.assert_array_equal(standard.observation, reassigned.observation)

    def test_original_panels_reuse_the_unmodified_planner_and_keep_gain_statistics(self):
        model = balanced.BalancedProbe(3, "motion", True)
        model.importance[-1][:] = np.linspace(-0.2, 0.3, 24)
        for test in units.TESTS:
            original = balanced.visit(model, units.UnitBody("contact", 5, test), 5)
            trial = center_check.trial(model, "contact", 5, test)
            self.assertEqual(trial, {"body": "contact", "seed": 5, "test": test, **original})
        row = center_check.trial(model, "contact", 5, "reassigned")
        self.assertEqual(row["reward_pair"], [2, 4])
        self.assertGreater(row["gain"]["plans"], 0)
        self.assertTrue(-1 <= row["late"] <= 1)

    def test_matched_matrix_has_all_five_public_bodies_and_no_held_out_family(self):
        self.assertEqual(list(center_check.INITS), list(range(200, 206)))
        self.assertEqual(center_check.LIVES, 8)
        generated = ("slide", "lattice", "rotors", "contact")
        native = ("arm", "tracker", "cartpole", "raw_drone", "quad")
        tests = ("original", "quarter", "random", "reassigned")
        for centered in (False, True):
            model = balanced.BalancedProbe(3, "motion", centered)
            scores = {"mean": 0.0, "gain": {"plans": 1}, "crashes": 0}
            control = {"mean": 0.1, "crashes": 1}
            with (
                patch.object(balanced, "visit", return_value=scores) as visits,
                patch.object(units, "visit", return_value=control) as neutral,
                patch.object(center_check, "make_body", return_value=object()),
            ):
                row = center_check.evaluate(model, 3, 8192, 3)
            self.assertEqual((row["mode"], row["centered"], row["parameters"]), ("motion", centered, 4058))
            self.assertEqual(len(row["trials"]), 128)
            self.assertEqual(len(row["native"]), 40)
            self.assertEqual(visits.call_count, 168)
            self.assertEqual(neutral.call_count, 40)
            self.assertEqual(
                {(v["body"], v["seed"], v["test"]) for v in row["trials"]}, set(product(generated, range(3, 11), tests))
            )
            self.assertEqual({(v["body"], v["seed"]) for v in row["native"]}, set(product(native, range(103, 111))))
            self.assertTrue(all(v["neutral"] == control and v["gain"] == scores["gain"] for v in row["native"]))
            self.assertTrue(all(("reward_pair" in v) == (v["test"] == "reassigned") for v in row["trials"]))
            with (
                patch.object(balanced, "fit", return_value=(model, 8192)) as fit,
                patch.object(center_check, "evaluate") as evaluate,
            ):
                center_check.measure(3, centered)
                fit.assert_called_once_with(3, "motion", centered)
                evaluate.assert_called_once()
