"""Verify exact training budgets, objective order and paired evaluation for both schedules."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import mixed_horizon as study
from lab.continual import multistep
from lab.continual.data import datasets
from lab.continual.ports import PortPredictor
from lab.transfer.model import Adam


class MixedHorizonTests(unittest.TestCase):
    def test_exact_counts_per_pass_and_shared_independent_ranking(self):
        schedules = study.schedules(987, 16, 256)
        self.assertEqual(tuple(schedules), study.CASES)
        self.assertFalse(schedules["teacher"].any())
        self.assertTrue(schedules["path"].all())
        fixed, changing = schedules["mixed"], schedules["curriculum"]
        np.testing.assert_array_equal(fixed.sum(axis=1), 128)
        np.testing.assert_array_equal(changing.sum(axis=1), [64] * 8 + [192] * 8)
        self.assertEqual(fixed.sum(), changing.sum())
        self.assertFalse(np.any(changing[:8] & ~fixed[:8]))
        self.assertFalse(np.any(fixed[8:] & ~changing[8:]))
        np.testing.assert_array_equal(study.schedules(987, 16, 256)["mixed"], fixed)
        self.assertFalse(np.array_equal(study.schedules(988, 16, 256)["mixed"], fixed))
        self.assertEqual(len(np.unique(fixed, axis=0)), 16)
        for epochs, batches in ((1, 4), (0, 4), (2, 0), (2, 6)):
            with self.assertRaises(ValueError):
                study.schedules(987, epochs, batches)

    def test_both_anchors_match_original_training_bit_for_bit(self):
        original = multistep.fit(987, episodes=16, epochs=2)
        models = study.fit(987, episodes=16, epochs=2)
        self.assertEqual(tuple(models), study.CASES)
        for case in ("teacher", "path"):
            self.assertEqual(models[case][1], original[case][1])
            for new, old in zip(models[case][0].weights, original[case][0].weights, strict=True):
                np.testing.assert_array_equal(new, old)

    def test_each_mixture_matches_one_adam_over_the_same_shuffled_blocks(self):
        seed = 989
        models = study.fit(seed, episodes=16, epochs=2)
        # Build blocks independently from the ordinary one-step examples.
        (rows,) = datasets(seed, 16)
        data = (rows[0][::4], rows[1].reshape(-1, 4, 2), rows[2].reshape(-1, 4, 2))
        for case in ("mixed", "curriculum"):
            model, steps = models[case]
            self.assertEqual(steps, 8)
            self.assertEqual(sum(w.size for w in model.weights), 3745)
            control = PortPredictor(seed, width=48)
            objective = multistep.BlockLoss(control, "teacher")
            optimizer = Adam(objective, 0.002)
            shuffle = np.random.default_rng([seed, 2])
            for plan in study.schedules(seed, 2, 4)[case]:
                batches = shuffle.permutation(len(data[0])).reshape(4, 32)
                for use_path, batch in zip(plan, batches, strict=True):
                    objective.case = "path" if use_path else "teacher"
                    optimizer.update(*(column[batch] for column in data))
            for actual, expected in zip(model.weights, control.weights, strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_evaluation_reuses_the_unmodified_probes_with_disjoint_lives(self):
        with patch.object(study, "fit") as fit, patch.object(multistep, "evaluate") as evaluate:
            for i, init in enumerate(study.INITS):
                self.assertIs(study.measure(init), evaluate.return_value)
                fit.assert_called_with(init, episodes=1024, epochs=16)
                evaluate.assert_called_with(init, fit.return_value, 23000 + i * 4, episodes=1024, lives=4)
        self.assertEqual(list(study.INITS), list(range(160, 166)))


class SelectionTests(unittest.TestCase):
    def panel(self, mixed, curriculum):
        scores = {"teacher": (0.75, 0), "path": (0, 0.5), "mixed": mixed, "curriculum": curriculum}
        runs = []
        for i, init in enumerate(study.INITS):
            cases = {}
            for case, values in scores.items():
                trials = [
                    {"body": body, "mean": value, "seed": 23000 + 4 * i + j}
                    for body, value in zip(("arm", "delayed_arm"), values, strict=True)
                    for j in range(4)
                ]
                cases[case] = {"trials": trials}
            runs.append({"init": init, "cases": cases})
        return {"runs": runs}

    def test_strict_gains_on_both_criteria_and_ties_in_declared_order(self):
        # A tie in the mean or in the smaller anchor shortfall is insufficient.
        result = study.selection(self.panel((0.5, 0.25), (0.25, 0.75)))
        self.assertIsNone(result["selected"])
        self.assertEqual(result["cases"]["teacher"]["shortfall"], 0.5)
        self.assertEqual(result["cases"]["path"]["shortfall"], 0.75)
        mixed = (0.625, 0.375)
        self.assertEqual(study.selection(self.panel(mixed, (0.5, 0.875)))["selected"], "mixed")
        self.assertEqual(study.selection(self.panel(mixed, (0.625, 0.625)))["selected"], "curriculum")
        self.assertEqual(study.selection(self.panel(mixed, mixed))["selected"], "mixed")

    def test_unpaired_lives_cannot_decide_the_winner(self):
        raw = self.panel((0.625, 0.375), (0.25, 0.75))
        raw["runs"][1]["cases"]["mixed"]["trials"][0]["seed"] += 500
        with self.assertRaises(ValueError):
            study.selection(raw)

    def test_relative_error_pools_squared_errors_before_division(self):
        panels = [{"8": {"error": 2, "still": 4}}, {"8": {"error": 1, "still": 2.5}}]
        self.assertAlmostEqual(study.relative_error(panels, 8), 5 / 22.25)
