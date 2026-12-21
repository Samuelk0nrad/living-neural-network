"""Verify paired reward maps, unmodified physics and the saved selection records."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import refinement_choice
from lab.continual import reward_shape as study


class LabelsTests(unittest.TestCase):
    def test_strict_order_range_and_mean_over_signs(self):
        x = np.linspace(-1, 1, 4097)
        rewards = np.stack((x, x))
        for case in study.CASES:
            result = study.transform(rewards, np.array([-1, 1]), case)
            self.assertTrue((np.diff(result, axis=1) > 0).all())
            np.testing.assert_array_equal(result[:, [0, -1]], rewards[:, [0, -1]])
            np.testing.assert_allclose(result.mean(axis=0), x, rtol=0, atol=2e-16)
            if case in ("base", "contrast"):
                np.testing.assert_array_equal(result[:, 2048], 0)
            else:
                np.testing.assert_array_equal(result[:, 2048], np.array([-1, 1]) * study.CASES[case][1])

    def test_signs_balanced_per_layout_family_and_delay(self):
        for layout in range(len(study.SHAPES)):
            lag = study.latency_training.delays(340, layout, 1024, "ends")
            sign = study.signs(340, layout, lag)
            np.testing.assert_array_equal(sign, study.signs(340, layout, lag))
            for ids in np.split(np.arange(len(sign)), len(study.FAMILIES)):
                for delay in (0, 2):
                    group = sign[ids[lag[ids] == delay]]
                    self.assertEqual(len(group), 128)
                    self.assertEqual(sum(group == 1), 64)
                    self.assertEqual(sum(group == -1), 64)

    def test_increasing_maps_can_reverse_a_two_step_preference(self):
        rewards = np.zeros((1, 64))
        rewards[0, 32:36] = [1, -0.8, 0, 0]
        transformed = study.transform(rewards, np.array([1]), "strong")
        self.assertAlmostEqual(study.margins(rewards)[0, 0], 0.1)
        self.assertAlmostEqual(study.margins(transformed)[0, 0], 0.181 - 0.45)

    def test_one_map_for_every_real_and_counterfactual_outcome(self):
        layout, n = 2, 16
        lag = study.latency_training.delays(340, layout, n, "ends")
        original = study.reached_branches.labelled(340, layout, n, 8, variant="future", ticks=4, delay_ticks=lag)
        x = original[-1]
        sign = study.signs(340, layout, lag)[:, None]
        for case, (kind, a) in study.CASES.items():
            trial = study.labelled(340, layout, n, 8, case)
            for got, expected in zip(trial[:-1], original[:-1], strict=True):
                np.testing.assert_array_equal(got, expected)
            expected = x + a * sign * (1 - x**2) * (x if kind == "contrast" else 1)
            np.testing.assert_allclose(trial[-1], expected, atol=3e-16, rtol=0)
            packed, _, target = study.rank_training.pack_branches(*trial, 8, zero=True)
            # At the first branch only the first three rewards are in memory.
            np.testing.assert_array_equal(packed[::8, -4:-1, -2], trial[-1][:, :3])
            np.testing.assert_array_equal(target[..., -1].reshape(n, -1), trial[-1][:, 32:])
            np.testing.assert_array_equal(target[:, 0, 0, -1].reshape(n, 8), trial[-1][:, 3:32:4])

    def test_reference_matches_unmodified_training(self):
        new, steps = study.fit(340, "base", episodes=64, epochs=1)
        old, expected = study.latency_training.fit(340, "ends", ticks=4, episodes=64, epochs=1)
        self.assertEqual(steps, expected)
        self.assertEqual(sum(w.size for w in new.weights), 4058)
        for a, b in zip(new.weights, old.weights, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_invalid_assignments_are_rejected(self):
        with self.assertRaises(ValueError):
            study.fit(340, "mild", episodes=32)
        with self.assertRaises(ValueError):
            study.transform(np.array([[0.5]]), np.array([0]), "mild")
        with self.assertRaises(ValueError):
            study.transform(np.array([[1.1]]), np.array([1]), "strong")
        with patch.object(study, "fit") as fit:
            with self.assertRaises(ValueError):
                study.pretrain(339, "base", study.ARCHIVES)
            fit.assert_not_called()


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())

    def test_saved_runs_pass_the_common_selection_analysis(self):
        key = "reward-shape"
        registration = {key: (study.CASES, "base", key + ".md")}
        scores = refinement_choice.scores(self.raw, key, studies=registration)
        self.assertEqual(set(scores), set(study.CASES) - {"base"})
        for values in scores.values():
            self.assertEqual(values["main"].shape, (6,))
            refinement_choice.describe(values)
        budget = study.scale_current
        runs = json.loads(budget.SOURCE.read_text())["runs"]
        expected = {r["init"]: r["sha256"] for r in runs if r["case"] == budget.DEFAULT}
        actual = {r["init"]: r["sha256"] for r in self.raw["runs"] if r["case"] == "base"}
        self.assertEqual(actual, expected)
        self.assertEqual(len({r["sha256"] for r in self.raw["runs"]}), 24)
        note = study.SOURCE.parent.parent / "reward-shape.md"
        self.assertIn(study.report(self.raw), note.read_text())

    def test_changed_budget_or_reference_fails(self):
        with self.assertRaises(ValueError):
            study.validate({**self.raw, "runs": self.raw["runs"][:-1]})
        raw = deepcopy(self.raw)
        raw["runs"][0]["updates"] -= 1
        with self.assertRaises(ValueError):
            study.validate(raw)
        raw = deepcopy(self.raw)
        raw["runs"][0]["goals"][0]["ring"] += 1e-8
        with self.assertRaisesRegex(ValueError, "Default outcomes"):
            study.report(raw)


if __name__ == "__main__":
    unittest.main()
