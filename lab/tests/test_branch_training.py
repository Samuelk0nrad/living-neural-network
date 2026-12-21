"""Cross-check the teacher labels, compute controls and the independent screening rule."""

import json
import unittest
from itertools import product

import numpy as np

from lab.continual import branch_choice as choice
from lab.continual import branch_training as study
from lab.continual import rank_training, selection


class BranchTrainingTests(unittest.TestCase):
    def setUp(self):
        self.init, self.layout = 341, 1
        self.n = 64
        self.base = study.base_dataset(self.init, self.layout, self.n, 8)
        self.mask = np.zeros(len(self.base[0]), dtype=bool)
        self.blocks = list(study.groups(self.init, self.layout, self.n))
        for rows in self.blocks:
            self.mask[rows] = True
        self.rng = np.random.default_rng(42)
        self.returns, self.control = self.rng.uniform(-1, 1, (2, len(self.mask), 3, 2))

    def process(self, case):
        return study.processed(self.base, self.mask, self.returns, self.control, self.init, self.layout, case)

    def test_matched_example_and_simulation_counts(self):
        self.assertEqual(self.mask.sum(), self.n * 2)
        self.assertEqual(len(self.blocks), 4 * 2 * 2)
        self.assertEqual(len(set(np.concatenate(self.blocks))), self.n * 2)
        self.assertEqual(
            study.EPISODES * 4 * (32 + 3 * len(rank_training.PREFIXES)),
            study.EPISODES * (32 + 3 * len(rank_training.PREFIXES) + 2 * 3 * 2 * 14),
        )
        self.assertIs(self.process("base"), self.base)
        with self.assertRaises(ValueError):
            self.process("more")

    def test_shuffle_preserves_the_distribution_in_each_stratum(self):
        original = self.process("preference-replan")[2][:, 0, 0, -1]
        shuffled = self.process("preference-shuffle")[2][:, 0, 0, -1]
        self.assertTrue(np.all(original[~self.mask] == 0))
        self.assertFalse(np.array_equal(original, shuffled))
        np.testing.assert_array_equal(shuffled, self.process("preference-shuffle")[2][:, 0, 0, -1])
        for rows in self.blocks:
            np.testing.assert_array_equal(np.sort(original[rows]), np.sort(shuffled[rows]))
        self.mask[self.blocks[0][0]] = False
        with self.assertRaisesRegex(ValueError, "shuffling blocks"):
            self.process("preference-shuffle")

    def test_all_replanned_and_random_gaps_are_measured_without_using_the_other_arm(self):
        for case, values in (("replan", self.returns), ("random", self.control)):
            packed, actions, y = self.process("preference-" + case)
            self.assertIs(packed, self.base[0])
            self.assertIs(actions, self.base[1])
            np.testing.assert_array_equal(y[..., :-1], self.base[2])
            for i in np.flatnonzero(self.mask):
                a = (y[i, 0, :, -2] - y[i, 1, :, -2]).mean()
                b = (values[i, :, 0] - values[i, :, 1]).mean()
                np.testing.assert_allclose(y[i, ..., -1], (a + b) / 2, atol=1e-14)
        # A selected zero mixed gap still replaces the short contrast.
        idx = self.blocks[0][0]
        scores = self.base[2][idx, ..., -1].mean(axis=-1)
        self.returns[idx] = scores[::-1]
        regressed = self.process("regression-replan")[2]
        self.assertFalse(np.array_equal(regressed[idx], self.base[2][idx]))

    def test_regression_gradients_match_the_stated_loss(self):
        y = self.base[2][..., -1]
        signs = rank_training.BRANCH_SIGNS.reshape(2, 2)
        strength = study.STRENGTH
        for source in study.SOURCES:
            adjusted = self.process("regression-" + source)[2]
            np.testing.assert_array_equal(adjusted[~self.mask], self.base[2][~self.mask])
            np.testing.assert_array_equal(adjusted[..., :-1], self.base[2][..., :-1])
            np.testing.assert_allclose(adjusted[..., -1].mean(axis=(1, 2)), y.mean(axis=(1, 2)), atol=1e-14)
            gap = self.process("preference-" + source)[2][:, 0, 0, -1]
            v = self.rng.normal(size=y.shape)
            p = (v[:, 0] - v[:, 1]).mean(axis=1)
            a = (y[:, 0] - y[:, 1]).mean(axis=1)
            target = np.where(self.mask, gap, a)
            # Gradient wrt each of the four rewards, scaled by the number of examples.
            actual = v - adjusted[..., -1]
            actual = (actual + strength * (actual * signs).mean(axis=(1, 2))[:, None, None] * signs) / 4
            expected = (v - y) / 4 + (strength / 8) * (p - target)[:, None, None] * signs
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)

    def test_candidate_has_to_beat_the_negative_and_equal_simulation_controls(self):
        def row(delta):
            return {
                "ordinary": delta,
                "delayed": delta,
                "first": 6,
                "second": 6,
                "minimum": delta,
                "losses": [],
                "failures": [0, 0, 0],
            }

        data = {k: row(-0.02) for k in study.CASES if k != "base"}
        self.assertIsNone(choice.select(data))
        for mode in study.OBJECTIVES:
            key = mode + "-replan"
            with_candidate = {**data, key: row(0.01)}
            self.assertEqual(choice.select(with_candidate), key)
            for control in ("random", "shuffle"):
                self.assertIsNone(choice.select({**with_candidate, mode + "-" + control: row(0.01)}))
            self.assertEqual(choice.select({**with_candidate, "more": row(0.02)}), "more")

    def test_report_and_all_matched_branches(self):
        raw = json.loads(study.SOURCE.read_text())
        self.assertEqual(choice.report(raw), choice.OUTPUT.read_text())
        self.assertEqual([(r["case"], r["init"]) for r in raw["runs"]], list(product(study.CASES, selection.INITS)))
        raw["diagnostics"][0][0]["comparisons"] -= 1
        with self.assertRaisesRegex(ValueError, "balanced"):
            choice.summarize(raw)
        raw["examples"]["teacher"] = 341
        with self.assertRaisesRegex(ValueError, "teaching"):
            choice.summarize(raw)

    def test_consistency_scores_only_the_future_left_out_and_breaks_ties_toward_zero(self):
        gap = np.array([0, 0.1, 0.25, -0.5])
        values = np.array([[1, 1, 1], [-1, -1, 0.2], [-0.5, 0, -0.25], [0.5, 0.5, 0.5]])
        stats = study.consistency(gap, values)
        self.assertEqual(stats["changed"], 3)
        self.assertEqual(stats["agreed_changes"], 2)
        for key in ("held_short", "held_mixed"):
            mistakes = []
            for short, scores in zip(gap, values, strict=True):
                for i, score in enumerate(scores):
                    other = (scores[(i + 1) % 3] + scores[(i + 2) % 3]) / 2
                    estimate = short if key == "held_short" else (short + other) / 2
                    mistakes.append(max(0, -score if estimate > 1e-12 else score))
            self.assertAlmostEqual(stats[key], np.mean(mistakes))
