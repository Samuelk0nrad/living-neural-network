"""Reward accounting and negative controls for the offline decision analysis."""

import unittest
from itertools import permutations

import numpy as np

from lab.continual.trust import choices, selectivity


def _examples():
    # Commands 0 and 1 are the endpoints. Command 2 is a third action.
    y = np.array([[[0, 0.8, 0], [0, 0.2, 0], [0, -0.5, 0], [0, -0.25, 0.25], [0, 0, -0.5], [0, 0.2, 0.5]]])
    p = np.zeros((1, 6), int)
    q = np.array([[1, 1, 1, 1, 1, 0]])
    a = np.array([[[1, 0, 0, 2, 1, 2]]])
    return y, p, q, a


class Selectivity(unittest.TestCase):
    def test_useful_harmful_and_tied_decisions_reconcile_with_third_actions(self):
        x = selectivity.decompose(*_examples())
        self.assertEqual((x["useful"], x["harmful"], x["tie"], x["same"], x["third"]), (2, 2, 2, 1, 2))
        self.assertAlmostEqual(x["gain"], 1.3 / 6)
        self.assertAlmostEqual(x["gain"], x["live_cost"] - x["cost"])
        self.assertAlmostEqual(x["gain"], x["useful_gain"] + x["harmful_gain"] + x["tie_gain"])
        self.assertAlmostEqual(x["gain"], x["endpoint_gain"] + x["third_gain"])
        self.assertAlmostEqual(x["endpoint_gain"], 0.3 / 6)
        self.assertAlmostEqual(x["third_gain"], 1 / 6)
        self.assertAlmostEqual(x["tie_third"], 0.5 / 6)
        self.assertAlmostEqual(x["harmful_third"], 0.5 / 6)
        self.assertAlmostEqual(x["kept"], 0.8)
        self.assertAlmostEqual(x["avoided"], 1.0)
        self.assertAlmostEqual(x["revert"], 0.5)
        self.assertAlmostEqual(x["vs_matched"], 0.55 / 6)
        self.assertEqual(x["vs_matched"], x["vs_blanket"])

    def test_matched_reference_exhausts_only_disagreeing_endpoint_positions(self):
        y, p, q, a = _examples()
        y = np.concatenate((y, -y))
        p, q = (np.tile(x, (2, 1)) for x in (p, q))
        a = np.concatenate((a, np.array([[[0, 1, 0, 2, 0, 0]]])), axis=1)
        x = selectivity.decompose(y, p, q, a)
        observed = np.take_along_axis(y, a[0, ..., None], axis=-1)[..., 0]
        # The fourth position is a third action and the sixth has agreeing
        # endpoints. The fifth is a payoff tie on distinct commands and stays.
        eligible = [0, 1, 2, 4]
        expected = []
        for i in range(2):
            distribution = [y[i, eligible, idx].sum() for idx in permutations(a[0, i, eligible])]
            expected.append(observed[i, eligible].sum() - np.mean(distribution))
        self.assertAlmostEqual(x["vs_matched"], sum(expected) / 12)
        self.assertNotAlmostEqual(x["vs_matched"], x["vs_blanket"])

    def test_shuffled_decisions_use_fractional_counts_without_multiplying_sample_size(self):
        y, p, q, a = _examples()
        both = np.concatenate((a, q[None]))
        actual = selectivity.decompose(y, p, q, both)
        self.assertEqual(actual["n"], 6)
        self.assertEqual(actual["third"], 1)
        self.assertAlmostEqual(actual["gain"], 0.65 / 6)
        self.assertAlmostEqual(actual["kept"], 0.9)
        self.assertAlmostEqual(actual["avoided"], 0.25 / (0.5 + 0.125))
        self.assertAlmostEqual(actual["revert"], 2 / 9)

    def test_zero_opportunity_and_unavailable_actions(self):
        y, p, q, a = _examples()
        row = selectivity.decompose(y, p, p, a)
        self.assertEqual(row["tie"], 6)
        self.assertEqual(row["vs_matched"], 0)
        self.assertIsNone(row["kept"])
        self.assertIsNone(row["avoided"])
        self.assertIsNone(row["selectivity"])
        y[0, 0, 2] = -np.inf
        for bad in (-1, 2, 3):
            a[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                selectivity.decompose(y, p, q, a)
        with self.assertRaises(ValueError):
            selectivity.decompose(y[:, :1], p, q, a)

    def test_matching_blocks_respect_body_delay_checkpoint_and_start(self):
        grid = np.arange(np.prod(choices.SHAPE)).reshape(choices.SHAPE)
        for bodies in selectivity.GROUPS.values():
            blocks = selectivity._blocks(grid.ravel(), bodies)
            manual = [
                grid[choices.BODIES.index(body), delay, :, check]
                for body in bodies
                for delay in range(2)
                for check in range(8)
            ]
            np.testing.assert_array_equal(blocks, manual)

    def test_paired_resampling_and_archive_validation(self):
        rows = [{"gain": i / 8} for i in range(12)]
        control = [{"gain": x["gain"] - 0.125} for x in rows]
        self.assertEqual(selectivity.interval(rows, "gain", choices.DRAWS, control), [0.125] * 3)
        selectivity.verify(rows, rows)
        with self.assertRaises(ValueError):
            selectivity.verify(rows, control)
        with self.assertRaises(ValueError):
            selectivity.verify(rows[:-1], rows)
