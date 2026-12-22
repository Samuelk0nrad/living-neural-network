"""Causality, matched shuffles and reproducibility of the fixed-share diagnostic."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual.trust import choices, share, spec


def history(n):
    return np.zeros((n, spec.PAST, len(spec.FIELDS)))


class ShareTests(unittest.TestCase):
    def test_skip_missing_and_update_only_from_completed_pre_action_forecasts(self):
        h = history(4)
        h[1:, -1, :4] = [1, 1, -1, 1]
        h[2, -1, 1:4] = [20, -50, 90]
        h[3, :-1, 1:] = 9999
        h[3, -1, 4:] = 300
        rule = share.Share(2, 1 / 16)
        correct = 1 / 16 + (1 - 2 / 16) / (1 + np.exp(-2))
        np.testing.assert_allclose(rule.weight(h), [0.5, correct, correct, correct])
        np.testing.assert_allclose(rule.weight(h[:, :, [0, 1, 3, 2, 4, 5, 6, 7]]), 1 - rule.weight(h))

    def test_history_is_chronological_and_padding_applies_no_share(self):
        h = history(3)
        h[0, -2:, :4] = [[1, -1, -1, 1], [1, 1, -1, 1]]
        h[1] = h[0, ::-1]
        h[2, :2] = h[0, -2:]
        w = share.Share(128, 1 / 16).weight(h)
        np.testing.assert_allclose(w, [15 / 16, 1 / 16, 15 / 16])
        with self.assertRaises(ValueError):
            share.Share(1, 1 / 16)
        h[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            share.Share(2, 1 / 16).weight(h)

    def test_blending_can_choose_a_third_command_and_keeps_first_ties(self):
        h = history(2)
        m = np.zeros((2, spec.WIDTH, len(spec.COLUMNS)))
        m[:, :4, 0] = 1
        m[:, :4, 1:3] = np.array([3, -2, 1, 1])[:, None]
        m[:, :4, 3:] = np.array([-2, 3, 1, 1])[:, None]
        m[:, 4:, 1:] = 100
        h[1, -1, :4] = [1, 1, -1, 1]
        rule = share.Share(128, 1 / 16)
        np.testing.assert_array_equal(rule.index(h, m), [2, 1])
        np.testing.assert_array_equal(rule.index(h[1:], m[1:]), [1])
        rewards = np.zeros((2, spec.WIDTH))
        rewards[0, 0] = rewards[1, 1] = 1
        rewards[:, 4:] = 10
        self.assertEqual(share.grid_costs(h, m, rewards)[-3], 0.5)

    def test_tied_grid_and_invalid_costs(self):
        equal = np.ones(15)
        self.assertEqual(share.select(equal), [0.5, 1 / 64])
        self.assertEqual(share.select([1, 0, 0, *equal[3:]]), [0.5, 1 / 16])
        for bad in (equal[:-1], -equal, np.full(15, np.nan)):
            with self.assertRaises(ValueError):
                share.select(bad)

    def test_all_tuning_is_complete_before_opening_held_out_menus(self):
        rows = [{"init": i, "base": "origin", "tune": str(i), "rows": 1} for i in spec.FITS]

        def generated(init, split, fingerprint):
            self.assertEqual((split, fingerprint), ("tune", "origin"))
            return (history(1), np.ones((1, spec.WIDTH, 5)), np.zeros((1, spec.WIDTH))), {"sha256": str(init)}

        with (
            patch.object(share, "sources", return_value=rows),
            patch.object(share.fit, "load_data", side_effect=generated),
            patch.object(share.archive, "inputs", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            data = share.tune({})
            self.assertEqual(list(share.frozen(data, {})), list(spec.FITS))
            data["fits"][-1]["selected"] = list(share.GRID[-1])
            with self.assertRaisesRegex(ValueError, "selected configuration"):
                share.frozen(data, {})

    def test_exact_history_reassignment_stays_within_body_delay_and_checkpoint(self):
        n = int(np.prod(choices.SHAPE))
        h = history(n)
        _, _, start, checkpoint = np.indices(choices.SHAPE).reshape(4, n)
        positive = (start % 2 == 1) & (checkpoint % 2 == 1)
        h[:, -1, :4] = [1, -1, -1, 1]
        h[positive, -1, 1] = 1
        m = np.zeros((n, 21, 5))
        counts = 19 + 2 * (np.asarray(share.audit.CHECKS)[checkpoint] % 2)
        m[..., 0] = np.arange(21) < counts[:, None]
        m[:, 0, 1:3] = 1
        m[:, 1, 3:] = 1
        rewards = np.zeros((n, 21))
        rewards[np.arange(n), positive.astype(int)] = 1
        data = {"history": h, "menu": m, "rewards": rewards, "live": np.ones(n, dtype=int)}
        rule = share.Share(32, 1 / 64)
        true = share.replay(data, {"weight": 0.5}, rule)
        np.testing.assert_array_equal(true["cells"]["share"], 0)
        # Half the checkpoints contain an even mix of histories. Errors occur
        # on half the reassignments within each of those checkpoints only.
        np.testing.assert_array_equal(true["cells"]["share-shuffle"], 0.25)
        data["rewards"][:] = 0
        changed = share.replay(data, {"weight": 0.5}, rule)
        self.assertEqual(changed["indices"], true["indices"])
        np.testing.assert_array_equal(changed["cells"]["share-shuffle"], 0)

    def test_body_and_timing_means_preserve_the_fit_unit(self):
        y = np.arange(len(choices.BODIES) * 2).reshape(-1, 2)
        rows = [{"cells": {"share": y + k}} for k in (0, 10)]
        for group, delay in product(share.GROUPS.values(), (None, 0, 40)):
            slots = y[[choices.BODIES.index(name) for name in group]]
            expected = (slots if delay is None else slots[:, delay // 40]).mean()
            actual = share.mean_by_fit(rows, group, delay)
            np.testing.assert_allclose(actual["share"], [expected, expected + 10])
