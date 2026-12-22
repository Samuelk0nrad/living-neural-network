"""Replay only complete simulator examples. Evaluation uses the existing scorer."""

import importlib.util
import unittest

import numpy as np

from lab.continual.trust import balance


def _examples(delta):
    n = len(delta)
    history = np.zeros((n, 16, 8))
    menu = np.zeros((n, 21, 5))
    menu[:, 0] = [1, 0.1, 0.5, 0.8, -0.5]
    menu[:, 1] = [1, 0.2, 0.2, 0.0, 0.4]
    rewards = np.zeros((n, 21))
    rewards[:, 1] = delta
    return history, menu, rewards


class BalanceTests(unittest.TestCase):
    def test_equalizes_total_impact_without_changing_the_ties(self):
        # Six wins worth two each, three losses worth one. Balance by
        # impact retains three wins and presents each loss twice.
        delta = np.array([2, 2, 0, -1, 2, -1, 2, 2, -1, 0, 2])
        _, menu, rewards = _examples(delta)
        np.testing.assert_array_equal(balance.differences(menu, rewards), delta)
        for mode, counts in [("uniform", (6, 3)), ("root", (4, 5)), ("equal", (3, 6))]:
            rows = balance.indices(mode, menu, rewards, seed=982)
            self.assertEqual(len(rows), len(delta))
            self.assertEqual((sum(delta[rows] > 0), sum(delta[rows] < 0)), counts)
            np.testing.assert_array_equal(rows[delta == 0], np.flatnonzero(delta == 0))
            np.testing.assert_array_equal(delta[rows] == 0, delta == 0)
            if mode == "equal":
                self.assertEqual(delta[rows].sum(), 0)

    def test_one_sign_or_only_ties_preserves_exact_input_order(self):
        for sign in (-1, 0, 1):
            _, menu, rewards = _examples(np.arange(20) * sign)
            for mode in balance.MODES:
                np.testing.assert_array_equal(balance.indices(mode, menu, rewards, seed=1), np.arange(len(menu)))

    def test_replay_control_has_identical_multiplicity_histogram(self):
        delta = np.repeat([3.0, -0.5, 0], [100, 7, 10])
        _, menu, rewards = _examples(delta)
        picks = [balance.indices(mode, menu, rewards, seed=42) for mode in ("equal", "random")]
        a, b = [np.bincount(pick, minlength=len(delta)) for pick in picks]
        np.testing.assert_array_equal(np.sort(a), np.sort(b))
        self.assertTrue(np.all(a[delta == 0] == 1) and np.all(b[delta == 0] == 1))
        self.assertLessEqual(np.ptp(a[delta < 0]), 1)
        self.assertLessEqual(np.ptp(a[delta > 0]), 1)
        self.assertGreater(np.count_nonzero(a != b), 0)
        np.testing.assert_array_equal(picks[1], balance.indices("random", menu, rewards, seed=42))

    def test_keep_and_replay_exchange_the_same_ties_and_preserve_every_signed_row(self):
        for sign in (-1, 1):
            for ties in (0, 5, 25):
                delta = sign * np.repeat([2, -1, 0], [8, 4, ties])
                _, menu, rewards = _examples(delta)
                keep, replay = (balance.indices(mode, menu, rewards, seed=32) for mode in ("keep", "replay"))
                for rows in (keep, replay):
                    np.testing.assert_array_equal(rows[:12], np.arange(12))
                    self.assertEqual((delta[rows] == 0).sum(), max(0, ties - 12))
                np.testing.assert_array_equal(delta[keep] == 0, delta[replay] == 0)
                hist = [np.sort(np.bincount(k, minlength=len(delta))) for k in (keep, replay)]
                np.testing.assert_array_equal(*hist)
                self.assertEqual(abs(delta[keep].sum()), max(0, 12 - ties))

    def test_only_chosen_outcome_differences_can_change_membership(self):
        _, m, y = _examples([1, 0, -1, 1, 1, 1, -3, 4])
        first = balance.indices("equal", m, y, seed=238)
        m[:, 2, 0] = 1  # Unselected valid command.
        y[:, 2] = 1e4
        m[:, 3:, 1:] = np.nan
        y[:, 3:] = np.nan
        y = 16 * y + np.arange(len(m))[:, None]
        np.testing.assert_array_equal(first, balance.indices("equal", m, y, seed=238))
        order = np.random.default_rng(99).permutation(21)
        np.testing.assert_array_equal(first, balance.indices("equal", m[:, order], y[:, order], seed=238))

    def test_invalid_inputs(self):
        h, m, y = _examples([0])
        with self.assertRaises(ValueError):
            balance.indices("unknown", m, y, seed=32)
        with self.assertRaises(ValueError):
            balance.scores("unknown", {}, h, m)
        with self.assertRaises(ValueError):
            balance.indices("uniform", m, y[:, :-1], seed=32)
        with self.assertRaises(ValueError):
            balance.indices("equal", np.zeros_like(m), y, seed=32)
        with self.assertRaises(ValueError):
            balance.fit("balance-equal-relative", h[:0], m, y, seed=32)
        y[0, 1] = np.inf
        with self.assertRaises(ValueError):
            balance.indices("root", m, y, seed=32)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch training environment required")
    def test_wrappers_match_unchanged_optimizer_and_inference(self):
        import torch

        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        h, m, y = _examples([0, 2, 2, 4, 0, -1, 2, -2, 1, 2, 2])
        h[:, -4:, 0] = 1
        h[:, -4:, 1:] = np.random.default_rng(72).normal(size=(len(h), 4, 7))
        for kind, (module, case) in balance.BASES.items():
            idx = balance.indices("equal", m, y, seed=7)
            base = module.fit(case, h[idx], m[idx], y[idx], seed=7)
            name = "balance-equal-" + kind
            trained = balance.fit(name, h, m, y, seed=7)
            self.assertEqual(set(base), set(trained))
            for key, w in trained.items():
                np.testing.assert_array_equal(w, base[key])
            np.testing.assert_array_equal(module.scores(case, base, h, m), balance.scores(name, trained, h, m))
