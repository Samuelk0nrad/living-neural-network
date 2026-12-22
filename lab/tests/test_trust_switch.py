"""Causality, matched choices and value versus win supervision in Round 10."""

import importlib.util
import io
import unittest

import numpy as np

from lab.continual.trust import switch


def samples(count=48):
    rng = np.random.default_rng(1284)
    h = rng.normal(size=(count, 16, 8))
    m = rng.normal(size=(count, 21, 5))
    h[:, :, 0] = np.arange(16) >= rng.integers(17, size=(count, 1))
    m[:, :, 0] = np.arange(21) < rng.integers(1, 22, size=(count, 1))
    return h, m, rng.normal(size=(count, 21))


def weights(h, m):
    n = switch._inputs("switch-value", h, m)[0].shape[1]
    rng = np.random.default_rng(238)
    w = switch._initial(rng, n)
    w["w3"][:] = rng.normal(size=w["w3"].shape)
    return dict(**w, mean=np.zeros(n), scale=np.ones(n), unit=np.ones(1))


class SwitchTests(unittest.TestCase):
    def test_padding_batch_independence_and_whole_score_vector(self):
        h, m, _ = samples()
        h[0, :, 0] = 0
        m[0, :, 1:] = -1
        m[1, 1:, 0] = 0
        w = weights(h, m)
        for case in switch.CASES:
            out = switch.scores(case, w, h, m)
            use = switch.uses_live(case, w, h, m)
            ends = m[:, :, 1:].reshape(len(h), 21, 2, 2).mean(-1)
            wanted = np.where(use[:, None], ends[:, :, 1], ends[:, :, 0])
            np.testing.assert_array_equal(out, np.where(m[:, :, 0], wanted, 0))
            single = [switch.scores(case, w, a[None], b[None]) for a, b in zip(h, m, strict=True)]
            np.testing.assert_array_equal(out, np.concatenate(single))
            hp, mp = h.copy(), m.copy()
            hp[hp[:, :, 0] == 0, 1:] = np.nan
            mp[mp[:, :, 0] == 0, 1:] = np.nan
            np.testing.assert_array_equal(out, switch.scores(case, w, hp, mp))

    def test_order_and_tie_conventions(self):
        h, m, rewards = samples()
        m[0, :, 0] = 1
        m[0, :, 1:3] = 0
        m[0, :, 3:] = -0.5
        m[0, 3:6, 3:] = 0.5
        w = weights(h, m)
        perm = np.random.default_rng(7).permutation(21)
        for case in switch.CASES:
            x, _, leaders = switch._inputs(case, h, m)
            np.testing.assert_allclose(switch._inputs(case, h, m[:, perm])[0], x, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(switch.scores(case, w, h, m[:, perm]), switch.scores(case, w, h, m)[:, perm])
            self.assertEqual(switch._difference(leaders, rewards)[0], rewards[0, 3] - rewards[0, 0])

    def test_history_ablation_retains_the_menu(self):
        h, m, _ = samples()
        w = weights(h, m)
        case = "switch-nohistory"
        a = switch._decision(case, w, h, m)
        b = switch._decision(case, w, h[::-1], m)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(a[0], switch._decision(case, w, h, m[::-1])[0]))
        self.assertFalse(np.array_equal(a[0], switch._decision("switch-value", w, h, m)[0]))

    def test_invalid_queries(self):
        h, m, _ = samples()
        for name, a, b in (
            ("switch-value", h[:1], m),
            ("switch-value", h, np.zeros_like(m)),
            ("switch-value", h[:, :-1], m),
            ("switch-win", h, m[..., :-1]),
            ("unknown", h, m),
        ):
            with self.assertRaises(ValueError):
                switch.scores(name, {}, a, b)

    def test_float_inputs_promote_before_command_averaging(self):
        h, m, _ = samples()
        w = weights(h, m)
        query = switch.scores("switch-value", w, h.astype("f"), m.astype("f"))
        self.assertEqual(query.dtype, np.float64)
        m[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            switch.scores("switch-value", w, h, m)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
class SwitchTrainingTests(unittest.TestCase):
    def test_matches_the_training_network_in_full_precision(self):
        import torch

        h, m, _ = samples()
        w = weights(h, m)
        x = switch._inputs("switch-value", h, m)[0]
        predicted = switch._forward(torch.as_tensor(x), {k: torch.as_tensor(a) for k, a in w.items()}, xp=torch)
        actual = switch._forward(x, w)
        np.testing.assert_allclose(predicted.numpy(), actual, atol=1e-12, rtol=0)

    @staticmethod
    def disagreements():
        h = np.zeros((1024, 16, 8))
        m = np.zeros((1024, 21, 5))
        m[:, :2, 0] = 1
        m[:, 0, 1:3] = 0.5
        m[:, 1, 3:] = 0.5
        return h, m, np.zeros((len(h), 21))

    def test_value_avoids_a_large_rare_loss_even_when_most_switches_win(self):
        h, m, y = self.disagreements()
        # With identical evidence, the correction wins 75% and loses in expectation.
        y[:, 1] = 0.05
        y[::4, 1] = -0.5
        for case in switch.CASES:
            w = switch.fit(case, h, m, y, seed=507)
            use = switch.uses_live(case, w, h, m)
            np.testing.assert_array_equal(use, np.full(len(h), case == "switch-win"))

    def test_history_distinguishes_opposite_cases_on_an_identical_menu(self):
        h, m, y = self.disagreements()
        h[:, :, 0] = 1
        h[::2, -1, 1] = 0.4
        h[1::2, -1, 1] = -0.4
        y[:, 1] = h[:, -1, 1]
        for case in switch.CASES:
            w = switch.fit(case, h, m, y, seed=203)
            use = switch.uses_live(case, w, h, m)
            if case == "switch-nohistory":
                self.assertEqual(np.count_nonzero(use == (y[:, 1] > 0)), len(h) // 2)
            else:
                np.testing.assert_array_equal(use, y[:, 1] > 0)

    def test_repeatable_fits_ignore_unselected_rewards_and_round_trip(self):
        h, m, y = samples(257)
        for case in switch.CASES:
            selected = switch._inputs(case, h, m)[2].argmax(1)
            trimmed = np.full_like(y, np.nan)
            i = np.arange(len(y))[:, None]
            trimmed[i, selected] = y[i, selected]
            w = switch.fit(case, h, m, y, seed=71)
            repeated = switch.fit(case, h, m, trimmed, seed=71)
            for name in w:
                np.testing.assert_array_equal(w[name], repeated[name])
            file = io.BytesIO()
            np.savez(file, **w)
            file.seek(0)
            with np.load(file, allow_pickle=False) as archive:
                np.testing.assert_array_equal(switch.scores(case, w, h, m), switch.scores(case, archive, h, m))

    def test_all_ties_and_rejected_labels(self):
        h, m, y = samples(7)
        for case in switch.CASES:
            w = switch.fit(case, h, m, np.zeros_like(y), seed=72)
            self.assertFalse(switch.uses_live(case, w, h, m).any())
            for bad in (y[:, :-1], np.full_like(y, np.nan)):
                with self.assertRaises(ValueError):
                    switch.fit(case, h, m, bad, seed=72)
