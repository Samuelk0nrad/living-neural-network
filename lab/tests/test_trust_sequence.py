"""Temporal trust only sees completed outcomes and the proposed command forecasts."""

import importlib.util
import io
import unittest

import numpy as np

from lab.continual.trust import sequence as seq


def fixture():
    rng = np.random.default_rng(10834)
    history = rng.normal(size=(17, 16, 8))
    history[..., 0] = np.arange(16) >= 16 - np.arange(17)[:, None]
    menu = rng.normal(size=(17, 21, 5))
    menu[..., 0] = np.arange(21) < np.where(np.arange(17) % 2, 19, 21)[:, None]
    rows, mask, spread, *_ = seq._features(history, menu)
    weights = seq._initialize(331, rows, mask, spread)
    weights["output"][:] = rng.standard_normal(seq.HIDDEN)
    return history, menu, weights


class SequenceTests(unittest.TestCase):
    def test_exact_integral_with_middle_winner_duplicate_and_padding(self):
        # Command 2 wins between 1/4 and 3/4. The later duplicate cannot win.
        prior = np.array([[1.0, 0, 0.75, 0.75, 99]])
        live = np.array([[0, 1.0, 0.75, 0.75, 99]])
        y = np.array([[0, 1.0, 3.0, 100, 100]])
        valid = np.array([[True, True, True, True, False]])
        z = np.zeros(1)
        lo, hi, gap = seq._targets("sequence-value", prior, live, y, valid)
        np.testing.assert_array_equal(lo < hi, [[True, True, True, False, False]])
        np.testing.assert_allclose([lo[0, 2], hi[0, 2]], [-np.log(3), np.log(3)])
        self.assertAlmostEqual(seq._loss("sequence-value", z, (lo, hi, gap)), 1.25)
        targets = seq._targets("sequence-margin", prior, live, y, valid)
        np.testing.assert_array_equal(targets[1], [[3.0, -2.0, 0.0, 0.0]])
        self.assertAlmostEqual(seq._loss("sequence-margin", z, targets), 5 * np.log(4 / 3))

    def test_winner_intervals_match_the_direct_blend(self):
        rng = np.random.default_rng(234)
        prior, live = rng.normal(size=(2, 513, 21))
        valid = rng.random(size=prior.shape) > 0.25
        valid[:, 0] = True
        prior[0], live[0] = 0, 0
        lo, hi = seq._intervals(prior, live, valid)
        for z in np.linspace(-7, 7, 51):
            mask = (lo < z) & (z < hi)
            self.assertTrue((mask.sum(1) == 1).all())
            expected = np.where(valid, prior + np.exp(z) * live, -np.inf).argmax(1)
            np.testing.assert_array_equal(mask.argmax(1), expected)
            mass = seq._sigmoid(hi - z, np) - seq._sigmoid(lo - z, np)
            np.testing.assert_allclose(mass.sum(1), 1.0, rtol=0, atol=1e-14)

    def test_parallel_calculation_equals_stepwise_recurrence_including_cold_starts(self):
        history, menu, w = fixture()
        rows, valid, spread, *_ = seq._features(history, menu)
        state = mass = 0.0
        for t in range(16):
            x = np.arcsinh(rows[:, t] / w["row_scale"]) @ w["input"] + w["bias"]
            values, logits = np.split(x, 2, axis=1)
            rate = valid[:, t] / (1 + np.exp(-logits))
            state = (1 - rate) * state + rate * np.tanh(values)
            mass = (1 - rate) * mass + rate
        context = np.concatenate((state / (mass + 1e-12), np.arcsinh(spread / w["spread_scale"])), axis=1)
        z = np.tanh(context @ w["hidden"] + w["offset"]) @ w["output"] + w["intercept"]
        np.testing.assert_allclose(seq.weight("sequence-value", w, history, menu), 1 / (1 + np.exp(-z)), atol=1e-13)

    def test_no_batch_leakage_and_command_symmetry(self):
        history, menu, w = fixture()
        order = np.random.default_rng(22).permutation(21)
        for case in seq.CASES:
            batch = seq.scores(case, w, history, menu)
            single = np.concatenate([seq.scores(case, w, h[None], m[None]) for h, m in zip(history, menu)])
            np.testing.assert_array_equal(batch, single)
            np.testing.assert_allclose(batch[:, order], seq.scores(case, w, history, menu[:, order]), atol=1e-13)
            alpha = seq.weight(case, w, history, menu)
            self.assertTrue(((0 <= alpha) & (alpha <= 1)).all())
            reversed_weight = seq.weight(case, w, history[:, ::-1], menu)
            if case.endswith("-pool"):
                np.testing.assert_allclose(alpha, reversed_weight, atol=1e-13)
            else:
                self.assertGreater(np.abs(alpha - reversed_weight).max(), 0.01)

    def test_invalid_slots_and_common_offsets_do_not_affect_trust(self):
        h, m, w = fixture()
        expected = seq.weight("sequence-margin", w, h, m)
        h[..., 1:6] += 15
        m[..., 1:3] -= 2
        m[..., 3:] += 7
        h[h[..., 0] == 0, 1:] = np.nan
        m[m[..., 0] == 0, 1:] = np.nan
        np.testing.assert_allclose(expected, seq.weight("sequence-margin", w, h, m), atol=1e-13)
        with self.assertRaises(ValueError):
            seq.scores("sequence-value", w, h, np.zeros_like(m))
        with self.assertRaises(ValueError):
            seq.scores("sequence-value", w, h[:, :-1], m)
        with self.assertRaises(ValueError):
            seq.scores("missing", w, h, m)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training environment")
class SequenceTrainingTests(unittest.TestCase):
    def test_loss_matches_numerical_gradient_and_wrong_margin_stays_informative(self):
        import torch

        p = np.array([[1.0, 0]])
        q = p[:, ::-1]
        for case in seq.CASES:
            targets = seq._targets(case, p, q.copy(), p, p >= 0)
            tensors = [torch.tensor(a) for a in targets]
            z = torch.tensor([1.3, 25.0], dtype=torch.float64, requires_grad=True)
            seq._loss(case, z, tensors, xp=torch).backward()
            eps = 1e-5
            plus = seq._loss(case, np.array([1.3 + eps]), targets)
            minus = seq._loss(case, np.array([1.3 - eps]), targets)
            self.assertAlmostEqual(2 * z.grad[0].item(), (plus - minus) / (2 * eps), places=8)
            if case in seq.MARGINS:
                self.assertGreater(2 * z.grad[1].item(), 0.99)
            else:
                self.assertLess(2 * z.grad[1].item(), 1e-8)

    def test_learns_opposite_choices_from_the_same_set_in_different_orders(self):
        n = 2048
        h = np.zeros((n, 16, 8))
        h[:, -4:, 0] = 1
        h[::2, -4:, 1] = [-1, 1, -1, 1]
        h[1::2, -4:, 1] = [1, -1, 1, -1]
        m = np.zeros((n, 21, 5))
        m[:, :2, 0] = 1
        m[:, 0, 1:] = [1, 1, -1, -1]
        m[:, 1, 1:] = [-1, -1, 1, 1]
        y = np.zeros((n, 21))
        y[:, 0], y[:, 1] = -h[:, -1, 1], h[:, -1, 1]
        for case in seq.CASES:
            w = seq.fit(case, h, m, y, seed=214)
            checkpoint = io.BytesIO()
            np.savez(checkpoint, **w)
            checkpoint.seek(0)
            with np.load(checkpoint, allow_pickle=False) as archive:
                scores = seq.scores(case, dict(archive), h[:2], m[:2])
            if case.endswith("-pool"):
                np.testing.assert_allclose(scores[0], scores[1], atol=1e-12)
            else:
                np.testing.assert_array_equal(scores[:, :2].argmax(1), [1, 0])
