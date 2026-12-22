"""Round 10 command scoring. No simulator files or trained checkpoints are required."""

import importlib.util
import io
import unittest

import numpy as np

from lab.continual.trust import relative


def _examples(n, seed=111):
    rng = np.random.default_rng(seed)
    history = rng.normal(0, 0.1, size=(n, 16, 8))
    menu = rng.normal(0, 0.12, size=(n, 21, 5))
    history[..., 0] = 1
    history[:, :, 6:] = np.abs(history[:, :, 6:])
    menu[..., 0] = 1
    menu[::2, -2:, :] = 0
    # Either the prior or corrected scores win. Their one-step errors
    # distinguish the situation, including at the most recent step.
    use_live = rng.binomial(1, 0.5, (n, 1))
    history[..., 2] += use_live
    history[..., 3] -= 1 - use_live
    y = np.where(use_live, menu[..., 3:5].mean(2), menu[..., 1:3].mean(2))
    return history, menu, y


def _weights(history, menu):
    context = relative._inputs(history, menu)[0]
    return {
        **relative._init(999, context.shape[1]),
        "residual": np.linspace(-1, 1, relative.WIDTH)[:, None],
        "mean": np.zeros(context.shape[1]),
        "scale": np.ones(context.shape[1]),
    }


class RelativeScores(unittest.TestCase):
    def test_batch_and_order_do_not_matter(self):
        h, m, _ = _examples(9)
        h[0] = 0  # Cold start.
        h[1, :-1] = 0
        h.setflags(write=False)
        m.setflags(write=False)
        w = _weights(h, m)
        order = np.random.default_rng(42).permutation(21)
        for case in relative.CASES:
            p = relative.scores(case, w, h, m)
            self.assertTrue(np.isfinite(p).all())
            single = np.vstack([relative.scores(case, w, x[None], y[None]) for x, y in zip(h, m, strict=True)])
            np.testing.assert_array_equal(single, p)
            np.testing.assert_allclose(relative.scores(case, w, h, m[:, order]), p[:, order], atol=1e-14)
            fraction = relative.fractions(case, w, h, m)
            self.assertEqual(fraction.shape, m.shape[:2])
            self.assertTrue(((0 <= fraction) & (fraction <= 1)).all())
            if case in ("relative-shared", "relative-regret-shared"):
                self.assertEqual(np.ptp(fraction, axis=1).max(), 0)
            else:
                self.assertGreater(np.ptp(fraction, axis=1).max(), 0)

    def test_offsets_and_padding_cannot_choose_the_winner(self):
        h, m, _ = _examples(16)
        h[:, :8, :] = 0
        w = _weights(h, m)
        padded = h.copy()
        padded[:, :8, 1:] = np.nan
        shifted = m.copy()
        shifted[..., 1:] += [1.25, -0.5, 0.1, 0.75]
        shifted[::2, -2:, 1:] = np.nan
        for case in relative.CASES:
            scores = relative.scores(case, w, h, m)
            np.testing.assert_allclose(scores, relative.scores(case, w, padded, shifted), atol=1e-14)
        with self.assertRaises(ValueError):
            relative.scores("relative-regret", w, h, np.zeros_like(m))
        with self.assertRaises(ValueError):
            relative.scores("unknown", w, h, m)

    def test_a_command_can_win_outside_every_common_blend(self):
        # A beats B and C for every scalar blend. A command-dependent
        # weight can select B instead, using only the two forecast pairs.
        h, m, _ = _examples(1)
        m.fill(0)
        m[0, :3] = [[1, 1, 1, 0.4, 0.4], [1, 0.9, 0.9, 0.3, 0.3], [1, 0, 0, 0, 0]]
        w = _weights(h, m)
        for key in ("context", "command", "readout"):
            w[key].fill(0)
        w["command"][2, 0] = 20
        w["offset"][0] = -13
        w["readout"][0, 0] = 10
        for case in ("relative-shared", "relative-regret-shared"):
            self.assertEqual(relative.scores(case, w, h, m)[0, :3].argmax(), 0)
        for case in ("relative-action", "relative-regret"):
            self.assertEqual(relative.scores(case, w, h, m)[0, :3].argmax(), 1)

    def test_matched_residuals_start_equal_and_obey_their_bounds(self):
        h, m, _ = _examples(9)
        m[0, :, 3:5] = m[0, :, 1:3]  # No disagreement anywhere in the first menu.
        w = _weights(h, m)
        _, _, prior, live, valid = relative._inputs(h, m)
        difference = live - prior
        rms = np.sqrt((difference**2).sum(1) / valid.sum(1))[:, None]
        for case in relative.ADDITIVE:
            empty = {**w, "residual": np.zeros_like(w["residual"])}
            np.testing.assert_array_equal(
                relative.scores(case, empty, h, m), relative.scores("relative-regret", w, h, m)
            )
            a, term = relative.components(case, w, h, m)
            bound = rms if case == "relative-residual" else np.abs(difference)
            self.assertTrue((np.abs(term) <= bound).all())
            self.assertFalse(term[0].any())
            self.assertTrue(term[1:].any())
            np.testing.assert_array_equal(relative.scores(case, w, h, m), prior + a * difference + term)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch training environment required")
class RelativeTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous)

    def test_pair_objectives_match_explicit_comparisons(self):
        h, m, y = _examples(6)
        m[0, 1:] = 0
        m[1, 2:] = 0
        y[2] = 0  # All outcomes tied.
        y[:, -1] += 5  # Ignored for padded actions.
        w = _weights(h, m)
        context, local, prior, live, valid = relative._inputs(h, m)
        tensor = self.torch.tensor
        for case in relative.CASES:
            fraction, term = relative._parts(
                case,
                {k: tensor(v) for k, v in w.items()},
                tensor(context),
                tensor(local),
                tensor(prior),
                tensor(live),
                tensor(valid),
                self.torch,
            )
            z = tensor(prior) + fraction * tensor(live - prior) + term
            predicted = relative.scores(case, w, h, m)
            np.testing.assert_allclose(z.numpy(), predicted, atol=1e-14)
            loss = relative._loss(self.torch, case, z, tensor(y), tensor(prior), tensor(live), tensor(valid))
            expected = []
            for idx, n in enumerate(valid.sum(1).astype(int)):
                a, b = np.triu_indices(n, k=1)
                dp = predicted[idx, a] - predicted[idx, b]
                dy = y[idx, a] - y[idx, b]
                if case not in ("relative-action", "relative-shared"):
                    scale = np.sqrt(np.mean([prior[idx, :n] ** 2, live[idx, :n] ** 2]))
                    costs = np.abs(dy) * np.logaddexp(0, -np.sign(dy) * dp / max(scale, relative.EPS))
                else:
                    costs = (dp - dy) ** 2
                expected.append(costs.mean() if len(a) else 0)
            self.assertAlmostEqual(loss.item(), np.mean(expected), places=13)

    def test_learning_uses_observations_and_reproduces_from_numeric_weights(self):
        history, menu, rewards = _examples(1024)
        h, m, y = _examples(512, 333)
        for case in relative.CASES:
            w = relative.fit(case, history, menu, rewards, seed=121)
            with io.BytesIO() as raw:
                np.savez(raw, **w)
                raw.seek(0)
                with np.load(raw, allow_pickle=False) as archive:
                    restored = relative.scores(case, archive, h, m)
            scores = relative.scores(case, w, h, m)
            np.testing.assert_array_equal(scores, restored)
            use = m[..., 0] == 1
            picks = np.where(use, scores, -np.inf).argmax(1)
            best = np.where(use, y, -np.inf).max(1)
            cost = best - y[np.arange(len(y)), picks]
            self.assertLess(cost.mean(), 0.012, case)
            expected = 817 if case in relative.ADDITIVE else 801
            self.assertEqual(sum(v.size for k, v in w.items() if k not in ("mean", "scale")), expected)

    def test_deterministic_training_ignores_invalid_labels(self):
        h, m, y = _examples(73)
        before = relative.fit("relative-regret", h, m, y, seed=982)
        y[m[..., 0] == 0] = np.nan
        after = relative.fit("relative-regret", h, m, y, seed=982)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            relative.fit("relative-action", h, m, y, seed=982)
