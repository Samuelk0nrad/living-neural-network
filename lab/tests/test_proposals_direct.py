"""No simulator cache is needed to exercise the history-only proposal rule."""

import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.proposals import direct, direct_study


def example(n=8, motors=2, seed=11101):
    rng = np.random.default_rng([seed, motors])
    history = rng.uniform(-0.2, 0.2, (n, 16, 8))
    history[..., 0] = 1
    history[0] = 0
    history[1, :-1] = 0
    commands = rng.uniform(-1, 1, (n, 16, motors)) * history[..., :1]
    actions = rng.uniform(-1, 1, (n, 65, motors))
    # A reversible sign in feedback tells us whether to repeat or oppose the most recent action.
    history[:, -1, 1] = rng.choice([-1.0, 1.0], n) * history[:, -1, 0]
    target = history[:, -1:, 1:2] * commands[:, -1:]
    returns = -np.square(actions - target).mean(-1)
    return {"history": history, "commands": commands, "actions": actions, "returns": returns}


def inputs(batch):
    return batch["history"], batch["commands"], batch["actions"][:, :10]


def weights():
    return dict(**direct._init(601), mean=np.zeros((1, 128)), scale=np.ones((1, 128)))


class ContinuousCommands(unittest.TestCase):
    def test_schedule_matches_every_layout_and_random_stream(self):
        sizes, widths = [512, 768, 17], [1, 2, 3]
        left, right = (direct.batches(31, sizes, widths) for _ in range(2))
        for _ in range(direct.EPOCHS):
            seen = [[] for _ in sizes]
            for _ in range(6):
                group, rows, noise = next(left)
                k, index, z = next(right)
                self.assertEqual(group, k)
                np.testing.assert_array_equal(index, rows)
                np.testing.assert_array_equal(z, noise)
                self.assertEqual(noise.shape, (len(rows), direct.SAMPLES, widths[group]))
                self.assertTrue((abs(noise) <= 1).all())
                seen[group].extend(rows.tolist())
            self.assertEqual([sorted(x) for x in seen], [list(range(n)) for n in sizes])
        self.assertIsNone(next(left, None))

    def test_static_drops_both_conditioning_inputs(self):
        h, u, noise = inputs(example())
        w = weights()
        for case in ("direct-static", "direct-select"):
            x = direct.propose(case, w, h, u, noise)
            y = direct.propose(case, w, np.zeros_like(h), np.zeros_like(u), noise)
            self.assertEqual(np.array_equal(x, y), case == "direct-static")

    def test_reassignment_controls_preserve_pair_position(self):
        h, u, noise = inputs(example(n=32))
        w = weights()
        actual = np.mean(
            [direct_study.alternatives(k, w, h, u, noise) for k in ("direct-select", *direct_study.SHIFTS)], axis=0
        )
        expected = []
        for i in range(len(h)):
            rows = slice(i % 2, None, 2)
            repeated = np.repeat(noise[i : i + 1], len(h) // 2, axis=0)
            expected.append(direct.propose("direct-select", w, h[rows], u[rows], repeated).mean(0))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)

    def test_pilot_rejects_incomplete_assignments_and_inconsistent_means(self):
        source = direct_study.ARCHIVE.read_text()
        docs = direct_study.validate(json.loads(source))
        del docs[0]["dev"][direct_study.SHIFTS[-1]]
        with self.assertRaisesRegex(ValueError, "Missing pilot evaluations"):
            direct_study.validate(docs)
        docs = json.loads(source)
        docs[-1]["assignments"][7] += 0.0001
        with self.assertRaisesRegex(ValueError, "Reassigned mean"):
            direct_study.validate(docs)
        docs = json.loads(source)
        docs[1]["groups"]["2"]["direct-select"]["best"] += 0.0001
        with self.assertRaisesRegex(ValueError, "allocation across motor counts"):
            direct_study.validate(docs)

    def test_batch_and_proposal_order_are_irrelevant(self):
        h, u, noise = inputs(example())
        w = weights()
        for case in direct.CASES:
            reference = direct.propose(case, w, h, u, noise)
            single = np.concatenate(
                [direct.propose(case, w, a[None], b[None], c[None]) for a, b, c in zip(h, u, noise, strict=True)]
            )
            np.testing.assert_array_equal(single, reference)
            np.testing.assert_array_equal(direct.propose(case, w, h, u, noise[:, ::-1]), reference[:, ::-1])

    def test_equivariance_at_unseen_motor_counts(self):
        rng = np.random.default_rng(2160)
        for motors, count in ((1, 10), (2, 12), (4, 18), (8, 20), (17, 7)):
            h, u, _ = inputs(example(motors=motors))
            noise = rng.uniform(-1, 1, (len(h), count, motors))
            permutation = rng.permutation(motors)
            signs = rng.choice([-1, 1], motors)
            reference = direct.propose("direct-cover", weights(), h, u, noise)
            changed = direct.propose(
                "direct-cover", weights(), h, u[..., permutation] * signs, noise[..., permutation] * signs
            )
            self.assertEqual(changed.shape, noise.shape)
            self.assertTrue((abs(changed) <= 1).all())
            np.testing.assert_allclose(changed, reference[..., permutation] * signs, atol=1e-14, rtol=0)

    def test_padding_and_cold_start(self):
        h, u, noise = inputs(example())
        w = weights()
        expected = direct.propose("direct-cover", w, h, u, noise)
        u[h[..., 0] == 0] = np.nan
        h[..., 1:][h[..., 0] == 0] = np.nan
        actual = direct.propose("direct-cover", w, h, u, noise)
        np.testing.assert_array_equal(actual, expected)
        self.assertGreater(np.ptp(actual[0]), 0.1)
        np.testing.assert_allclose(direct.propose("direct-cover", w, h, u, -noise)[0], -expected[0])

    def test_reject_invalid_actions_and_evidence(self):
        h, u, noise = inputs(example())
        with self.assertRaises(ValueError):
            direct.propose("unknown", weights(), h, u, noise)
        for x in (noise[:, :, :1], noise[:, :0], noise * np.nan, noise * 2):
            with self.assertRaises(ValueError):
                direct.propose("direct-cover", weights(), h, u, x)
        with self.assertRaises(ValueError):
            direct.propose("direct-cover", weights(), h, u[:, :-1], noise)
        h[-1, -1, 0] = 1.5
        with self.assertRaises(ValueError):
            direct.propose("direct-cover", weights(), h, u, noise)
        for key in ("actions", "returns"):
            row = example()
            row[key] = row[key][:, :-1]
            with self.assertRaises(ValueError):
                direct._training_block(row)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch environment")
class DirectTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_deployment_math_matches_training(self):
        h, u, noise = inputs(example(motors=5))
        w = weights()
        actual = direct.propose("direct-cover", w, h, u, noise)
        state, past = direct._inputs(h, u)
        t = self.torch.tensor
        result = direct._generate({k: t(v) for k, v in w.items()}, t(state), t(past), t(noise), self.torch)
        np.testing.assert_allclose(actual, result.numpy(), rtol=0, atol=1e-14)

    def test_explicit_objectives_and_held_action_permutations(self):
        b = example()
        y, a = b["returns"], b["actions"]
        q = a[:, :10]
        target = a[np.arange(len(y)), y.argmax(1)]
        dist = ((q - target[:, None]) ** 2).mean(-1)
        kernel = np.exp(-((q[:, :, None] - a[:, None]) ** 2).mean(-1) / (3 / a.shape[1]))
        surface = (kernel * (y - y.mean(1, keepdims=True))[:, None]).sum(2) / kernel.sum(2)
        expected = {
            "direct-imitate": dist.mean(),
            "direct-cover": dist.min(1).mean(),
            "direct-value": -surface.max(1).mean(),
        }
        t = self.torch.tensor
        for case, loss in expected.items():
            estimated = direct._loss(self.torch, case, t(q), t(a[:, ::-1].copy()), t(y[:, ::-1].copy()))
            self.assertAlmostEqual(float(estimated), loss, places=14)

    def test_training_is_repeatable_and_sensitive_to_labels(self):
        blocks = [example(n=32, motors=m) for m in (1, 2, 3)]
        with patch.object(direct, "EPOCHS", 2):
            first = direct.fit("direct-cover", blocks, seed=3)
            second = direct.fit("direct-cover", blocks, seed=3)
            changed = direct.fit("direct-cover", [{**b, "returns": -b["returns"]} for b in blocks], seed=3)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertFalse(np.array_equal(first["direction"], changed["direction"]))
        out = direct.propose("direct-cover", first, *inputs(example(motors=6)))
        self.assertTrue((abs(out) <= 1).all())

    def test_interpolated_selection_uses_all_nine_retained_actions(self):
        b = example()
        t = self.torch.tensor
        y, a = b["returns"], b["actions"]
        q = a[:, -10:]
        score = np.random.default_rng(108).normal(size=y.shape)
        # Explicit loop keeps the probe prefix separate from the reconstructed options.
        check = []
        for proposals, options, values, rank in zip(q, a, y, score, strict=True):
            mix = list(rank[:9])
            gain = list(values[:9])
            for p in proposals:
                weights = np.exp(-((p - options) ** 2).mean(-1) / (3 / len(rank)))
                weights /= weights.sum()
                gain.append(weights @ values)
                mix.append(weights @ rank)
            probs = np.exp(4 * np.array(mix) / np.mean(rank**2) ** 0.5)
            check.append(values.mean() - probs @ gain / probs.sum())
        for case in direct.SELECTION:
            loss = direct._loss(self.torch, case, t(q), t(a), t(y), t(score))
            self.assertAlmostEqual(float(loss), float(np.mean(check)), places=14)
            with self.assertRaises(ValueError):
                direct._loss(self.torch, case, t(q), t(a), t(y))
