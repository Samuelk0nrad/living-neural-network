"""CPU checks for count scaling of the learned prior with the original normalized ridge fit."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.attention import motion, scale


def example(sensors, motors):
    """Empty, padded and full prefixes, with one recorded reward per valid transition."""
    rng = np.random.default_rng([53, sensors, motors])
    packed = rng.normal(0, 0.3, (4, 9, motors + 2 * sensors + 2))
    valid = np.arange(8) >= np.array([8, 6, 1, 0])[:, None]
    packed[:, :-1] *= valid[..., None]
    packed[:, :-1, -1] = valid
    packed[:, -1, :motors] = 0
    packed[:, -1, motors + sensors :] = 0
    actions = rng.uniform(-1, 1, (4, 2, motors))
    target = rng.normal(0, 0.01, (4, 2, 2, sensors + 1))
    target[..., -1] = rng.uniform(-1, 1, target.shape[:-1])
    return packed, actions, target


def copies(batch, k):
    packed, actions, target = batch
    m, s = actions.shape[-1], target.shape[-1] - 1
    movement = np.repeat(packed[..., m : m + s], k, axis=-1)
    readings = np.repeat(packed[..., m + s : -2], k, axis=-1)
    x = np.concatenate((packed[..., :m], movement, readings, packed[..., -2:]), axis=-1)
    y = np.concatenate((np.repeat(target[..., :-1], k, axis=-1), target[..., -1:]), axis=-1)
    return x, actions, y


def model(mode, pooling="sqrt"):
    net = motion.model(53, mode)
    net.importance[-1][:] = np.linspace(-0.2, 0.4, 24)
    net.readout[-1][:] = 0.28
    if pooling in ("scalar", "features"):
        net.weights.insert(-7, np.full(1 if pooling == "scalar" else 24, 0.65))
    return net


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
class PowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated

        cls.a, cls.t = accelerated, torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.eye = torch.eye(8, dtype=torch.float64)

    def evaluate(self, net, data, mode, exponent=None):
        w = self.a.parameters(net, "cpu", self.t.float64)
        batch = self.a.tensors(data, "cpu", self.t.float64)
        loss, motion, reward = self.a.objective(w, batch, mode, self.eye, details=True, exponent=exponent)
        return (loss, motion, reward), self.t.autograd.grad(loss, w)

    def test_half_matches_original_and_mean_repeats_scores_and_gradients(self):
        for mode in scale.MODES:
            net = model(mode)
            for s, m in ((1, 1), (2, 2), (6, 2), (38, 4)):
                with self.subTest(mode=mode, sensors=s):
                    data = example(s, m)
                    ordinary, g = self.evaluate(net, data, mode)
                    half, h = self.evaluate(net, data, mode, self.t.tensor(0.5, dtype=self.t.float64))
                    self.t.testing.assert_close((*ordinary, *g), (*half, *h), atol=1e-11, rtol=1e-11)
                    exponent = self.t.ones(1, dtype=self.t.float64)
                    mean, a = self.evaluate(net, data, mode, exponent)
                    repeated, b = self.evaluate(net, copies(data, 3), mode, exponent)
                    self.t.testing.assert_close(ordinary[1], mean[1], rtol=0, atol=0)
                    self.t.testing.assert_close(mean[1].repeat_interleave(3, dim=-1), repeated[1])
                    self.t.testing.assert_close(
                        (mean[0], mean[2], *a), (repeated[0], repeated[2], *b), atol=1e-10, rtol=1e-10
                    )
                    if s > 1:
                        self.assertGreater((ordinary[2] - mean[2]).abs().max().item(), 1e-6)

    def test_prior_only_relative_to_unpadded_numpy_fit(self):
        net = model("signed")
        weights = self.a.parameters(net, "cpu", self.t.float64)
        packed, _, _ = example(6, 2)
        past, memory = packed[:, :-1, :8], packed[:, :-1, 8:]
        query = np.random.default_rng(42).normal(size=(4, 3, 6))
        powers = np.linspace(0.2, 1.1, 24)
        # Poison only the invalid absolute outcomes. Movement histories use zero padding.
        memory[memory[..., -1] == 0, :-1] = 40
        score = self.a.scores(
            *self.a.tensors((memory, past, query), "cpu", self.t.float64),
            weights,
            self.eye,
            0.01,
            exponent=self.t.tensor(powers),
        )
        expected = []
        slope, bias, out, intercept = net.readout
        for trace, history, tests in zip(past, memory, query, strict=True):
            measured = history[history[:, -1] > 0]
            x = np.concatenate((measured[:, :-2], tests))
            features = np.tanh(x[..., None] * slope + bias) * net._gain(trace, 6)[0]
            prior = np.tanh((features.sum(axis=1) / 6**powers) @ out + intercept)
            z = np.column_stack((features.reshape(len(x), -1) / np.sqrt(6 * 24), np.ones(len(x))))
            n = len(measured)
            # Direct primal ridge on valid rows, independent of the batched dual implementation.
            correction = np.linalg.solve(
                z[:n].T @ z[:n] + 0.01 * np.eye(z.shape[1]), z[:n].T @ (measured[:, -2] - prior[:n])
            )
            expected.append(prior[n:] + z[n:] @ correction)
        np.testing.assert_allclose(score.detach().numpy(), expected, rtol=1e-11, atol=1e-11)

    def test_scalar_and_feature_derivatives_through_both_steps_and_ridge(self):
        for mode, size in (("original", 1), ("attention", 24), ("signed", 24)):
            w = self.a.parameters(model(mode), "cpu", self.t.float64)
            batch = self.a.tensors(example(4, 3), "cpu", self.t.float64)
            powers = self.t.linspace(0.3, 0.9, size, dtype=self.t.float64, requires_grad=True)

            def loss(p, weights=w, data=batch, kind=mode):
                return self.a.objective(weights, data, kind, self.eye, exponent=p)

            (analytic,) = self.t.autograd.grad(loss(powers), powers)
            self.assertGreater(analytic.abs().max().item(), 1e-6)
            with self.t.no_grad():
                step = self.t.eye(size, dtype=self.t.float64) * 1e-5
                numeric = self.t.stack([(loss(powers + h) - loss(powers - h)) / 2e-5 for h in step])
            self.t.testing.assert_close(analytic, numeric, atol=1e-8, rtol=1e-5)
            one = self.a.tensors(example(1, 1), "cpu", self.t.float64)
            derivative = self.t.autograd.grad(loss(powers, data=one), powers)[0]
            self.assertTrue(self.t.equal(derivative, self.t.zeros_like(derivative)))

    def test_adam_replay_and_reset(self):
        data = [example(4, 3), example(1, 1), example(6, 2)]
        order = [(j, np.arange(4)) for j in range(len(data))]
        for mode in scale.MODES:
            for rule in ("sqrt", "mean", "scalar", "features"):
                with self.subTest(mode=mode, pooling=rule):
                    net = model(mode, rule)
                    trainer = self.a.Trainer(net, "cpu", self.t.float64, pooling=rule)
                    trainer.prepare(data, order, capture=False)
                    initial = trainer.weights()
                    p = {"sqrt": None, "mean": self.t.ones((), dtype=self.t.float64)}.get(rule, initial[-8])
                    value = self.a.objective(initial, trainer.data[0], mode, self.eye, exponent=p)
                    trace = trainer.train()
                    self.assertAlmostEqual(trace[0], value.item(), places=13)
                    if rule in ("scalar", "features"):
                        self.assertGreater(np.max(np.abs(net.weights[-8] - 0.65)), 1e-6)
                        with self.assertRaises(ValueError):
                            trainer.reset(model(mode))
                    replay = model(mode, rule)
                    trainer.reset(replay)
                    np.testing.assert_array_equal(trace, trainer.train())
                    for before, after in zip(net.weights, replay.weights, strict=True):
                        np.testing.assert_array_equal(before, after)

    def test_float32_preparation_discards_warmup_updates(self):
        data = [example(4, 3), example(6, 2)]
        order = [(j, np.arange(4)) for j in range(len(data))]

        def warmup(trainer):
            # Exercise the same optimizer steps as capture, with ordinary CPU execution.
            for layout in range(len(data)):
                trainer.cursor.zero_()
                trainer.step(layout)
            self.assertGreater((trainer.weights()[-8] - 0.65).abs().max().item(), 1e-6)

        for rule in ("scalar", "features"):
            warm = self.a.Trainer(model("signed", rule), "cpu", pooling=rule)
            cold = self.a.Trainer(model("signed", rule), "cpu", pooling=rule)
            cold.prepare(data, order, capture=False)
            with patch.object(warm, "_capture", lambda t=warm: warmup(t)):
                warm.prepare(data, order)
            for field in ("vector", "cursor", "trace", "mean", "square"):
                self.assertTrue(self.t.equal(getattr(warm, field), getattr(cold, field)))
            np.testing.assert_array_equal(warm.train(), cold.train())
            self.assertTrue(self.t.equal(warm.vector, cold.vector))

    def test_invalid_exponent_layouts(self):
        for rule, stored in (("unknown", "sqrt"), ("features", "scalar"), ("scalar", "sqrt"), ("mean", "features")):
            with self.assertRaises(ValueError):
                self.a.Trainer(model("original", stored), "cpu", pooling=rule)
        for shape in ((2,), (1, 24), (24, 1)):
            with self.assertRaises(ValueError):
                self.evaluate(model("original"), example(6, 2), "original", self.t.ones(shape))
