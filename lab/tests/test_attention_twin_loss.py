"""CPU-only checks of the two reward streams, shared solve and full two-step derivatives."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.attention import motion
from lab.continual.data import SHAPES


def examples(sensors, motors):
    """Fabricate zero to eight valid past rows and a mixture of identical and distinct twins."""
    rng = np.random.default_rng([144, sensors, motors])
    n = 9
    packed = rng.uniform(-0.7, 0.7, (n, 9, motors + 2 * sensors + 2))
    valid = np.arange(8)[None, :] >= 8 - np.arange(n)[:, None]
    packed[:, :-1, -1] = valid
    packed[:, :-1] *= valid[..., None]
    packed[:, -1, :motors] = 0
    packed[:, -1, motors + sensors :] = 0
    actions = rng.uniform(-1, 1, (n, 2, motors))
    actions[:, 1] = 0
    target = rng.uniform(-0.08, 0.08, (n, 2, 2, sensors + 1))
    target[..., -1] *= 5
    original = np.column_stack((packed[:, :-1, -2], target[..., -1].reshape(n, 4)))
    alternative = rng.uniform(-0.6, 0.6, original.shape)
    alternative[:, :8] *= valid
    alternative[1, 8:] = original[1, 8:]  # Only history changes.
    alternative[2, :8] = original[2, :8]  # Only labels at the fork change.
    alternative[3::4] = original[3::4]
    return packed, actions, target, alternative


def swap(batch):
    packed, actions, target, alternative = batch
    second, other = packed.clone(), target.clone()
    second[:, :-1, -2] = alternative[:, :8]
    other[..., -1] = alternative[:, 8:].reshape(-1, 2, 2)
    original = alternative.clone()
    original[:, :8] = packed[:, :-1, -2]
    original[:, 8:] = target[..., -1].reshape(-1, 4)
    return second, actions, other, original


@unittest.skipUnless(importlib.util.find_spec("torch"), "the optional accelerated training environment is required")
class TwinLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated, twin_loss

        cls.torch, cls.base, cls.twin = torch, accelerated, twin_loss
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def inputs(self, mode="signed", layout=2, dtype=None):
        dtype = dtype or self.torch.float64
        w = self.base.parameters(motion.model(340, mode), "cpu", dtype)
        batch = self.base.tensors(examples(*SHAPES[layout]), "cpu", dtype)
        return w, batch, mode, self.torch.eye(8, dtype=dtype)

    def separate_fits(self, weights, batch, mode, eye, *, variant, strength, penalty):
        """Independent single-label paths. For contrast, expand the square to a cross product."""
        losses, gaps = [], []
        second = swap(batch)
        for data in (batch, second):
            loss, _, prediction = self.base.objective(
                weights, data[:3], mode, eye, strength=strength, penalty=penalty, details=True
            )
            losses.append(loss)
            error = prediction.reshape(-1, 2, 2) - data[2][..., -1]
            gaps.append((error[:, 0].mean(1) - error[:, 1].mean(1)) / 2)
        expected = (losses[0] + losses[1]) / 2
        if variant == "contrast":
            changed = (batch[3] != second[3]).any(1)
            expected -= strength * (changed * gaps[0] * gaps[1]).mean() / 4
        return expected

    def assert_gradients(self, actual, expected, weights, tol):
        self.torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        got = self.torch.autograd.grad(actual, weights)
        wanted = self.torch.autograd.grad(expected, weights)
        for a, b in zip(got, wanted, strict=True):
            self.torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def test_loss_and_all_gradients_equal_separate_fits(self):
        for mode in ("original", "attention", "signed"):
            for layout in range(len(SHAPES)):
                inputs = self.inputs(mode, layout)
                for variant in ("labels", "contrast"):
                    with self.subTest(mode=mode, layout=layout, variant=variant):
                        options = {"variant": variant, "penalty": 0.013, "strength": 19.0}
                        actual = self.twin.objective(*inputs, **options)
                        expected = self.separate_fits(*inputs, **options)
                        self.assert_gradients(actual, expected, inputs[0], 2e-11)

    def test_default_single_precision_uses_one_system_and_two_forecasts(self):
        w, batch, mode, eye = self.inputs(dtype=self.torch.float32)
        with (
            patch.object(self.base, "predict", wraps=self.base.predict) as predict,
            patch.object(self.torch.linalg, "solve_ex", wraps=self.torch.linalg.solve_ex) as solve,
        ):
            actual = self.twin.objective(w, batch, mode, eye)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(tuple(solve.call_args.args[1].shape), (9, 8, 2))
        expected = self.separate_fits(w, batch, mode, eye, variant="labels", strength=60, penalty=0.01)
        self.assert_gradients(actual, expected, w, 3e-5)

    def test_exchanging_twins_and_duplicate_labels(self):
        w, batch, mode, eye = self.inputs()
        swapped = swap(batch)
        same = (*batch[:3], swapped[3])
        for variant in ("labels", "contrast"):
            loss = self.twin.objective(w, batch, mode, eye, variant=variant)
            reverse = self.twin.objective(w, swapped, mode, eye, variant=variant)
            self.assert_gradients(loss, reverse, w, 2e-11)
            duplicate = self.twin.objective(w, same, mode, eye, variant=variant)
            single = self.base.objective(w, batch[:3], mode, eye)
            self.assert_gradients(duplicate, single, w, 2e-11)

    def test_difference_alone_cancels_the_prior_and_cannot_see_branch_labels(self):
        w, batch, mode, eye = self.inputs()
        history, past, readings, _, _ = self.base.forecast_pair(w, *batch[:3], mode)
        rewards = self.torch.stack((history[..., -2], batch[3][:, :8]), dim=-1)
        predicted = self.base.score_streams(history, past, readings, w, eye, 0.01, rewards)
        # Empty and matching histories give identical scores, even when branch labels differ.
        self.torch.testing.assert_close(predicted[[0, 2], :, 0], predicted[[0, 2], :, 1])
        advantage = predicted[:, :2].mean(1) - predicted[:, 2:].mean(1)
        contrast = (advantage[:, 0] - advantage[:, 1]).square().mean()
        slope, out, intercept = self.torch.autograd.grad(contrast, [w[-7], w[-5], w[-4]])
        self.assertGreater(float(slope.norm()), 1e-9)
        for grad in (out, intercept):
            self.torch.testing.assert_close(grad, self.torch.zeros_like(grad), rtol=0, atol=1e-13)

    def test_central_difference_in_every_parameter_group(self):
        w, batch, mode, eye = self.inputs()
        rng = np.random.default_rng(1284)
        step = 1e-5
        for variant in ("labels", "contrast"):

            def loss(weights, variant=variant):
                return self.twin.objective(weights, batch, mode, eye, variant=variant)

            gradients = self.torch.autograd.grad(loss(w), w)
            with self.torch.no_grad():
                for j, (param, grad) in enumerate(zip(w, gradients, strict=True)):
                    direction = self.torch.tensor(rng.normal(size=tuple(param.shape)), dtype=param.dtype)
                    direction /= direction.norm()
                    plus, minus = w.copy(), w.copy()
                    plus[j], minus[j] = param + step * direction, param - step * direction
                    numeric = (loss(plus) - loss(minus)) / (2 * step)
                    self.torch.testing.assert_close((grad * direction).sum(), numeric, atol=3e-8, rtol=3e-6)

    def test_invalid_input(self):
        w, batch, mode, eye = self.inputs()
        for bad in (batch[:3], (*batch[:3], batch[3][:, :-1]), (batch[0], batch[1][:, :1], *batch[2:])):
            with self.assertRaises(ValueError):
                self.twin.objective(w, bad, mode, eye)
        with self.assertRaises(ValueError):
            self.twin.objective(w, batch, mode, eye, variant="unknown")
