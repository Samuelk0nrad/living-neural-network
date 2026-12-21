"""Cross-check the optional CPU and CUDA training paths against analytic NumPy gradients."""

import importlib.util
import unittest

import numpy as np

from lab.continual.attention import motion, retrieval, streams
from lab.transfer.model import SCALE, Adam


@unittest.skipUnless(importlib.util.find_spec("torch"), "the optional accelerated training environment is required")
class AcceleratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated

        cls.a, cls.torch = accelerated, torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)
        cls.raw = [streams.labelled(342, i, 16, 32) for i in range(4)]

    def compare(self, device, dtype, tol):
        torch = self.torch
        for case in ("original", "attention", "signed", "long-attention-32", "long-signed-32"):
            model = motion.model(340, case)
            for layout in range(4):
                with self.subTest(case=case, layout=layout, device=device, dtype=dtype):
                    batch = streams.pack(self.raw[layout], model.history, rows=np.arange(16))
                    packed, actions, y = batch
                    packed[0, :-1] = 0
                    weights = self.a.parameters(model, device, dtype)
                    value, forecast, score = self.a.objective(
                        weights,
                        self.a.tensors(batch, device, dtype),
                        motion.CASES[case][-1],
                        torch.eye(8, device=device, dtype=dtype),
                        details=True,
                    )
                    value.backward()
                    reference = retrieval.Objective(model, 60)
                    expected, gradients = reference.loss_and_gradients(*batch)
                    self.assertAlmostEqual(expected, value.detach().item(), delta=tol)
                    for w, g in zip(weights, gradients, strict=True):
                        np.testing.assert_allclose(w.grad.cpu().numpy(), g, atol=tol, rtol=tol)
                    m, s = actions.shape[-1], y.shape[-1] - 1
                    h = packed[:, :-1, : m + s]
                    forecasts = (
                        model.dynamics.rollout(
                            h.repeat(2, axis=0),
                            actions.reshape(-1, 1, m).repeat(2, axis=1),
                            valid=packed[:, :-1, -1].repeat(2, axis=0),
                        )
                        .cumsum(axis=1)
                        .reshape(len(h), 4, s)
                    )
                    np.testing.assert_allclose(forecast.detach().cpu().numpy(), forecasts / SCALE, atol=tol, rtol=tol)
                    readings = packed[:, -1, None, m : m + s] + forecasts
                    rewards = reference._values(
                        h.repeat(4, axis=0), readings.reshape(-1, s), packed[:, -9:-1, m + s :].repeat(4, axis=0)
                    )
                    np.testing.assert_allclose(score.detach().cpu().numpy(), rewards, atol=tol, rtol=tol)

    def test_double_precision(self):
        self.compare("cpu", self.torch.float64, 1e-11)

    def test_both_cuda_precisions(self):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.compare("cuda", self.torch.float64, 1e-11)
        self.compare("cuda", self.torch.float32, 3e-5)

    def trajectory(self, device, capture):
        data = [streams.pack(b, 8) for b in self.raw]
        rng = np.random.default_rng(413)
        order = [(i % 4, rng.choice(len(data[0][0]), 8, False)) for i in range(16)]
        for case in ("original", "attention", "signed"):
            net, ref = motion.model(341, case), motion.model(341, case)
            cpu = Adam(retrieval.Objective(ref, 60), 0.002)
            for layout, index in order:
                cpu.update(*(x[index] for x in data[layout]))
            train = self.a.Trainer(net, device, self.torch.float64)
            train.prepare(data, order, capture=capture)
            self.assertEqual(train.cursor.item(), 0)
            trace = train.train()
            self.assertEqual(len(trace), 16)
            for w, g in zip(net.weights, ref.weights, strict=True):
                np.testing.assert_allclose(w, g, atol=1e-10, rtol=1e-10)
            with self.assertRaises(ValueError):
                train.train()
            train.reset(motion.model(341, case))
            np.testing.assert_allclose(trace, train.train(), rtol=1e-12, atol=1e-12)
            if case != "original":
                with self.assertRaises(ValueError):
                    train.reset(motion.model(341, "long-" + case + "-32"))
            with self.assertRaises(ValueError):
                train.prepare([streams.pack(b, 32) for b in self.raw], order, capture=False)

    def test_optimizer(self):
        self.trajectory("cpu", False)

    def test_graph(self):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.trajectory("cuda", True)
