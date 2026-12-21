"""Loss, gradient, alignment and CPU/GPU parity checks on branched training histories."""

import importlib.util
import unittest
from itertools import combinations

import numpy as np

from lab.continual.attention import scale
from lab.continual.data import SHAPES
from lab.continual.decisions import data
from lab.tests.test_attention_twin_loss import examples


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
class DecisionLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated
        from lab.continual.decisions import loss

        cls.t, cls.base, cls.loss = torch, accelerated, loss
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.sample = data.block(8010, 2, n=512)

    def inputs(self, mode="signed"):
        weights = self.base.parameters(scale.model(398, "small-" + mode), "cpu", self.t.float64)
        return weights, self.t.eye(8, dtype=self.t.float64)

    def identical(self, w, a, b):
        self.t.testing.assert_close(a, b, rtol=3e-11, atol=2e-11)
        ga, gb = [self.t.autograd.grad(v, w) for v in (a, b)]
        for x, y in zip(ga, gb, strict=True):
            self.t.testing.assert_close(x, y, rtol=3e-11, atol=2e-11)

    def test_pair_loss_and_full_gradients_are_preserved(self):
        for mode in scale.MODES:
            w, eye = self.inputs(mode)
            for shape in SHAPES:
                batch = self.base.tensors(examples(*shape)[:3], "cpu", self.t.float64)
                for name in ("pairs", "zero"):
                    combined = self.loss.objective(w, batch, batch, mode, eye, 0.01, name)
                    self.identical(w, combined, self.base.objective(w, batch, mode, eye))

    def test_all_pairs_equivalent_to_explicit_forks_including_motion_and_gradients(self):
        w, eye = self.inputs()
        menus = self.base.tensors([a[:2] for a in self.sample[3:]], "cpu", self.t.float64)
        x, u, y = menus
        indices = list(combinations(range(21), 2))
        pair_data = (x.repeat_interleave(len(indices), 0), u[:, indices].flatten(0, 1), y[:, indices].flatten(0, 1))
        actual = self.loss.menu_loss(w, menus, "signed", eye, 0.01, "pairs")
        self.identical(w, actual, self.base.objective(w, pair_data, "signed", eye))

    def test_compare_independent_formulas_shifts_and_ties(self):
        t = self.t
        v = t.tensor([[1.0, -0.1, 0.0, 0.0], [0.2, 0.4, -0.1, 0.1]], dtype=t.float64, requires_grad=True)
        y = t.tensor([[0.1, 0.3, 0.3, 0.0], [0.3, 0.2, 0.1, 0.3]], dtype=t.float64)
        p, q = v.detach().numpy(), y.numpy()
        logp, logq = (z / 0.03 - np.logaddexp.reduce(z / 0.03, axis=1, keepdims=True) for z in (p, q))
        delta = p - q
        adjusted = 2 * p - q
        expected = {
            "pairs": np.mean([((delta[:, i] - delta[:, j]) / 2) ** 2 for i, j in combinations(range(4), 2)]),
            "zero": np.mean(((delta[:, 1:] - delta[:, :1]) / 2) ** 2),
            "soft": np.mean(np.sum(np.exp(logq) * (logq - logp), axis=1)) * 0.03**2 * 4 / 3,
            "regret": np.mean(
                [((a.max() - a[z == z.max()].mean()) / 4) ** 2 for a, z in zip(adjusted, q, strict=True)]
            ),
        }
        expected["effects"] = expected["pairs"]
        for name, value in expected.items():
            f = self.loss.comparison
            permutation = [0, 2, 3, 1] if name == "zero" else [3, 0, 2, 1]
            self.assertAlmostEqual(f(v, y, name).item(), value, places=13)
            self.assertAlmostEqual(f(y, y, name).item(), 0, places=13)
            self.identical([v], f(v, y, name), f((v + 3)[:, permutation], (y - 2)[:, permutation], name))
        for a, b in zip(v, y, strict=True):
            bound = 4 * f(a[None], b[None], "regret").sqrt()
            self.assertGreaterEqual(bound.item() + 1e-12, (b.max() - b[a.argmax()]).item())
        # A lower measured reward for the chosen command should move its predicted score down.
        for name in data.METHODS:
            wrong = t.tensor([[0.08, 0.02, 0.01]], dtype=t.float64, requires_grad=True)
            correct = t.tensor([[-0.06, 0.02, 0.01]], dtype=t.float64)
            (gradient,) = t.autograd.grad(f(wrong, correct, name), wrong)
            self.assertGreater(gradient[0, 0].item(), 0)
            self.assertAlmostEqual(gradient.sum().item(), 0, places=12)
        with self.assertRaises(ValueError):
            f(v, y, "unknown")

    def test_nonconstant_decision_gradients_and_finite_differences(self):
        w, eye = self.inputs()
        batch = self.base.tensors([a[:6] for a in self.sample], "cpu", self.t.float64)
        rng = np.random.default_rng(128)
        direction = [self.t.tensor(rng.normal(size=t.shape) * 0.01) for t in w]
        for name in data.METHODS:

            def objective(weights, name=name):
                return self.loss.objective(weights, batch[:3], batch[3:], "signed", eye, 0.01, name)

            grad = self.t.autograd.grad(objective(w), w)
            self.assertTrue(all(g.isfinite().all() for g in grad))
            self.assertTrue(all(any(g.abs().sum() > 0 for g in group) for group in (grad[:9], grad[9:13], grad[-7:])))
            derivative = sum((g * d).sum().item() for g, d in zip(grad, direction, strict=True))
            step = 1e-5
            with self.t.no_grad():
                plus, minus = (
                    objective([a + t * d for a, d in zip(w, direction, strict=True)]).item() for t in (step, -step)
                )
            self.assertAlmostEqual(derivative, (plus - minus) / (2 * step), places=7)

    def test_scheduler_uses_distinct_group_indices_and_equal_exposure(self):
        t = self.t
        pairs = np.arange(130)[None]
        menus = np.arange(25, 37)[None]
        net = scale.model(398, "small-signed")
        trainer = self.loss.Trainer(net, "soft", device="cpu", dtype=t.float64)
        trainer.prepare([self.sample], ([0], pairs, menus), capture=False)
        w, eye = self.inputs()
        group = self.base.tensors(self.sample, "cpu", t.float64)
        ordinary = self.base.objective(w, [a[:130] for a in group[:3]], "signed", eye)
        alternatives = self.loss.menu_loss(w, [a[25:37] for a in group[3:]], "signed", eye, 0.01, "soft")
        actual = trainer.train()
        self.assertAlmostEqual(actual[0], (260 * ordinary.item() + 252 * alternatives.item()) / 512)
        with self.assertRaises(ValueError):
            trainer.prepare([self.sample], ([0], pairs, menus + 999), capture=False)
        with self.assertRaises(ValueError):
            trainer.prepare([self.sample], ([0], pairs[:, :129], menus), capture=False)

    def test_seven_actions_share_the_same_loss_and_total_forecast_budget(self):
        t = self.t
        sample = data.block(8010, 2, n=512, allocation="seven")
        net = scale.model(398, "small-signed")
        train = self.loss.Trainer(net, "pairs", device="cpu", dtype=t.float64, allocation="seven")
        plan = ([0], np.arange(130)[None], np.arange(36)[None])
        train.prepare([sample], plan, capture=False)
        group = self.base.tensors(sample, "cpu", t.float64)
        w, eye = self.inputs()
        x = self.base.objective(w, [a[:130] for a in group[:3]], "signed", eye)
        y = self.loss.menu_loss(w, [a[:36] for a in group[3:]], "signed", eye, 0.01, "pairs")
        self.assertAlmostEqual(train.train()[0], (260 * x.item() + 252 * y.item()) / 512)
        with self.assertRaises(ValueError):
            train.prepare([self.sample], plan, capture=False)

    def test_cuda_graph_and_eager_training_agree_after_reset(self):
        if not self.t.cuda.is_available():
            self.skipTest("CUDA required for replay parity")
        for method in data.METHODS:
            net = scale.model(398, "small-signed")
            trainer = self.loss.Trainer(net, method)
            rng = np.random.default_rng(709)
            plan = (
                [0] * 8,
                rng.integers(len(self.sample[0]), size=(8, 130)),
                rng.integers(len(self.sample[3]), size=(8, 12)),
            )
            trainer.prepare([self.sample], plan)
            captured = trainer.train()
            w = trainer.vector.detach().cpu().clone()
            trainer.prepare([self.sample], plan, capture=False)
            trainer.reset(scale.model(398, "small-signed"))
            eager = trainer.train()
            np.testing.assert_allclose(captured, eager, rtol=2e-5, atol=2e-6)
            self.t.testing.assert_close(w, trainer.vector.detach().cpu(), rtol=1e-4, atol=1e-5)
