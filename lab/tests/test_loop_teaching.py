"""An independent check on the optimizer and the one-update learning signal."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import teaching as t


class RetrospectiveControls(TestCase):
    def test_schedule_controls_preserve_neutral_and_layout(self):
        tape = np.random.default_rng(907).dirichlet(np.ones(3), size=256).astype("f") * 3
        tape[0] = 1
        shuffled = t.fixed("shuffled", tape, 1, 8)
        mean = t.fixed("mean", tape, 1, 8)
        self.assertFalse(np.array_equal(shuffled, tape))
        np.testing.assert_array_equal(shuffled, t.fixed("shuffled", tape, 1, 8))
        for k in range(1, 9):
            self.assertCountEqual(map(tuple, tape[k::8]), map(tuple, shuffled[k::8]))
        for data in (mean, shuffled):
            np.testing.assert_array_equal(data[0], np.ones(3))
            np.testing.assert_allclose(data[1:].astype(float).mean(0), tape[1:].astype(float).mean(0), atol=1.0e-7)
        np.testing.assert_array_equal(mean[1:], np.broadcast_to(mean[1], (255, 3)))
        np.testing.assert_array_equal(t.fixed("motor", tape, 1, 8), np.zeros_like(tape))
        np.testing.assert_array_equal(t.fixed("equal", tape, 1, 8), np.ones_like(tape))
        with self.assertRaises(ValueError):
            t.fixed("unknown", tape, 1, 8)

    def test_pairing_and_holdouts(self):
        train, evals = set(), set()
        for i in t.cohort.FITS:
            cfg = t.recipe("learned", i)
            self.assertEqual(cfg.batch, 24)
            self.assertEqual(cfg.steps, 64)
            self.assertEqual(cfg.auxiliary, 0.065)
            self.assertEqual(t.recipe("equal", i), cfg)
            self.assertEqual(t.recipe("motor", i), replace(cfg, clock="motor_only", auxiliary=0))
            starts = set(range(cfg.stream, cfg.stream + cfg.updates))
            self.assertFalse(train & starts)
            train.update(starts)
            seen = t.survey(i).seeds
            self.assertEqual(len(seen), 8)
            self.assertFalse(evals.intersection(seen))
            evals.update(seen)
        self.assertTrue(train.isdisjoint(evals))


@skipUnless(find_spec("torch"), "Training environment required")
class MetaGradient(TestCase):
    def test_adam_matches_torch_with_clipping_and_unused_coordinates(self):
        import torch

        x = torch.tensor([1.0, -0.7, 0.05, 0.6], dtype=torch.float64)
        param = torch.nn.Parameter(x.clone())
        optimizer = torch.optim.AdamW([param], lr=0.0004, foreach=False)
        mv = torch.zeros_like(x), torch.zeros_like(x)
        for j, g in enumerate(([9.0, 0.0, 4.0, 0.0], [0.05, 0.0, -0.18, 0.1], [0.75, 0.0, -0.49, -0.13]), 1):
            grad = x.new_tensor(g)
            rate = 4e-4 / (j + 1)
            param.grad = grad.clone()
            optimizer.param_groups[0]["lr"] = rate
            norm = torch.nn.utils.clip_grad_norm_([param], 0.5)
            optimizer.step()
            x, mv, actual_norm = t.step(x, grad, mv, j, rate)
            torch.testing.assert_close(x, param.detach(), rtol=1.0e-13, atol=1.0e-15)
            torch.testing.assert_close(norm, actual_norm)
            for value, name in zip(mv, ("exp_avg", "exp_avg_sq"), strict=True):
                torch.testing.assert_close(value, optimizer.state[param][name], rtol=1.0e-13, atol=1.0e-15)

    def test_meta_gradient_matches_measured_difference(self):
        import torch

        sample = torch.tensor(np.random.default_rng(90).normal(size=(6, 17)), dtype=torch.float64)
        sample[:, 3:6] = 0
        level = sample.new_tensor([0.3, -0.4, 0.15], requires_grad=True)
        theta = sample.new_zeros(17)
        m = 0.1 * sample[1]
        mv = (m, m.square() + sample[2].square() * 0.001)

        def loss(u):
            g = t.weighted(sample, 3 * u.softmax(0), 0.065)
            value, _, _ = t.step(theta, g, mv, 3, 0.0004)
            return (value * sample[0]).sum()

        grad = torch.autograd.grad(loss(level), level)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()), 1.0e-7)
        for j in range(3):
            delta = torch.zeros_like(level)
            delta[j] = 1.0e-5
            fd = (loss(level.detach() + delta) - loss(level.detach() - delta)) / (2.0e-5)
            torch.testing.assert_close(grad[j], fd, rtol=1.0e-6, atol=1.0e-11)
        torch.testing.assert_close(
            t.weighted(sample, torch.ones_like(level), 0.065), sample[1] + 0.065 * (sample[4] + 63 * sample[3])
        )
        torch.testing.assert_close(t.weighted(sample, torch.zeros_like(level), 0.065), sample[1])

    @staticmethod
    def measure(net, cfg, layout, seed):
        import torch

        x = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        gradient = torch.as_tensor(np.random.default_rng(seed).normal(size=(6, len(x))), dtype=x.dtype)
        gradient[:, 0] = 0
        return gradient, None, x.new_zeros(4)

    def test_replaying_applied_weights_reproduces_the_weights(self):
        from copy import deepcopy

        import torch

        cfg = replace(t.recipe("learned", 1240), updates=12)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100)
            net = torch.nn.Linear(8, 3)
        clone = deepcopy(net)
        result = t.optimize(net, cfg, measure=self.measure)
        self.assertEqual(np.shape(result["derivatives"]), (11, 3))
        self.assertEqual(np.shape(result["history"]), (12, 6))
        np.testing.assert_allclose(np.sum(result["applied"], axis=-1), 3, atol=5.0e-7, rtol=0)
        np.testing.assert_array_equal(result["applied"][0], np.ones(3))
        self.assertGreater(np.std(result["applied"]), 0.0001)
        repeat = t.optimize(clone, cfg, result["applied"], measure=self.measure)
        self.assertEqual(repeat["derivatives"], [])
        self.assertEqual(result["history"], repeat["history"])
        for a, b in zip(net.parameters(), clone.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            t.optimize(clone, cfg, [], measure=self.measure)

    def test_archive_retrain_and_schedule_dependencies(self):
        original = t.recipe

        def short(arm, i):
            return replace(original(arm, i), stream=891300, updates=9)

        def fake(net, cfg, control):
            return actual(net, cfg, control, measure=self.measure)

        actual = t.optimize
        with (
            TemporaryDirectory() as root,
            patch.object(t, "ROOT", Path(root)),
            patch.object(t, "recipe", short),
            patch.object(t, "optimize", fake),
        ):
            for arm in t.ARMS:
                t.fit((arm, 1240, False, False))
                t.fit((arm, 1240, False, True))
                t.fit((arm, 1240, True, False))
            self.assertEqual(t.survey(1240).metadata()["models"], t.METHODS)
            with self.assertRaises(ValueError):
                t.fit(("learned", 1240, False, False))
            with np.load(t.path("learned", 1240)) as data:
                damaged = dict(data)
            damaged["read.weight"][0, 0] += 1
            t.archive.output(t.path("learned", 1240), **damaged)
            with self.assertRaises(ValueError):
                t.model("mean", 1240)
            with self.assertRaises(ValueError):
                t.fit(("learned", 1240, False, True))
