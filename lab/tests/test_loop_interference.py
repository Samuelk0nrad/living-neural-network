"""Local forecast derivatives and realized reward changes require different replays."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import interference as audit


class InterferenceArchive(TestCase):
    def test_portable_measurements_check_sources_steps_and_gradient_products(self):
        data = audit.validate()
        self.assertEqual(audit.response(data).shape, (5, 4, 6, 2, 2, 2, 4))
        norms, cosine = audit.geometry(data["gram"])
        self.assertTrue((norms > 0).all())
        np.testing.assert_allclose(np.diagonal(cosine, axis1=-2, axis2=-1), 1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "copy.npz"
            for key, index in (
                ("sources", 0),
                ("seeds", (0, 0)),
                ("gram", (0, 0, 5, 4)),
                ("scores", (0, 0, 0, 1, 0, 0, 2)),
            ):
                with self.subTest(key=key):
                    changed = {**audit.metadata(), **data}
                    changed[key] = np.array(changed[key], copy=True)
                    if key == "sources":
                        changed[key][index] = "unknown"
                    else:
                        changed[key][index] += 1 if key == "seeds" else 0.01
                    np.savez(path, **changed)
                    with self.assertRaises(ValueError):
                        audit.validate(path)


@skipUnless(find_spec("torch"), "Training environment required")
class InterferenceGradients(TestCase):
    def setUp(self):
        import torch

        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        torch.random.default_generator.manual_seed(876)
        self.net = Loop(12, change=40, attention=True)
        self.cfg = replace(audit.SCHEDULE, width=12, batch=5, steps=16, bound=0.1)
        self.layout = (4, 2)

    def test_decomposition_recovers_training_loss_and_both_backwards(self):
        import torch

        from lab.continual.loop.online import live
        from lab.continual.loop.practice import Practice

        cfg = self.cfg
        seed = 750821
        sample = audit.draw(cfg, self.layout, seed)
        vectors, (tape, target), center = audit.gradients(self.net, cfg, sample)
        self.assertFalse(any(x.requires_grad for x in (*tape, target)))
        self.assertFalse(torch.allclose(vectors[0], vectors[1]))
        for bound, motor in ((0.0, vectors[0]), (cfg.bound, vectors[1])):
            torch.random.default_generator.manual_seed(seed)
            env = Practice(cfg.batch, cfg.steps, *self.layout, "cpu", variety=cfg.variety, fast=cfg.fast)
            loss, stats = live(self.net, env, replace(cfg, bound=bound))
            derivative = torch.autograd.grad(loss, tuple(self.net.parameters()))
            torch.testing.assert_close(stats[[0, 3]], center[[0, 3]])
            torch.testing.assert_close(loss, cfg.auxiliary * center[-1] - center[0])
            expected = motor + cfg.auxiliary * vectors[4]
            actual = torch.cat([p.flatten() for p in derivative])
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(vectors[5], vectors[1] + cfg.auxiliary * vectors[4])
        gram, values, mix = audit.recurrent(self.net, cfg, self.layout, (seed, seed + 1))
        shared = vectors[:, : sum(p.numel() for p in self.net.mix.parameters())]
        np.testing.assert_array_equal(values, center.numpy())
        np.testing.assert_allclose(gram, (vectors @ vectors.T).numpy(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mix, (shared @ shared.T).numpy(), rtol=1e-12, atol=1e-12)

    def test_symmetric_replay_checks_frozen_targets_and_reclosed_reward_without_mutating_weights(self):
        import torch

        initial = [p.detach().clone() for p in self.net.parameters()]
        gram, _, scores = audit.trial(self.net, self.cfg, self.layout, [751023, 751024])
        for actual, expected in zip(self.net.parameters(), initial, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIsNone(actual.grad)
        down, up = np.moveaxis(scores[:, 1, :, 0], 1, 0)
        derivative = (down - up) * [1, -1, -1, -1] / (2 * audit.RADII[1])
        expected = gram[:, [0, 2, 3, 4]] / np.sqrt(np.diag(gram))[:, None]
        np.testing.assert_allclose(derivative, expected, atol=1e-7, rtol=1e-6)
