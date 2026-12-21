"""Keep the two optimizer changes isolated, and test the training and export paths."""

import importlib.util
import unittest

import numpy as np

from lab.continual.attention import learning, scale, streams, width


class LearningTests(unittest.TestCase):
    def test_matched_comparisons_and_metadata(self):
        for name, fits, references in (("width", 108, 54), ("twins", 144, 36)):
            changes = learning.MATCHES[name]
            cases = learning.CASES[name]
            self.assertEqual(len(learning.keys(name)), fits + references)
            self.assertEqual(6 * len(changes), fits)
            for k, control in changes.items():
                variant, model = cases[k]
                self.assertEqual(cases[control], ("base", model))
                self.assertEqual(scale.REGIMES[model.split("-")[0]][:3], (8, 8, 256))
                settings = learning.options(variant)
                self.assertEqual(len(settings), 1)
                row = {"data": "a", **settings}
                if name == "twins":
                    row.update(original_data="b")
                original = "b" if name == "twins" else "a"
                learning.verify(row, variant, original, "a")
                for args in ((variant, "c", "a"), (variant, original, "d"), ("base", original, "a")):
                    with self.assertRaises(ValueError):
                        learning.verify(row, *args)
        with self.assertRaises(ValueError):
            learning.options("bad")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class LearningOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated

        cls.t, cls.ac = torch, accelerated
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)
        cls.data = [streams.pack(streams.labelled(7311, i, 16, 8), 8) for i in range(4)]
        cls.targets = []
        for packed, commands, labels in cls.data:
            second = -np.concatenate((packed[:, :-1, -2], labels[..., -1].reshape(-1, 4)), axis=1)
            cls.targets.append((packed, commands, labels, second))
        cls.order = [(i % 4, np.arange(8) + (i // 4) * 2) for i in range(8)]

    def test_apply_factor_after_scaling(self):
        t = self.t
        for model in ("medium-signed", "large-original"):

            def step(power, model=model):
                net = scale.model(340, model)
                trainer = self.ac.Trainer(net, "cpu", t.float64, step_power=power)
                trainer.prepare(self.data[:1], self.order[:1], capture=False)
                before = [w.copy() for w in net.weights]
                trainer.train()
                return trainer, [w - u for w, u in zip(net.weights, before, strict=True)]

            base, diffs = step(None)
            for exponent in (0.5, 1):
                other, updates = step(exponent)
                t.testing.assert_close(base.mean, other.mean, rtol=0, atol=0)
                t.testing.assert_close(base.square, other.square, rtol=0, atol=0)
                ratios = width.multipliers(base.model, exponent)
                for ratio, d, x in zip(ratios, diffs, updates, strict=True):
                    np.testing.assert_allclose(x, ratio * d, atol=1e-15, rtol=1e-10)

    def test_reject_crossed_conditions_and_wrong_arrays(self):
        net = scale.model(340, "small-signed")
        for kwargs in (
            {"twins": "wrong"},
            {"twins": "labels", "step_power": 0.5},
            {"step_power": 1.0, "pooling": "mean"},
        ):
            with self.assertRaises(ValueError):
                self.ac.Trainer(net, "cpu", **kwargs)
        train = self.ac.Trainer(net, "cpu", twins="labels")
        for sample in (self.data[0], (*self.data[0], self.targets[0][-1][:, :-1])):
            with self.assertRaises(ValueError):
                train.prepare([sample], self.order[:1], capture=False)

    def test_repeated_fits(self):
        self.check_trace("cpu")

    def test_gpu_and_cpu_traces(self):
        if not self.t.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        self.check_trace("cuda")

    def check_trace(self, device):
        for recipe, model in (
            ("inverse", "medium-signed"),
            ("source-labels", "small-original"),
            ("opposite-contrast", "small-attention"),
            ("source-contrast", "small-signed"),
        ):
            with self.subTest(recipe=recipe):
                data = self.targets if recipe in learning.PAIRS else self.data
                trajectories = []
                for target in ("cpu", device):
                    net = scale.model(342, model)
                    trainer = self.ac.Trainer(net, target, self.t.float64, **learning.options(recipe))
                    trainer.prepare(data, self.order, capture=target == "cuda")
                    trace = trainer.train()
                    trajectories.append((trace, *net.weights))
                    trainer.reset(scale.model(342, model))
                    np.testing.assert_allclose(trainer.train(), trace, atol=1e-12, rtol=1e-12)
                for x, y in zip(*trajectories, strict=True):
                    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
