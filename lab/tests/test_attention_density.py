"""An exported predictor must apply the trained power to the prior and preserve every other feature."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import TestCase

import numpy as np

from lab.continual import file_trials
from lab.continual.attention import density, motion, scale
from lab.continual.attention.redundancy import estimate


class SensorNormalizationTests(TestCase):
    def test_roundtrip_stored_powers_and_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            for case, (variant, pooling, mode) in density.CASES.items():
                with self.subTest(case=case):
                    root = Path(folder)
                    model = density.Predictor(341, case)
                    if pooling in ("scalar", "features"):
                        model.powers[:] = np.linspace(0.2, 1.1, len(model.powers))
                    path = density.checkpoint(root, case, 341, root)
                    motion.save(model, path, "small-" + mode if density.baseline(case) else case)
                    metadata = {
                        "case": case,
                        "init": 341,
                        "updates": 8192,
                        "parameters": density.PARAMETERS[case],
                        "losses": [0.1] * 8,
                        "sha256": file_trials.fingerprint(path),
                        "powers": model.powers.tolist(),
                    }
                    density.verify_row(metadata, 341, case, path)
                    net = density.load(path, case)
                    self.assertEqual(net.reward_window, 18)
                    self.assertEqual(net.penalty, 0.001)
                    self.assertFalse(any(w.flags.writeable for w in net.weights))
                    self.assertFalse(net.powers.flags.writeable)
                    for bad in ([2.0], None, [float("nan")], []):
                        with self.assertRaises(ValueError):
                            density.verify_row({**metadata, "powers": bad}, 341, case, path)

    def test_mean_removes_dependence_on_repeating_all_sensor_wires(self):
        rng = np.random.default_rng(42)
        seen = rng.uniform(-1, 1, (25, 7))
        actions = rng.uniform(-1, 1, (24, 3))
        menu = rng.uniform(-1, 1, (21, 3))
        copied = np.column_stack((np.tile(seen[:, :-1], 4), seen[:, -1]))
        for mode in scale.MODES:
            net = density.Predictor(340, "expanded-mean-" + mode)
            net.held, net.window, net.reward_window = 2, 16, 18
            net.penalty = 0.001
            x, y = estimate(net, seen, actions, menu)
            a, b = estimate(net, copied, actions, menu)
            np.testing.assert_allclose(np.tile(x, 4), a, atol=1e-12, rtol=0)
            np.testing.assert_allclose(y, b, atol=1e-8, rtol=0)
            self.assertEqual(y.mean(1).argmax(), b.mean(1).argmax())

    def test_layout_flag_alone_never_changes_behavior(self):
        rng = np.random.default_rng(42)
        for mode in scale.MODES:
            for pooling in density.POOLS:
                a, b = (density.Predictor(340, f"{layout}-{pooling}-{mode}") for layout in ("standard", "expanded"))
                for left, right in zip(a.weights, b.weights, strict=True):
                    np.testing.assert_array_equal(left, right)
                data = rng.normal(size=(11, 9))
                for left, right in zip(a._features(data, 1.0), b._features(data, 1.0), strict=True):
                    np.testing.assert_array_equal(left, right)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional GPU training environment required")
    def test_packed_training_scores_match_cpu_export_without_deployment_calibration(self):
        import torch

        from lab.continual.attention import accelerated as ac
        from lab.continual.context import ContextPredictor
        from lab.tests.test_attention_power import example

        for case, (_, pooling, mode) in density.CASES.items():
            n, m = 12, 3
            net = density.Predictor(342, case)
            net.importance[2][:] = np.linspace(-0.2, 0.2, 24)
            if density.POOLS[pooling]:
                net.powers[:] = np.linspace(0.3, 1.1, len(net.powers))
            t = ac.Trainer(net, device="cpu", dtype=torch.float64, pooling=pooling)
            batch = ac.tensors(example(n, m), "cpu", torch.float64)
            packed, _, _ = batch
            past = packed[:, :-1, : m + n]
            memory = packed[:, :-1, m + n :]
            queries = packed[:, -1:, m : m + n]
            score = (
                ac.scores(memory, past, queries, t.weights(), t.eye, 0.01, exponent=torch.tensor(net.powers))
                .detach()
                .numpy()
            )
            for a, b, q, expected in zip(memory.numpy(), past.numpy(), queries.numpy(), score, strict=True):
                weights = ContextPredictor.adjust(net, a, b)
                np.testing.assert_allclose(net.score(q, weights), expected, rtol=1e-10, atol=1e-10)
