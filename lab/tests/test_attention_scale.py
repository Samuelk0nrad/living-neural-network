"""Exercise file identity, control parity and data budgets independently of CUDA availability."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual import adaptive_reward, balanced, selection
from lab.continual.attention import motion, scale


class ScaleTests(unittest.TestCase):
    def test_sizes_and_matched_budgets(self):
        self.assertEqual(len(scale.CASES), 18)
        self.assertEqual(len(scale.COMBINATIONS), 36)
        for group, (blocks, passes, batch, _) in scale.REGIMES.items():
            self.assertEqual(blocks * 32768 * passes, 8192 * batch)
            dense, q, signed = [scale.model(340, group + "-" + mode) for mode in scale.MODES]
            for a, b in zip(q.weights, signed.weights, strict=True):
                np.testing.assert_array_equal(a, b)
            self.assertLess(abs(sum(w.size for w in dense.weights) / sum(w.size for w in signed.weights) - 1), 0.01)

    def test_same_weights_and_correction_as_live_controller(self):
        base = balanced.BalancedProbe(341, "motion", True)
        rng = np.random.default_rng(550)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "replay.npz"
            motion.save(base, path, "replay-original")
            for rule in ("fixed8", "adaptive"):
                reference = (
                    adaptive_reward.configure(base, "last16-check2")
                    if rule == "adaptive"
                    else selection.configure(base, "p0.001")
                )
                scaled = scale.load(path, "replay-original", rule)
                self.assertEqual(scaled.reward_window, reference.reward_window)
                self.assertFalse(any(w.flags.writeable for w in scaled.weights))
                for n in (0, 1, 7, 8, 11, 17, 18):
                    memory = rng.normal(size=(scaled.reward_window, 6))
                    memory[:, -1] = np.arange(len(memory)) >= len(memory) - n
                    past = rng.normal(size=(8, 7))
                    obs = rng.normal(size=(7, 4))
                    a = scaled.score(obs, scaled.adjust(memory, past))
                    b = reference.score(obs, reference.adjust(memory, past))
                    np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                scale.load(path, "replay-original", "wrong")

    def test_resolution_and_cached_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "large.npz"
            net = scale.model(341, "large-signed")
            motion.save(net, path, "large-signed")
            row = {
                "case": "large-signed",
                "init": 341,
                "sha256": scale.file_trials.fingerprint(path),
                "updates": 8192,
                "parameters": 276602,
                "losses": [0.05] * 8,
            }
            scale.verify_row(row, 341, "large-signed", path)
            for k, v in (
                ("losses", [np.nan] * 8),
                ("sha256", "f" * 64),
                ("init", 340),
                ("parameters", 4058),
                ("updates", 8191),
            ):
                with self.assertRaises(ValueError):
                    scale.verify_row({**row, k: v}, 341, "large-signed", path)
            with self.assertRaises(ValueError):
                scale.load(path, "large-attention", "fixed8")
