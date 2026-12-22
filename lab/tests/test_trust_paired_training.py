"""Independent checks for the paired-goal training pilot."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.trust import paired_training as pt
from lab.continual.trust import relative, scoring


class PairChecks(unittest.TestCase):
    def test_schedule_has_equal_update_budget_and_complete_pairs(self):
        passes = list(pt.schedule(986, 32768))
        self.assertEqual(len(passes), 8)
        self.assertFalse(np.array_equal(passes[0], passes[1]))
        for order in passes:
            self.assertEqual(order.shape, (128, 256))
            np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(32768))
            self.assertLess(order[:, :128].max(), 16384)
            self.assertGreaterEqual(order[:, 128:].min(), 16384)
            self.assertFalse(np.any(order[:, 128::2] % 2))
            np.testing.assert_array_equal(order[:, 128::2] + 1, order[:, 129::2])

    def test_composition_keeps_exactly_half_of_every_source_block(self):
        base = dict.fromkeys(pt.INPUTS, np.arange(32768))
        blocks = [dict.fromkeys(pt.INPUTS, -np.ones((64, 8, 2))) for _ in range(16)]
        controls, mixed = pt.compose(base, blocks)
        for key in pt.INPUTS:
            np.testing.assert_array_equal(np.sort(controls[key]), base[key])
            np.testing.assert_array_equal(mixed[key][:16384], controls[key][:16384])
            np.testing.assert_array_equal(mixed[key][16384:], -1)
            np.testing.assert_array_equal(mixed[key][:16384].reshape(-1, 128), base[key].reshape(-1, 256)[:, :128])

    def test_twin_costs_and_assignment_direction(self):
        menu = np.zeros((1, 2, 3, 5))
        menu[:, :, :2, 0] = 1
        rewards = np.array([[[0.8, 0.3, 99], [0.1, 0.4, 99]]])
        a = np.array([[0, 1]])
        x = dict(zip(pt.FIELDS, pt.paired_metrics(menu, rewards, a, a[:, ::-1])[0], strict=True))
        self.assertAlmostEqual(x["D"], 0.4)
        self.assertEqual(x["cost"], 0)
        self.assertAlmostEqual(x["swap_D"], -0.4)
        self.assertAlmostEqual(x["swap_cost"], 0.4)
        self.assertAlmostEqual(x["outlier_D"], 0.5)
        self.assertAlmostEqual(x["reversal_D"], 0.3)
        self.assertAlmostEqual(x["swap_outlier"], 0.5)
        self.assertAlmostEqual(x["swap_reversal"], 0.3)
        self.assertAlmostEqual(x["ceiling"], 0.4)

    def test_archive_rejects_an_early_signal_or_asymmetric_aggregate(self):
        x = np.zeros((len(pt.ALL), 2, 2, 2, len(pt.twins.REPORTS), len(pt.FIELDS)))
        pt.validate_cable(x)
        changed = x.copy()
        changed[-1, ..., 0, pt.FIELDS.index("different")] = 0.2
        with self.assertRaisesRegex(ValueError, "choice rate"):
            pt.validate_cable(changed)
        x[-1, ..., -1, pt.FIELDS.index("swap_outlier")] = 0.4
        with self.assertRaisesRegex(ValueError, "aggregate"):
            pt.validate_cable(x)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch training environment required")
class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous)

    def test_tied_contrast_is_zero_and_shared_gradients_cancel(self):
        torch = self.torch
        shared = torch.tensor([[0.2, -0.2]], requires_grad=True)
        s = shared.expand(2, 2)
        y = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
        valid = torch.ones_like(y)
        baseline = pt.contrast_loss(torch, s, y, y, y, valid)
        baseline.backward()
        self.assertEqual(float(baseline.detach()), 0)
        self.assertTrue(torch.equal(shared.grad, torch.zeros_like(shared)))
        self.assertEqual(float(pt.contrast_loss(torch, y, y.abs(), y, y, valid)), 0)

    def test_contrast_uses_joint_scale_with_correct_direction_and_masking(self):
        torch = self.torch
        y = torch.tensor([[1.0, 0.0, -50], [-1.0, 0.0, 50]], dtype=torch.float64)
        s = torch.tensor([[0.25, 0.0, 103], [-0.25, 0.0, -101]], dtype=torch.float64)
        f = torch.tensor([[-2.0, 2.0, 0.0], [1.0, -1.0, 0.0]], dtype=torch.float64)
        mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(2, 3)
        loss = pt.contrast_loss(torch, s, y, f, f, mask)
        unit = np.sqrt((4 + 1) / 2)
        self.assertAlmostEqual(float(loss), 2 * (np.logaddexp(0, -0.5 / unit) - np.log(2)), places=12)
        self.assertGreater(float(pt.contrast_loss(torch, -s, y, f, f, mask)), 0)
        self.assertAlmostEqual(
            float(loss), float(pt.contrast_loss(torch, s.flip(0), y.flip(0), f.flip(0), f.flip(0), mask))
        )
        self.assertAlmostEqual(float(loss), float(pt.contrast_loss(torch, s + 5, y - 10, f, f, mask)))

    def test_control_trainer_matches_original_with_same_order(self):
        rng = np.random.default_rng(515)
        h = rng.normal(size=(512, 16, 8))
        m = rng.normal(size=(512, 21, 5))
        h[..., 0] = m[..., 0] = 1
        y = rng.normal(size=m.shape[:2])
        seed = 49
        ref = relative.fit(pt.RANK, h, m, y, seed=seed)

        def original_order(seed, n):
            random = np.random.default_rng(seed)
            for _ in range(relative.EPOCHS):
                yield random.permutation(n).reshape(-1, relative.BATCH)

        with patch.object(pt, "schedule", original_order):
            result = pt.fit("batched", h, m, y, seed=seed)
        self.assertEqual(set(ref), set(result))
        for key in result:
            np.testing.assert_array_equal(result[key], ref[key])

    def test_inference_requires_no_pair_or_event_id(self):
        rng = np.random.default_rng(202)
        h = rng.normal(size=(256, 16, 8))
        m = rng.normal(size=(256, 21, 5))
        h[..., 0] = m[..., 0] = 1
        m[129::2, :, :3] = m[128::2, :, :3]
        h[129::2] = h[128::2]
        y = rng.normal(size=m.shape[:2])
        weights = pt.fit("contrast", h, m, y, seed=23)
        rule = scoring.Rule("relative-regret", weights)
        self.assertEqual(sum(v.size for k, v in weights.items() if k not in ("mean", "scale")), 801)
        together = rule.scores(h, m)
        np.testing.assert_array_equal(rule.scores(h[130:131], m[130:131])[0], together[130])
        m[129, 1, 1] += 1
        with self.assertRaisesRegex(ValueError, "identical input"):
            pt.fit("contrast", h, m, y, seed=23)

    def test_actual_generation_uses_shared_motion_and_identical_first_report(self):
        from lab.continual.adaptation import deployment, model
        from lab.continual.attention import scale

        net = deployment.configure(scale.model(12, model.BASE), "original")
        samples = pt.paired(net, 986, 0, 0, "cpu", count=4)
        h, m, y = (samples[k] for k in pt.INPUTS)
        self.assertEqual(h.shape, (4, 8, 2, 16, 8))
        np.testing.assert_array_equal(m[:, :, 0, :, :3], m[:, :, 1, :, :3])
        np.testing.assert_array_equal(m[:, 0, 0], m[:, 0, 1])
        np.testing.assert_array_equal(h[:, 0, 0], h[:, 0, 1])
        self.assertTrue(np.any(y[:, 0, 0] != y[:, 0, 1]))
        self.assertTrue(np.any(h[:, 1, 0] != h[:, 1, 1]))
        self.assertEqual(samples["driver"].sum(), 2)
