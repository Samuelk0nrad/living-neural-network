"""Bound action-difference weights without changing the alternatives or their rewards."""

import importlib.util
import unittest

import numpy as np

from lab.continual.decisions import additional, balance


class BalanceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        self.groups = [(rng.normal(size=(5, 21, 2, 4)),) for _ in range(2)]
        self.groups[0][0][2, ..., -1] = 0  # one completely tied set
        self.groups[1][0][0, ..., -1] *= 30
        self.plan = [1, 0, 0], None, np.array([[0, 4, 4], [2, 3, 3], [3, 4, 4]])
        self.y = np.array(
            [
                self.groups[layout][0][j, ..., -1].mean(axis=-1)
                for layout, row in zip(self.plan[0], self.plan[2], strict=True)
                for j in row
            ]
        )

    def test_scales_only_use_drawn_examples_and_preserve_loss_at_ties(self):
        floor, scale = balance.calibrate(self.groups, self.plan)
        s = self.y.std(axis=1)
        self.assertAlmostEqual(floor, np.median(s))
        weights = scale / np.maximum(s, floor)
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertAlmostEqual(weights[s == 0].item(), weights.max())
        self.assertAlmostEqual((s**2).sum(), (s**2 * weights).sum())
        self.groups[0][0][1] = 1e5  # never drawn
        self.assertEqual(balance.calibrate(self.groups, self.plan), [floor, scale])
        for (x,) in self.groups:
            x[..., -1] *= 4
        np.testing.assert_allclose(balance.calibrate(self.groups, self.plan), [4 * floor, 4 * scale])
        for (x,) in self.groups:
            x.fill(0)
        with self.assertRaisesRegex(ValueError, "median"):
            balance.calibrate(self.groups, self.plan)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
    def test_all_210_pairs_and_gradients(self):
        import torch

        from lab.continual.decisions import loss

        floor, scale = balance.calibrate(self.groups, self.plan)
        y = torch.from_numpy(self.y)
        u = torch.linspace(-1, 1, y.numel(), dtype=y.dtype).reshape_as(y).requires_grad_()
        i, j = torch.triu_indices(21, 21, offset=1)
        self.assertEqual(i.numel(), 210)
        spread = torch.from_numpy(self.y.std(axis=1))
        w = scale / spread.clamp_min(floor)
        direct = ((u[:, i] - u[:, j]) - (y[:, i] - y[:, j])).square()
        expected = (direct.mean(dim=1) * w).mean() / 4
        value = loss.comparison(u, y, "pairs", [floor, scale])
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(torch.autograd.grad(value, u)[0], torch.autograd.grad(expected, u)[0])
        torch.testing.assert_close(
            loss.comparison(u * 0, y, "pairs"), loss.comparison(u * 0, y, "pairs", [floor, scale])
        )
        with self.assertRaisesRegex(ValueError, "All pairs"):
            loss.comparison(u, y, "zero", [floor, scale])

    def test_require_matched_weights_and_original_observers(self):
        from lab.tests.test_decision_stages import fake_probes, fresh, mock_stages

        with self.assertRaisesRegex(ValueError, "All pairs"):
            balance.Protocol("menus", "soft-small-signed", False)
        p = balance.Protocol("menus", "pairs-small-attention", False)
        base = fresh(p.original)
        staged = mock_stages(p.previous, base)
        raw = fresh(p)
        raw["runs"] = [r for r in raw["runs"] if r["case"] == "balanced"]
        prior = {r["init"]: r for r in staged["training"] if r["role"] == "physics"}
        raw["training"] = [
            {
                **prior[r["init"]],
                "role": r["case"],
                "sha256": r["sha256"],
                "time": {**prior[r["init"]]["time"], "sha256": r["sha256"]},
                "weighting": [0.02, 0.05],
            }
            for r in raw["runs"]
        ]
        indexed = balance.validate(raw, staged, base, p)
        for key, bad in (
            ("parent", "e" * 64),
            ("reward_input", "measured"),
            ("weighting", [0.1]),
            ("weighting", [0, 0.1]),
            ("weighting", [0.1, 0.01]),
            ("weighting", [0.1, float("nan")]),
        ):
            training = [{**raw["training"][0], key: bad}, *raw["training"][1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                balance.validate({**raw, "training": training}, staged, base, p)
        baseline = fake_probes("fresh", p.original, staged, base)
        before = fake_probes("stages", p.previous, staged, base)
        records = fake_probes("balance", p, {"training": [*staged["training"], *raw["training"]]}, base)

        def audit():
            return balance.observations(raw, staged, base, p, records, before, baseline)

        summary = additional.compare(indexed, p, balance.ROLES)
        self.assertIn("Balanced did not pass", balance.report(summary, audit(), p))
        records["runs"][0]["rows"][0][2][0][p.observers.index("restart")][4] = 0.05
        with self.assertRaisesRegex(AssertionError, "Different Restart"):
            audit()
