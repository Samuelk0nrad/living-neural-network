"""Exact alternatives, tied predictions and allocation at matched observation ages."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import breadth as b
from lab.continual.loop import cohort, consequence


class AlternativeCurves(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6259)
        self.shape = (2, 8, 3, 7)

    def test_exact_value_of_one_exceptional_alternative(self):
        y = np.zeros(self.shape)
        y[..., 5] = 2
        q = b.curve(y, y)
        for k in ("predicted", "realized", "possible"):
            np.testing.assert_allclose(q[k], np.broadcast_to(np.arange(7) / 3, self.shape))
        np.testing.assert_array_equal(q["optimism"], 0)

    def test_tied_forecasts_share_the_direct_action_and_tied_challengers(self):
        scores = self.rng.normal(size=self.shape)
        expected = (scores[..., 1:] - scores[..., :1]).mean(-1, keepdims=True)
        q = b.curve(np.ones_like(scores), scores)
        np.testing.assert_allclose(q["realized"], expected * np.arange(7) / (1 + np.arange(7)), atol=1e-14)
        self.assertTrue(np.all(np.diff(q["possible"], axis=-1) >= -1e-12))
        np.testing.assert_array_equal(q["predicted"], 0)

    def test_misleading_maximum_is_distinct_from_available_gain(self):
        scores = np.zeros(self.shape)
        scores[..., 2] = 4
        scores[..., 3] = -1
        q = b.curve(-scores, scores)
        self.assertTrue((q["realized"][..., -1] == -1).all())
        self.assertTrue((q["possible"][..., -1] == 4).all())
        self.assertTrue((q["optimism"][..., -1] == 2).all())

    def test_preferring_low_confidence_can_reduce_a_loss_and_still_lose_to_the_command(self):
        forecasts = np.zeros(self.shape)
        forecasts[..., 1] = 1
        scores = -3 * forecasts
        scores[:, :4] = -forecasts[:, :4]
        p = np.ones(self.shape[:-1])
        p[:, :4] = 0
        q = b.measure(forecasts, scores, p)
        self.assertEqual(q["targeted_realized"], 0.5)
        self.assertEqual(q["random_vs_direct"], -1)
        self.assertEqual(q["targeted_vs_direct"], -0.5)
        self.assertEqual(q["targeted_possible"], 0)

    def test_allocation_crosses_neither_bodies_nor_ages_and_shares_boundary(self):
        p = np.array([[[0.2, 0], [0.2, 1], [0.1, 0.5], [0.9, 0.5]]])
        a = b.allocate(np.concatenate([p, np.ones_like(p)]))
        np.testing.assert_array_equal(a[0], [[0.5, 1], [0.5, 0], [1, 0.5], [0, 0.5]])
        np.testing.assert_array_equal(a[1], 0.5)
        np.testing.assert_array_equal(a.sum(1), 2)
        for x in (p[0], p[:, :3], p + 1, p * np.nan):
            with self.assertRaises(ValueError):
                b.allocate(x)

    def test_own_vs_parent_and_both_delays(self):
        scores = np.zeros((2, 2, 2, 8, 3, 7, 4))
        scores[0, :, 0, :4, :, 2] = 1
        p = np.zeros((2, 2, 2, 8, 3, 4))
        p[..., 4:, :, 0] = 1
        y = scores.mean(-1)
        data = {"belief": p, "forecast": y, "common": np.stack((y[0], y[0])), "trace": scores}
        practice = {"forecast": y[:, :, 0][None], "trace": scores[:, :, 0][None]}
        with patch.object(consequence, "read", side_effect=[data, practice]):
            spec = consequence.FIRST
            spec = replace(spec, methods={"test": "later_effect"})
            results = b.block(spec, cohort.FITS[0])
        parent = results["parent"]
        np.testing.assert_array_equal(parent["practice_realized"], parent["realized"][0])
        self.assertEqual(parent["targeted_possible"][0], 0.25)
        np.testing.assert_array_equal(parent["targeted_realized"], [0.25, 0])
        child = results["test"]
        np.testing.assert_array_equal(child["realized"], 0)
        np.testing.assert_array_equal(child["common"], parent["realized"])
        summary = b.describe([parent] * len(cohort.FITS))
        self.assertAlmostEqual(summary["targeted_realized_change"]["gain"], 0.125)
        self.assertIn("Possible gain", b.results({"first": {"parent": summary}}))

    def test_order_invariant_endpoints_and_shape_guard(self):
        a, b0 = [self.rng.integers(-2, 3, self.shape) for _ in range(2)]
        order = [0, 5, 4, 3, 1, 6, 2]
        p = self.rng.random(self.shape[:-1])
        x = b.measure(a, b0, p)
        y = b.measure(a[..., order], b0[..., order], p)
        for key in x:
            np.testing.assert_allclose(x[key], y[key], atol=1e-14)
        for v in (a[..., 1:], a * np.nan, a[:, 0]):
            with self.assertRaises(ValueError):
                b.curve(a, v)
        with self.assertRaises(ValueError):
            b.measure(a, b0, p[:1])
