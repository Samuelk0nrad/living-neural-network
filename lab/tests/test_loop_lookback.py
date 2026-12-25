"""The independently proposed sign check must retain the actual forward change."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.loop import lookback


class Directions(unittest.TestCase):
    def test_signed_changes_match_report_and_preserve_groups(self):
        self.assertEqual(len(lookback.validate()), 2)
        _, scores = lookback.load()
        means, errors = lookback.estimates(scores)
        np.testing.assert_allclose(means[:, 0], means[:, 2] + means[:, 3], atol=1e-14)
        np.testing.assert_allclose(means[:, 1], means[:, 3] - means[:, 2], atol=1e-14)
        np.testing.assert_allclose(means[:, 0], [-0.0059228, -0.00263754, -0.02067888, -0.00203889], atol=5e-9)
        self.assertAlmostEqual(means[2, -1], -0.02268369)
        self.assertAlmostEqual(errors[2, -1], 0.00154365)
        self.assertEqual(errors[0, -1], 0)

    def test_changed_fingerprint_or_sign_is_rejected(self):
        with patch.dict(lookback.SOURCES, {"dirs-look.npz": "0" * 64}), self.assertRaises(ValueError):
            lookback.load()
        dirs, scores = lookback.load()
        scores["signs"] = scores["signs"][::-1]
        with patch.object(lookback, "verified", side_effect=[dirs, scores]), self.assertRaises(ValueError):
            lookback.load()

    def test_each_window_is_checked_even_for_same_mean(self):
        data = np.arange(lookback.LENGTH, dtype=np.float64)
        lookback.compare(data, data.copy(), "parent")
        with self.assertRaisesRegex(ValueError, "window 0"):
            lookback.compare(data, data[::-1], "reversed")
        with self.assertRaisesRegex(ValueError, "window 0"):
            lookback.compare(data, np.where(data == 0, -0.0, data), "signed zero")
