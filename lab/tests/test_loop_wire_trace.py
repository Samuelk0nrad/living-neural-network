"""Reconstruct the live motor readout from the public 40 ms sequence."""

import json
import unittest

import numpy as np

from lab.continual.loop import guards, preference, utility
from lab.continual.loop import wire_trace as trace


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = trace.example()
        cls.rows = [{k: np.asarray(v) for k, v in cls.data[key].items()} for key in ("current", "old")]

    def test_all_commands_come_from_the_weighted_sum(self):
        for row in self.rows:
            self.assertEqual(row["value"].shape, (500, 3, 5))
            np.testing.assert_allclose(row["weight"].sum(-1), 1, rtol=0, atol=3.0e-6)
            total = (row["weight"] * row["value"]).sum(-1)
            np.testing.assert_allclose(np.tanh(total), row["u"], rtol=0, atol=3e-5)
        json.dumps(self.data, allow_nan=False)

    def test_identical_until_first_new_feedback(self):
        one, two = self.rows
        self.assertEqual(self.data["split"], 250)
        for k in one:
            np.testing.assert_array_equal(one[k][:251], two[k][:251])
        np.testing.assert_array_equal(one["x"][251], two["x"][251])
        np.testing.assert_array_equal(one["r"][1:], one["actual"][:-1])
        self.assertNotEqual(one["r"][251], two["r"][251])
        self.assertFalse(np.array_equal(one["u"][251], two["u"][251]))

    def test_true_endpoint_matches_archive_even_when_old_feedback_was_sent(self):
        net = utility.model("changing", self.data["fit"])
        full = preference.reversal_traces(net, "changing", self.data["seed"], trace.FAMILY)
        with np.load(utility.FILE, allow_pickle=False) as t:
            observed = t["reversal"][utility.CASES.index("changing"), 0, 0, guards.ring.FAMILIES.index(trace.FAMILY)]
        np.testing.assert_allclose(preference.windows(full), observed, rtol=0, atol=1.0e-12)
        for row, values in zip(self.rows, full, strict=True):
            np.testing.assert_array_equal(row["actual"], values[1::2].round(6))
