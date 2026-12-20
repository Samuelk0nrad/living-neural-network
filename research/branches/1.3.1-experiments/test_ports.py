"""Regression checks for a reflex on a body whose wiring changes while alive.

    PYTHONPATH=. uv run python research/branches/1.3.1-experiments/test_ports.py

Synthetic models isolate the request mapping from the quality of a learned flight.
"""

import unittest

import numpy as np

from lab.api import Port
from lab.brains.reflex2 import Reflex2


def fit_family(layer, n):
    """Make a stable toy loop on n wires and all assigned motor slots."""
    m = layer.board.motor_size
    layer._rebuild()
    layer.model = {
        "M": np.eye(n) * 0.01,
        "B0": np.eye(n, m) * 0.1,
        "B1": np.zeros((n, m)),
        "a": np.zeros(n),
        "rest": np.zeros(n),
        "channels": np.arange(n),
    }
    layer.gain = {
        "n": n,
        "trim": np.zeros(m),
        "A": np.eye(2 * n + m) * 0.5,
        "B": np.eye(2 * n + m, m),
        "K": np.zeros((m, 2 * n + m)),
        "dc": np.eye(n, m),
    }
    layer.recent = [{"jump": True}]
    layer._family()


class Ports(unittest.TestCase):
    def setUp(self):
        self.layer = Reflex2(inner="tumble")
        self.layer.attach(Port("x", "sensor", 4))
        self.layer.attach(Port("motor", "actuator", 2))

    def test_extra_requests(self):
        layer = self.layer
        fit_family(layer, 1)
        layer._hold(np.zeros(4), np.array([0.0, 1.0]), False)
        self.assertEqual(layer.family["S"].shape, (1, 2))
        self.assertEqual(layer.pushing, 0)
        np.testing.assert_array_equal(layer.target_pose, 0)

    def test_connect_and_disconnect(self):
        layer = self.layer
        fit_family(layer, 4)
        layer.attach(Port("more", "actuator", 1))
        fit_family(layer, 4)
        first = layer.family["S"].copy()
        self.assertEqual(first.shape, (4, 3))
        layer._family()
        np.testing.assert_allclose(layer.family["S"], first, atol=1e-12)
        layer.detach("motor")
        fit_family(layer, 4)
        np.testing.assert_array_equal(layer.family["S"][:, :2], 0)
        self.assertAlmostEqual(np.linalg.norm(layer.family["S"][:, 2]), 1.0)
        out = layer._hold(np.zeros(4), np.ones(3), False)
        np.testing.assert_array_equal(out[:2], 0)
        self.assertGreater(np.linalg.norm(layer.target_pose), 0)
        layer.detach("more")
        fit_family(layer, 4)
        self.assertIsNone(layer.family)

    def test_new_sensor_after_a_jump(self):
        layer = self.layer
        layer.step({"x": np.zeros(4)}, -1.0, 0.02)
        layer.pending = (np.zeros(4), 12, -1.0)
        layer.attach(Port("extra", "sensor", 1))
        layer.step({"x": np.ones(4), "extra": np.ones(1)}, 0.0, 0.02)
        self.assertIsNone(layer.pending)
        self.assertEqual(layer.falls, 0)


if __name__ == "__main__":
    unittest.main()
