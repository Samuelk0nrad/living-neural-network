"""Isolate both motor-trial limits on a synthetic stream of 40 rescues.

A trial lasts 25 ticks. Interleave each artificial rescue with exactly that
many moving observations. Disable refits so the case with a reproducible
resting pose never gets a model. This checks stopping logic in isolation,
independent of how often real lives yield rescues or fits.
"""
import unittest

import numpy as np

from lab.api import Port
from lab.brains.reflex2 import Reflex2


def trial_counts(repeated_pose, give_up=10):
    layer = Reflex2(seed=0, inner="tumble", give_up=give_up, refit=10**9)
    layer.attach(Port("x", "sensor", 2))
    layer.attach(Port("u", "actuator", 1))

    def move(n):
        for _ in range(n):
            angle = 0.1 * layer.tick
            layer.step({"x": np.array([np.sin(angle), np.cos(angle)])}, 0.0, 0.02)

    move(100)
    counts = []
    for i in range(40):
        layer._rescued(np.zeros(2) if repeated_pose else np.full(2, (-1.0)**i))
        move(layer.trial)
        counts.append(layer.trials)
    assert (layer.posture is not None) == repeated_pose
    assert layer.falls == 40
    return counts, layer.stats()


class TrialLimits(unittest.TestCase):
    def compare(self, repeated_pose, last_rescue):
        standard, stats = trial_counts(repeated_pose)
        unlimited, other = trial_counts(repeated_pose, give_up=10**9)
        self.assertEqual(standard, [25 * min(i + 1, last_rescue) for i in range(40)])
        self.assertEqual(unlimited, [25 * (i + 1) for i in range(40)])
        self.assertEqual(stats["reflex_last_trial_tick"], 100 + 25 * last_rescue)
        self.assertEqual(stats["reflex_trials_stopped"], 1.0)
        self.assertEqual(other.get("reflex_trials_stopped", 0), 0.0)

    def test_no_pose(self):
        self.compare(False, 16)

    def test_no_model(self):
        self.compare(True, 5 + 30)


if __name__ == "__main__":
    unittest.main()
