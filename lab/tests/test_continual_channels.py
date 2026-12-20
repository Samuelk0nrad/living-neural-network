import unittest

import numpy as np

from lab.continual.channels import FAMILIES, LAYOUTS, MaskedBody, draws
from lab.continual.lifetime import STEPS


class InterfaceChecks(unittest.TestCase):
    def test_paired_trajectory_including_goal_reversal(self):
        for family in FAMILIES:
            variants = [MaskedBody(family, 42, *shape) for shape in LAYOUTS]
            for _, command, _ in draws(42, 2):
                scores = [body.step(command if body.motors == 2 else np.append(command, 0.0)) for body in variants]
                self.assertEqual(len(set(scores)), 1)
                for other in variants:
                    np.testing.assert_array_equal(other.observation[:2], variants[0].observation)
                    self.assertEqual(len(other.observation), other.sensors)
            self.assertEqual(len(variants[0].body.scores), STEPS)

    def test_proposals_and_exploration_match(self):
        for a, b in zip(draws(11, 2), draws(11, 3), strict=True):
            self.assertEqual(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1][:2])
            np.testing.assert_array_equal(a[2], b[2][:, :2])
