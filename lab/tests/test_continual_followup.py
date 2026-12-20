import unittest
from copy import deepcopy

import numpy as np

from lab.continual.core import Agent, Temporal
from lab.continual.followup import EXTRA_METHODS, PROGRESSION_METHODS
from lab.continual.progression import progression


class FollowupTests(unittest.TestCase):
    def test_study_method_sets_are_exact(self):
        self.assertEqual(EXTRA_METHODS, ("fast_only", "consolidation", "learned_scalar", "learned_tensor"))
        self.assertEqual(
            PROGRESSION_METHODS,
            ("online", "slow", "frozen", "gru_slow", *EXTRA_METHODS),
        )

    def test_frozen_short_progression_matches_birth_copy(self):
        agent = Agent(Temporal(4, history=8, width=8), "frozen", 91)
        start = deepcopy(agent)
        visits = progression(agent, 7000, count=3, steps=28)
        self.assertEqual(len(visits), 3)
        self.assertTrue(all(row["carried"] == row["fresh"] for row in visits))
        for actual, expected in zip(agent.model.weights, start.model.weights, strict=True):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
