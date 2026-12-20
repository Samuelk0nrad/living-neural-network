import unittest
from copy import deepcopy

import numpy as np

from lab.continual.core import Agent, Temporal
from lab.continual.lifetime import schedule, visit_body
from lab.continual.progression import progression
from lab.transfer.heldout import Trial


class ProgressionTests(unittest.TestCase):
    def agent(self, method="online"):
        return Agent(Temporal(4), method, 91)

    def test_first_visit_is_exact_and_warmup_is_matched(self):
        agent = self.agent("frozen")
        fresh = deepcopy(agent)
        draws = schedule(7000, 0, 2, 8, grid=True)
        visit_body(agent, Trial("arm", 7000), draws, horizon=2, reward=False, last_reward=0.0)
        visit_body(fresh, Trial("arm", 7000), draws, horizon=2, reward=False, last_reward=0.0)
        self.assertEqual(agent.past.shape, (8, 4))
        np.testing.assert_array_equal(agent.past, fresh.past)

        agent = self.agent()
        rows = progression(agent, 7000, count=2, steps=12)
        first = rows[0]
        self.assertEqual(first["body"], "arm")
        self.assertEqual(first["seed"], 7000)
        self.assertEqual(first["carried"], first["fresh"])

    def test_order_and_body_seeds_are_balanced(self):
        rows = progression(self.agent("frozen"), 7001, count=6, steps=8)
        self.assertEqual(
            [row["body"] for row in rows], ["delayed_arm", "arm", "delayed_arm", "arm", "delayed_arm", "arm"]
        )
        self.assertEqual([row["seed"] for row in rows], [7001 + 100_000 * i for i in range(6)])

    def test_adaptive_runs_are_deterministic_without_fresh_copy_feedback(self):
        agent = self.agent("adaptive")
        start = deepcopy(agent)
        first = progression(agent, 7003, count=3, steps=10)
        second = progression(deepcopy(start), 7003, count=3, steps=10)
        self.assertEqual(first, second)
        for actual, expected in zip(agent.model.weights, start.model.weights, strict=True):
            self.assertTrue(np.isfinite(actual).all())
            self.assertFalse(np.array_equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
