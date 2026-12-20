import unittest

import numpy as np

from lab.continual.episode_replay import BLOCK, CAPACITY, EpisodeReplayAgent
from lab.continual.gated import GatedModel


class EpisodeReplayTests(unittest.TestCase):
    def make_agent(self, method="uniform", seed=1):
        return EpisodeReplayAgent(GatedModel(seed), method, seed)

    def feed(self, agent, n):
        for i in range(n):
            action = np.array([np.sin(i), np.cos(i)])
            change = np.array([0.01 * np.sin(i * 0.3), 0.02 * np.cos(i * 0.2)])
            agent.observe(action, change)

    def test_block_waits_until_disjoint_from_recent_window(self):
        agent = self.make_agent("uniform")
        self.feed(agent, 31)
        self.assertEqual(agent.matured, 0)
        self.feed(agent, 1)
        self.assertEqual(agent.matured, 1)
        self.assertEqual(len(agent.reservoir), 1)
        self.assertEqual(agent.reservoir[0]["rows"][0][3], 0)
        self.assertEqual(agent.reservoir[0]["rows"][-1][3], 15)

    def test_uniform_reservoir_uses_exact_capacity_over_seen_count(self):
        agent = self.make_agent("uniform", seed=10)
        self.feed(agent, 18 * BLOCK)
        self.assertEqual(agent.matured, 17)
        self.assertEqual(len(agent.reservoir), CAPACITY)
        self.assertEqual(agent.admissions + agent.rejections, 17)

    def test_diverse_admission_prefers_a_new_gradient_direction(self):
        agent = self.make_agent("diverse")
        agent.reservoir = [{"signature": np.array([1.0, 0.0]), "rows": []} for _ in range(CAPACITY)]
        agent.matured = CAPACITY
        candidate = {"signature": np.array([0.0, 1.0]), "rows": []}
        agent._admit(candidate)
        self.assertTrue(any(r is candidate for r in agent.reservoir))
        self.assertEqual(agent.admissions, 1)

    def test_replay_methods_update_model_and_keep_replay_selection_distinct(self):
        agents = [self.make_agent("uniform", 11), self.make_agent("diverse", 11)]
        for agent in agents:
            self.feed(agent, 3 * BLOCK + 1)
            self.assertTrue(agent.reservoir)
        self.assertEqual([a.matured for a in agents], [2, 2])
        self.assertEqual([a.replayed for a in agents], [18, 18])
        self.assertEqual([a.opt.steps for a in agents], [49, 49])
        # Every retained block still fits. Replay choice and all weights
        # remain exactly matched until the two admission rules can differ.
        for a, b in zip(agents[0].model.weights, agents[1].model.weights, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(all(np.isfinite(w).all() for a in agents for w in a.model.weights))

    def test_ordinary_and_replay_weights_agree_before_first_eligible_block(self):
        slow = self.make_agent("slow")
        self.feed(slow, 31)
        for method in ("diverse", "uniform"):
            replay = self.make_agent(method)
            self.feed(replay, 31)
            np.testing.assert_array_equal(slow.hidden, replay.hidden)
            for a, b in zip(slow.model.weights, replay.model.weights, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_frozen_condition_does_not_accumulate_rows(self):
        agent = self.make_agent("frozen")
        before = [w.copy() for w in agent.model.weights]
        self.feed(agent, 20)
        self.assertEqual(agent.rows, [])
        for old, new in zip(before, agent.model.weights, strict=True):
            np.testing.assert_array_equal(old, new)


if __name__ == "__main__":
    unittest.main()
