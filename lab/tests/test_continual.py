"""Tests of the common experiment, including causal controls across body changes."""

import copy
import unittest

import numpy as np

from lab.continual.core import Agent, Temporal, prediction_error, train, transitions
from lab.continual.data import SHAPES, datasets, with_reward
from lab.continual.lifetime import EARLY, lifetime, schedule, standard_bodies
from lab.continual.ports import PortPredictor
from lab.continual.worlds import FAMILIES, HOLDOUT
from lab.transfer.generate import generate
from lab.transfer.model import GRID, Learner, examples
from lab.transfer.train import pretrain


class CommonTests(unittest.TestCase):
    def test_baseline_matches_original_training_and_closed_loop(self):
        obs, actions = generate(np.random.default_rng([9, 1]), 20, 32, vary_delay=True)
        x, u, d = transitions(obs, actions, 8)
        xr, ur, dr = examples(obs, actions)
        np.testing.assert_array_equal(x.reshape(-1, 32), xr)
        np.testing.assert_array_equal(u, ur)
        np.testing.assert_array_equal(d, dr)
        model = Temporal(9)
        train(model, [(x, u, d)], 9)
        original = pretrain(9, 20, vary_delay=True)
        a = Learner(original, horizon=2)
        b = Agent(model, "online", 37)
        b.connect(2, 2)
        for t, (action, change) in enumerate(zip(u[:80], d[:80], strict=True)):
            np.testing.assert_array_equal(a.choose(obs[0, t % 32]), b.choose(obs[0, t % 32], GRID, horizon=2))
            a.observe(action, change)
            b.observe(action, change)
        for w, v in zip(model.weights, original.weights, strict=True):
            np.testing.assert_array_equal(w, v)

    def test_probe_does_not_change_live_state_or_weights(self):
        model = PortPredictor(3, width=8)
        agent = Agent(model, "online", 5)
        agent.connect(4, 2)
        agent.observe(np.ones(2), np.ones(4))
        state = copy.deepcopy(agent)
        agent.imagine(GRID, 4)
        prediction_error(model, (agent.past[None], np.ones((1, 2)), np.zeros((1, 4))))
        np.testing.assert_array_equal(state.past, agent.past)
        self.assertEqual(agent.learning.seen, 1)
        for w, v in zip(state.model.weights, model.weights, strict=True):
            np.testing.assert_array_equal(w, v)

    def test_shape_switch_preserves_optimizer_and_equal_shape_keeps_context(self):
        agent = Agent(PortPredictor(2, width=8), "online", 5)
        agent.connect(4, 2)
        agent.observe(np.ones(2), np.ones(4))
        agent.connect(4, 2)
        self.assertEqual(np.count_nonzero(agent.past), 6)
        weights = [w.copy() for w in agent.model.weights]
        agent.connect(5, 1)
        self.assertFalse(agent.past.any())
        for w, v in zip(weights, agent.model.weights, strict=True):
            np.testing.assert_array_equal(w, v)
        agent.observe(np.ones(1), np.ones(5))
        self.assertEqual(agent.learning.optimizer.steps, 2)
        self.assertEqual(len(agent.learning.rows), 2)

    def test_no_intervention_means_a_tied_no_gap_control(self):
        agent = Agent(Temporal(8), "online", 7)
        bodies = standard_bodies(707)
        before = bodies[1].observation
        rows = lifetime(agent, 7, bodies, route=(0, 0), steps=EARLY + 10)
        self.assertIsNone(rows[0]["no_gap"])
        self.assertEqual(rows[1]["early"], rows[1]["no_gap"])
        self.assertEqual(agent.learning.seen, (EARLY + 10) * 2)
        np.testing.assert_array_equal(before, bodies[1].observation)

    def test_intervening_body_does_not_alter_fork(self):
        # Both routes use the same test stream for visit 2 and the same paused
        # body A, with different disturbances in visit 1.
        def play(middle):
            agent = Agent(Temporal(2), "replay", 44)
            rows = lifetime(agent, 97, standard_bodies(55), route=(0, middle, 0), steps=60)
            self.assertEqual(agent.learning.seen, 180)
            return rows

        one = play(1)
        other = play(2)
        self.assertEqual(one[0], other[0])
        self.assertNotEqual(one[1]["mean"], other[1]["mean"])
        self.assertEqual(one[2]["no_gap"], other[2]["no_gap"])

    def test_schedule_explores_at_birth_and_candidates_are_continuous(self):
        draws = schedule(88, 0, 4, 12, grid=False)
        self.assertTrue(all(x[0] for x in draws[:8]))
        self.assertFalse(all(x[0] for x in schedule(88, 1, 4, 12, grid=False)[:8]))
        for _, _, choices in draws:
            self.assertEqual(choices.shape, (25, 4))
            np.testing.assert_array_equal(choices[1:13], -choices[13:])
            self.assertTrue(np.all(np.abs(choices) <= 1))
            self.assertFalse(np.all(np.isin(choices, GRID)))

    def test_scaling_uses_nested_examples_and_equal_commands(self):
        self.assertNotIn(HOLDOUT, FAMILIES)
        a = datasets(2, 16, pool=64)[0]
        b = datasets(2, 64, pool=64)[0]
        c = datasets(2, 16, pool=64, rich=False, varied=False)[0]
        for x, y in zip(a, b, strict=True):
            selected = y.reshape(4, 16 * 32, -1)[:, : 4 * 32].reshape(x.shape)
            np.testing.assert_array_equal(x, selected)
        np.testing.assert_array_equal(a[1], c[1])
        self.assertFalse(np.array_equal(a[2], c[2]))

    def test_reward_history_is_causal_at_start_and_no_examples_cross_episodes(self):
        obs = np.zeros((2, 5, 2))
        commands = np.ones((2, 4, 1))
        rewards = np.arange(8).reshape((2, 4)) / 10
        past, actions, delta = transitions(with_reward(obs, rewards), commands, 3)
        self.assertFalse(past[0].any() or past[4].any())
        self.assertEqual(delta[4, -1], rewards[1, 0])
        self.assertEqual(past[5, -1, -1], 4)
        self.assertEqual(actions.shape, (8, 1))
        data = datasets(5, 32, shapes=SHAPES, reward=True)
        model = PortPredictor(3, width=8)
        self.assertEqual(train(model, data, 3, epochs=1), 8)
        self.assertTrue(all(np.isfinite(prediction_error(model, batch)) for batch in data))
