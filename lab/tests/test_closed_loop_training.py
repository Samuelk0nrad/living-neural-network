"""Verify that the data collector acts like the frozen controller and trains on real branches."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, reached_branches, selection
from lab.continual import closed_loop_training as closed
from lab.continual.context import ContextAgent
from lab.continual.data import LENGTH, SHAPES
from lab.continual.goals import _score
from lab.continual.worlds import FAMILIES, Batch


class ClosedLoopTests(unittest.TestCase):
    def setUp(self):
        self.net = balanced.BalancedProbe(39, "motion", True)
        self.actor = selection.configure(self.net, "p0.001")
        self.rng = np.random.default_rng(42)

    def test_batch_matches_all_scalar_scores_with_empty_partial_and_full_memory(self):
        for sensors, motors in SHAPES:
            history = self.actor.history
            n = history + 1
            past = self.rng.normal(size=(n, history, sensors + motors))
            memory = self.rng.normal(size=(n, history, sensors + 2))
            valid = np.arange(history)[None, :] >= np.arange(n)[:, None]
            memory *= valid[..., None]
            memory[..., -1] = valid
            options = self.rng.uniform(-1, 1, (n, 25, motors))
            readings = self.rng.normal(size=(n, sensors))
            forecasts = closed.forecasts(self.actor, past, memory, readings, options)
            for i in range(n):
                agent = ContextAgent(self.actor, "frozen", i)
                agent.connect(sensors + 1, motors)
                agent.past, agent.memory = past[i].copy(), memory[i].copy()
                before = np.append(readings[i], 0)
                scalar = agent.forecasts(before, options[i], horizon=2)
                np.testing.assert_allclose(forecasts[i], scalar, rtol=1e-10, atol=1e-10)
                choice = agent.choose(before, options[i], horizon=2)
                np.testing.assert_array_equal(options[i, forecasts[i].sum(axis=1).argmax()], choice)
        with self.assertRaises(ValueError):
            closed.forecasts(selection.configure(self.net, "slope"), past, memory, readings, options)

    def test_every_action_and_branch_replay_on_independent_physics(self):
        seed, count = 71, 2
        for shape, (sensors, motors) in enumerate(SHAPES):
            slot = shape
            shift = self.rng.uniform(-0.3, 0.3, (count, sensors))
            hidden = self.rng.uniform(-0.5, 0.5, (count, min(sensors, 2)))
            x, actions, probes, ends = closed.collect(self.actor, seed, shape, slot, shift, hidden)
            body = Batch(
                np.random.default_rng([seed, 30, shape, slot]),
                count,
                family=FAMILIES[slot],
                sensors=sensors,
                motors=motors,
            )
            agent = ContextAgent(self.actor, "frozen", seed)
            agent.connect(sensors + 1, motors)
            rng = np.random.default_rng([seed, 1731, shape, slot])
            before = np.append(x[0, 0], 0)
            point = 0
            for t in range(LENGTH):
                np.testing.assert_array_equal(x[:, t], body.observation - shift)
                samples = rng.uniform(-1, 1, (count, 12, motors))
                menu = np.concatenate((np.zeros((1, motors)), samples[0], -samples[0]))
                action = agent.choose(before, menu, horizon=2)
                np.testing.assert_array_equal(action, actions[0, t])
                if t in closed.rank_training.PREFIXES:
                    u = rng.uniform(-1, 1, (count, motors))
                    np.testing.assert_array_equal(u, probes[:, point])
                    for j, command in enumerate((actions[:, t], np.zeros_like(u), u)):
                        fork = deepcopy(body)
                        for k in range(2):
                            fork.step(command)
                            np.testing.assert_array_equal(fork.observation - shift, ends[:, point, 2 * j + k])
                    point += 1
                body.step(actions[:, t])
                y = body.observation - shift
                after = np.append(y[0], _score(y, hidden)[0])
                agent.observe(action, after - before, before=before)
                before = after
            np.testing.assert_array_equal(x[:, -1], body.observation - shift)

    def test_random_control_matches_original_relabeling_and_probes_match_exactly(self):
        for shape in range(len(SHAPES)):
            data = closed.dataset(self.actor, 73, shape, 8)
            expected = reached_branches.dataset(73, shape, 8, self.net.history, variant="future", zero=True)
            for x, y in zip(expected, data["random"], strict=True):
                np.testing.assert_array_equal(x, y)
            matched = closed.matched_random(73, shape, data["probe"][1], self.net.history)
            np.testing.assert_array_equal(matched[0], expected[0])
            np.testing.assert_array_equal(matched[1], data["probe"][1])
            np.testing.assert_array_equal(matched[2][:, 1], expected[2][:, 1])
            self.assertFalse(np.array_equal(matched[2][:, 0], expected[2][:, 0]))
            # A counterfactual query never overwrites the command in later histories.
            for key in ("probe", "contest"):
                np.testing.assert_array_equal(data["chosen"][0], data[key][0])
            for col in (1, 2):
                np.testing.assert_array_equal(data["contest"][col][:, 0], data["chosen"][col][:, 0])
                np.testing.assert_array_equal(data["contest"][col][:, 1], data["probe"][col][:, 0])
                np.testing.assert_array_equal(data["chosen"][col][:, 1], data["probe"][col][:, 1])

    def test_hard_examples_and_mixing_keep_intact_command_label_pairs(self):
        data = closed.dataset(self.actor, 82, 2, 8)
        packed, query, target = closed.hard_pairs(self.actor, data)
        self.assertIs(packed, data["chosen"][0])
        options = list(closed.BRANCHES)
        for i in range(len(query)):
            self.assertTrue(
                any(
                    np.array_equal(query[i], data[k][1][i]) and np.array_equal(target[i], data[k][2][i])
                    for k in options
                )
            )
        (mixed,) = closed.mix([data], 15, ("probe", "chosen"))
        for key in ("probe", "chosen"):
            chosen = (mixed[1] == data[key][1]).all(axis=(1, 2))
            self.assertEqual(chosen.sum(), len(query) // 2)
            for a, b in zip(mixed, data[key], strict=True):
                np.testing.assert_array_equal(a[chosen], b[chosen])

    def test_continuation_does_not_mutate_starting_weights_or_read_evaluation_bodies(self):
        saved = deepcopy(self.net.weights)
        with (
            patch.object(closed, "reference", return_value=self.net),
            patch.object(closed.screen, "body", side_effect=AssertionError("Evaluation data entered training")),
        ):
            model, updates = closed.fit(17, rounds=2, episodes=16)
        self.assertEqual(updates, 16)
        self.assertEqual(sum(w.size for w in model.weights), 4058)
        self.assertEqual(model.penalty, 0.01)
        self.assertEqual(selection.configure(model, closed.CALIBRATION).penalty, 0.001)
        for old, new in zip(saved, self.net.weights, strict=True):
            np.testing.assert_array_equal(old, new)
        self.assertTrue(any(np.any(old != new) for old, new in zip(saved, model.weights, strict=True)))
        with self.assertRaises(ValueError):
            closed.fit(17, rounds=0)
        with self.assertRaises(ValueError):
            closed.experience(self.net, 17, episodes=20)
        with self.assertRaises(ValueError):
            closed.measure(17)
