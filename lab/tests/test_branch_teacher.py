"""Cross-check batched one-action interventions against independent sequential visits."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import branch_teacher as study
from lab.continual import closed_loop_training as closed
from lab.continual import (
    control_selection,
    latency_training,
    rank_training,
    reached_branches,
    replanning_audit,
    screen,
)
from lab.continual.context import ContextAgent
from lab.continual.data import LENGTH, SHAPES
from lab.continual.goals import _score
from lab.continual.worlds import FAMILIES, Batch


class BranchTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = replanning_audit.load(460)
        cls.seed, cls.layout, cls.episodes = 340, 2, 8
        cls.weights = [w.copy() for w in cls.net.weights]
        with patch.object(screen, "body", side_effect=AssertionError("Evaluation physics entered training")):
            cls.result = study.dataset(cls.net, cls.seed, cls.layout, cls.episodes)

    def test_examples_are_byte_identical_and_positions_cover_all_forks(self):
        for layout in range(len(SHAPES)):
            schedule = study.positions(self.seed, layout)
            self.assertEqual(schedule.shape, (4, 2))
            np.testing.assert_array_equal(np.sort(schedule.ravel()), np.arange(8))
            np.testing.assert_array_equal(study.positions(self.seed, layout), schedule)
        base, mask, returns, random = self.result
        delays = latency_training.delays(self.seed, self.layout, self.episodes, "ends")
        original = reached_branches.labelled(
            self.seed, self.layout, self.episodes, self.net.history, variant="future", ticks=4, delay_ticks=delays
        )
        expected = rank_training.pack_branches(*original, self.net.history, zero=True)
        for actual, reference in zip(base, expected, strict=True):
            self.assertEqual((actual.shape, actual.dtype), (reference.shape, reference.dtype))
            self.assertEqual(actual.tobytes(), reference.tobytes())
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(mask.shape, (self.episodes * 8,))
        self.assertEqual(mask.sum(), self.episodes * 2)
        for slot, times in enumerate(study.positions(self.seed, self.layout)):
            block = mask.reshape(4, -1, 8)[slot]
            for row in block:
                np.testing.assert_array_equal(np.flatnonzero(row), times)
        for scores in (returns, random):
            self.assertEqual(scores.shape, (self.episodes * 8, 3, 2))
            np.testing.assert_array_equal(scores[~mask], 0)
            self.assertTrue(np.all(np.abs(scores[mask]) <= 1))
            self.assertTrue(np.any(scores[mask, 0] != scores[mask, 1]))
        self.assertFalse(np.array_equal(returns, random))
        for before, after in zip(self.weights, self.net.weights, strict=True):
            self.assertEqual(before.tobytes(), after.tobytes())

    def test_independent_menus_have_the_deployed_radius_and_parity(self):
        count, layout, slot, index = 3, self.layout, 1, 6
        motors = SHAPES[layout][1]
        previous = []
        for stream in range(3):
            rng = np.random.default_rng([self.seed, 2772, layout, slot, index, stream])
            future = list(study.menus(self.seed, layout, slot, index, stream, count))
            self.assertEqual(len(future), 14)
            for i, (options, random) in enumerate(future):
                pairs = 9 + i % 2
                x = rng.uniform(-1, 1, (count, pairs, motors))
                np.testing.assert_array_equal(random, x[:, 0])
                for j in range(count):
                    menu = np.concatenate((np.zeros((1, motors)), x[j], -x[j]))
                    expected = control_selection.transform(menu, "radius-square")
                    np.testing.assert_array_equal(options[j], expected)
            draws = np.stack([r for _, r in future])
            for old in previous:
                self.assertFalse(np.array_equal(old, draws))
            previous.append(draws)

    def test_actor_choices_never_enter_the_random_control_or_the_packed_labels(self):
        def all_tied(net, past, memory, readings, candidates):
            return np.zeros((*candidates.shape[:2], 2))

        with patch.object(closed, "forecasts", side_effect=all_tied):
            for layout in range(len(SHAPES)):
                base, mask, returns, control = study.dataset(self.net, self.seed, layout, self.episodes)
                delays = latency_training.delays(self.seed, layout, self.episodes, "ends")
                labels = reached_branches.labelled(
                    self.seed, layout, self.episodes, self.net.history, variant="future", ticks=4, delay_ticks=delays
                )
                expected = rank_training.pack_branches(*labels, self.net.history, zero=True)
                for actual, old in zip(base, expected, strict=True):
                    self.assertEqual(actual.tobytes(), old.tobytes())
                # With all scores tied, zero wins every menu and the streams
                # agree. The independent random controls should still differ.
                np.testing.assert_array_equal(returns[mask, 0], returns[mask, 1])
                self.assertFalse(np.array_equal(control[mask, 0], control[mask, 1]))
                if layout == self.layout:
                    np.testing.assert_array_equal(control, self.result[3])
                    self.assertFalse(np.array_equal(returns, self.result[2]))

    def test_scalar_actor_and_common_random_replay_from_the_entire_prefix(self):
        # Reconstruct the physical state before each selected fork independently.
        # Each family has one ordinary and one delayed episode. The first and last
        # forks exercise both partially filled memory and effects past command 32.
        init, layout, count = self.seed, self.layout, self.episodes
        sensors, motors = SHAPES[layout]
        n = count // len(FAMILIES)
        base, mask, returns, control = self.result
        delays = np.split(latency_training.delays(init, layout, count, "ends"), len(FAMILIES))
        paths = []
        for slot, d in enumerate(delays):
            path, _, _ = rank_training.collect(init, layout, slot, n, zero=True, ticks=4, delay_ticks=d)
            paths.append(path)
        shifts, targets = closed.goals(init, np.concatenate(paths), motors)
        for slot, family in enumerate(FAMILIES):
            rng = np.random.default_rng([init, 30, layout, slot])
            body = Batch(rng, n, family=family, sensors=sensors, motors=motors, ticks=4, delay_ticks=delays[slot])
            actions = rng.uniform(-1, 1, (LENGTH, n, motors))
            group = slice(slot * n, (slot + 1) * n)
            shift, target = shifts[group], targets[group]
            agents = [ContextAgent(self.net, "frozen", init) for _ in range(n)]
            for agent in agents:
                agent.connect(sensors + 1, motors)
            before = np.column_stack((body.observation - shift, np.zeros(n)))

            def advance(world, actors, obs, action, shift=shift, target=target):
                world.step(action)
                y = world.observation - shift
                after = np.column_stack((y, _score(y, target)))
                for j, agent in enumerate(actors):
                    agent.observe(action[j], after[j] - obs[j], before=obs[j])
                return after

            for t, executed in enumerate(actions):
                index = t // 4
                rows = np.arange(group.start, group.stop) * 8 + index
                if t % 4 == 3 and mask[rows[0]]:
                    for branch, first in enumerate((executed, np.zeros_like(executed))):
                        np.testing.assert_array_equal(first, base[1][rows, branch])
                        # Test all windows, and all three streams on the first and last.
                        for stream in range(3 if index in (0, 7) else 1):
                            world, random_world = deepcopy(body), deepcopy(body)
                            actors = deepcopy(agents)
                            obs = advance(world, actors, before, first)
                            random_world.step(first)
                            np.testing.assert_array_equal(obs[:, -1], base[2][rows, branch, 0, -1])
                            scores = [obs[:, -1]]
                            random_scores = [obs[:, -1]]
                            for menu, raw in study.menus(init, layout, slot, index, stream, n):
                                chosen = np.stack([a.choose(obs[j], menu[j], horizon=2) for j, a in enumerate(actors)])
                                obs = advance(world, actors, obs, chosen)
                                scores.append(obs[:, -1])
                                random_world.step(raw)
                                random_scores.append(_score(random_world.observation - shift, target))
                            np.testing.assert_array_equal(np.mean(scores, axis=0), returns[rows, stream, branch])
                            np.testing.assert_array_equal(np.mean(random_scores, axis=0), control[rows, stream, branch])
                before = advance(body, agents, before, executed)

    def test_forks_reuse_first_endpoints_and_keep_pending_commands(self):
        delays = np.array([0, 2])
        calls = 0

        def step(world, action):
            nonlocal calls
            calls += 1
            return original(world, action)

        original = Batch.step
        with patch.object(Batch, "step", step):
            data, saved = study.collect(self.seed, self.layout, 0, delays, (0, 7))
        self.assertEqual(calls, LENGTH + 8 * 3)
        for i, worlds in saved.items():
            first = data[1][:, rank_training.PREFIXES[i]]
            for body, action in zip(worlds, (first, np.zeros_like(first)), strict=True):
                np.testing.assert_array_equal(body._pending, np.matvec(body._axes, body._gain * action))
                np.testing.assert_array_equal(body._delay[:, 0], delays)
            self.assertFalse(np.shares_memory(worlds[0]._pending, worlds[1]._pending))

    def test_bad_timing_or_uncalibrated_teacher_is_rejected(self):
        with self.assertRaises(ValueError):
            study.dataset(self.net, self.seed, self.layout, 7)
        other = deepcopy(self.net)
        other.penalty = 0.01
        with self.assertRaises(ValueError):
            study.dataset(other, self.seed, self.layout, 8)
