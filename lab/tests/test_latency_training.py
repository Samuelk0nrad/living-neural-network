"""Verify delayed training against independent, single-tick synthetic replays."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import (
    interval_training,
    latency_training,
    rank_training,
    reached_branches,
)
from lab.continual.data import LENGTH, SHAPES
from lab.continual.worlds import FAMILIES, Batch


class LatencyTrainingTests(unittest.TestCase):
    def test_stratified_mixtures_keep_a_common_order_within_each_family(self):
        for layout in range(len(SHAPES)):
            draws = {}
            for name, mix in latency_training.MIXES.items():
                delay = latency_training.delays(330, layout, 32, name)
                draws[name] = delay
                for block in delay.reshape(len(FAMILIES), -1):
                    expected = np.repeat(np.arange(3), np.array(mix) * (len(block) // sum(mix)))
                    np.testing.assert_array_equal(np.sort(block), expected)
            self.assertTrue((draws["light"] <= draws["mixed"]).all())
            self.assertTrue((draws["mixed"] <= draws["heavy"]).all())

    def test_forks_inherit_the_last_command_and_do_not_change_the_main_trajectory(self):
        # Replay each generated command as four individual motor inputs. Row
        # zero applies it now, row one waits one tick, row two waits two.
        def replay(body, last, action):
            body.step(np.stack((action[0], last[1], last[2])))
            body.step(np.stack((action[0], action[1], last[2])))
            body.step(action)
            body.step(action)
            return body.observation

        sensors, motors = SHAPES[2]
        for slot, family in enumerate(FAMILIES):
            rng = np.random.default_rng([330, 30, 2, slot])
            body = Batch(rng, 3, family=family, sensors=sensors, motors=motors, ticks=1)
            commands = rng.uniform(-1, 1, (LENGTH, 3, motors))
            seen, sent, endpoints = rank_training.collect(330, 2, slot, 3, zero=True, ticks=4, delay_ticks=[0, 1, 2])
            np.testing.assert_array_equal(seen[:, 0], body.observation)
            np.testing.assert_array_equal(sent, commands.swapaxes(0, 1))
            last = np.zeros_like(commands[0])
            for t, action in enumerate(commands):
                if t in rank_training.PREFIXES:
                    expected = []
                    for held in (action, np.zeros_like(action)):
                        fork = deepcopy(body)
                        expected.append(replay(fork, last, held))
                        expected.append(replay(fork, held, held))
                    np.testing.assert_array_equal(endpoints[:, t // rank_training.STRIDE], np.stack(expected, axis=1))
                np.testing.assert_array_equal(seen[:, t + 1], replay(body, last, action))
                last = action

    def test_mixed_episodes_keep_the_same_goal_transforms_and_labels_as_single_delay_replays(self):
        delays = latency_training.delays(331, 1, 16, "mixed")

        def labelled(values):
            return reached_branches.labelled(331, 1, 16, 8, variant="future", ticks=4, delay_ticks=values)

        mixed = labelled(delays)
        for d in range(3):
            single = labelled(np.full_like(delays, d))
            rows = delays == d
            for actual, expected in zip(mixed, single, strict=True):
                np.testing.assert_array_equal(actual[rows], expected[rows])

    def test_clean_controls_reproduce_both_interval_fits_exactly(self):
        for ticks in (4, 5):
            base, steps = interval_training.fit(332, (ticks,), episodes=16, epochs=1)
            clean, updates = latency_training.fit(332, "clean", ticks=ticks, episodes=16, epochs=1)
            self.assertEqual(steps, updates)
            self.assertEqual(sum(w.size for w in clean.weights), 4058)
            for before, after in zip(base.weights, clean.weights, strict=True):
                np.testing.assert_array_equal(before, after)

    def test_invalid_profiles_and_incomplete_mixtures_are_rejected(self):
        for delay in ([0], [1, -1], [4, 0], [1.0, 0], [True, False], [[1], [0]]):
            with self.assertRaises(ValueError):
                Batch(np.random.default_rng(330), 2, family=FAMILIES[0], ticks=4, delay_ticks=delay)
        with self.assertRaises(ValueError):
            reached_branches.labelled(330, 1, 16, 8, variant="future", ticks=4, delay_ticks=[1])
        for name, size in (("bad", 16), ("mixed", 16), ("clean", 15)):
            with self.assertRaises(ValueError):
                latency_training.fit(330, name, episodes=size, epochs=1)
