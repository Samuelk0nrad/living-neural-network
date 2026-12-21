"""Compatibility, branch physics and observation boundaries in long synthetic visits."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import context, latency_training, rank_training, reached_branches
from lab.continual.attention import streams
from lab.continual.data import SHAPES
from lab.continual.worlds import FAMILIES, Batch


class MemoryStreamTests(unittest.TestCase):
    def assert_identical(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
            self.assertTrue(a.tobytes() == b.tobytes())

    def test_round_six_raw_and_packed_bytes_for_every_layout(self):
        for layout in range(len(SHAPES)):
            delays = latency_training.delays(340, layout, 16, "ends")
            reference = reached_branches.labelled(
                340, layout, 16, 8, variant="future", ticks=4, delay_ticks=delays
            )
            sample = streams.labelled(340, layout, 16)
            self.assert_identical(sample, reference)
            for h in (1, 8, 18, 40):
                expected = rank_training.pack_branches(*reference, h, zero=True)
                self.assert_identical(streams.pack(sample, h), expected)
                rows = np.arange(len(expected[0]), dtype=np.uint32)[::-1]
                self.assert_identical(streams.pack(sample, h, rows=rows), (x[rows] for x in expected))

    def test_independent_goals_preserve_prefixes_for_different_lengths(self):
        obs, actions, ends, scores = streams.labelled(341, 3, 8, 256, independent=True)
        for length in (4, 12, 32, 64, 128):
            shorter = streams.labelled(341, 3, 8, length, independent=True)
            rewards = np.concatenate((scores[:, :length], scores[:, 256 : 256 + length]), axis=1)
            self.assert_identical(
                shorter, (obs[:, : length + 1], actions[:, :length], ends[:, : length // 4], rewards)
            )

    def test_long_branches_replay_one_tick_at_a_time_including_queued_commands(self):
        init, layout, count, length = 342, 2, 8, 256
        sensors, motors = SHAPES[layout]
        obs, commands, endpoints, _ = streams.labelled(init, layout, count, length, independent=True)
        delays = latency_training.delays(init, layout, count, "ends")

        def replay(body, previous, current, delay):
            for tick in range(4):
                body.step(np.where(tick < delay[:, None], previous, current))
            return body.observation

        for slot, family in enumerate(FAMILIES):
            rng = np.random.default_rng([init, 30, layout, slot])
            body = Batch(rng, 2, family=family, sensors=sensors, motors=motors, ticks=1)
            rows = slice(2 * slot, 2 * slot + 2)
            delay = delays[rows]
            np.testing.assert_array_equal(np.sort(delay), [0, 2])
            last = np.zeros((2, motors))
            np.testing.assert_array_equal(obs[rows, 0], body.observation)
            for t, action in enumerate(commands[rows].swapaxes(0, 1)):
                if t in (3, 31, 63, 127, 255):
                    for branch, proposed in enumerate((action, np.zeros_like(action))):
                        copy = deepcopy(body)
                        first = replay(copy, last, proposed, delay)
                        second = replay(copy, proposed, proposed, delay)
                        expected = endpoints[rows, t // 4, 2 * branch : 2 * branch + 2]
                        np.testing.assert_array_equal(expected, np.stack((first, second), axis=1))
                np.testing.assert_array_equal(obs[rows, t + 1], replay(body, last, action, delay))
                last = action

    def test_one_goal_per_visit_scored_on_both_branches_and_the_original_path(self):
        init, n, length = 343, 16, 64
        for layout in (0, 3):
            sensors, motors = SHAPES[layout]
            k = min(2, sensors)
            obs, actions, ends, rewards = streams.labelled(init, layout, n, length, independent=True)
            raw = np.concatenate((obs, ends.reshape(n, -1, sensors)), axis=1)
            rng = np.random.default_rng([init, 611, sensors, motors])
            goal = rng.uniform(-0.55, 0.55, (n, 1, k))
            goal[rng.permutation(n)[: round(n / 3)]] = 0

            def score(readings, target):
                return 2 / (1 + np.sum((readings[:, 1:, :k] - target) ** 2, axis=-1) / 0.6**2) - 1

            np.testing.assert_array_equal(rewards, score(raw, goal))
            path, actual, forks, scores = streams.labelled(init, layout, n, length)
            np.testing.assert_array_equal(actions, actual)
            rng = np.random.default_rng([init, 940, sensors, motors])
            ids = rng.permutation(n)[: n // 2]
            anchor = rng.integers(1, length + 1, len(ids))
            raw[ids, :, :k] -= obs[ids, anchor, :k][:, None]
            goal[ids] = 0
            np.testing.assert_array_equal(path, raw[:, : length + 1])
            np.testing.assert_array_equal(forks, raw[:, length + 1 :].reshape(ends.shape))
            np.testing.assert_array_equal(scores, score(raw, goal))
            np.testing.assert_array_equal(scores[ids, anchor - 1], 1)

    def test_long_windows_match_completed_transitions_without_crossing_visits(self):
        arrays = streams.labelled(344, 1, 8, 256)
        obs, actions, ends, scores = arrays
        h = 128
        packed, pair, target = streams.pack(arrays, h)
        windows, commands, _ = context.examples(obs, actions, scores[:, :256], h)
        np.testing.assert_array_equal(packed, windows[3::4])
        np.testing.assert_array_equal(pair[:, 0], commands[3::4])
        np.testing.assert_array_equal(pair[:, 1], 0)
        valid = packed[:, :-1, -1].sum(axis=1).reshape(8, -1)
        np.testing.assert_array_equal(valid, np.tile(np.minimum(h, np.arange(3, 256, 4)), (8, 1)))
        np.testing.assert_array_equal(target[..., -1], scores[:, 256:].reshape(-1, 2, 2))
        origin = obs[:, 3:256:4].reshape(-1, 1, 1, obs.shape[-1])
        measured = ends.reshape(-1, 2, 2, obs.shape[-1])
        np.testing.assert_allclose(origin + target[..., :-1].cumsum(axis=2), measured, atol=1e-14, rtol=0)
        rows = [511, 0, 63, 64, 63, 300]
        self.assert_identical(streams.pack(arrays, h, rows=rows), (x[rows] for x in (packed, pair, target)))

    def test_future_and_forks_cannot_change_inputs_for_a_fixed_goal(self):
        arrays = streams.labelled(345, 2, 8, 128, independent=True)
        obs, actions, ends, rewards = arrays
        rows = [15, 47, 79]  # Prefix of 63 commands, in three distinct visits.
        original, commands, targets = streams.pack(arrays, 64, rows=rows)
        obs[:, 64:] += 1
        actions[:, 64:] *= -1
        rewards[:, 63:] += 2
        ends[:] += 3
        changed, proposed, labels = streams.pack(arrays, 64, rows=rows)
        self.assert_identical((original, commands), (changed, proposed))
        self.assertFalse(np.array_equal(targets, labels))

    def test_reject_incomplete_or_ambiguous_data(self):
        for layout, n, length in ((-1, 8, 32), (4, 8, 32), (1, 12, 32), (1, 8, 0), (1, 8, 62), (1, 8, 4.0)):
            with self.assertRaises(ValueError):
                streams.labelled(340, layout, n, length)
        arrays = streams.labelled(340, 0, 8, 4)
        for index in range(len(arrays)):
            broken = list(arrays)
            broken[index] = broken[index][:, :-1]
            with self.assertRaises(ValueError):
                streams.pack(broken, 8)
        for h, rows in ((0, None), (2.5, None), (True, None), (1, [8]), (1, [-1]), (1, [1.0])):
            with self.assertRaises(ValueError):
                streams.pack(arrays, h, rows=rows)
