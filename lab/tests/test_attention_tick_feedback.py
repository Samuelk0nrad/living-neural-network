"""Verify exact paired training labels with independent 20 ms replay and scalar scoring."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import latency_training
from lab.continual.attention import streams, tick_feedback
from lab.continual.data import SHAPES
from lab.continual.worlds import FAMILIES, Batch


def _record(init, layout, length):
    """Recreate a small raw stream and measure every tick of its held and zero continuations."""
    n = 8
    sensors, motors = SHAPES[layout]
    raw, actions, endpoints, _ = streams.labelled(init, layout, n, length, independent=True)
    path = np.concatenate((raw, endpoints.reshape(n, -1, sensors)), axis=1)
    ticks = np.empty((n, path.shape[1] - 1, 4, sensors))
    delays = latency_training.delays(init, layout, n, "ends")
    for slot, family in enumerate(FAMILIES):
        rng = np.random.default_rng([init, 30, layout, slot])
        body = Batch(rng, 2, family=family, sensors=sensors, motors=motors, ticks=1)
        rows = slice(2 * slot, 2 * slot + 2)
        delay = delays[rows, None]

        def replay(plant, previous, current, dest, *, rows=rows, delay=delay):
            for tick in range(4):
                plant.step(np.where(tick < delay, previous, current))
                ticks[rows, dest, tick] = plant.observation

        previous = np.zeros((2, motors))
        for t, command in enumerate(actions[rows].swapaxes(0, 1)):
            if t % 4 == 3:
                for j, candidate in enumerate((command, np.zeros_like(command))):
                    branch = deepcopy(body)
                    start = length + (t // 4) * 4 + 2 * j
                    replay(branch, previous, candidate, start)
                    replay(branch, candidate, candidate, start + 1)
            replay(body, previous, command, t)
            previous = command
    return path, actions, ticks


class TickFeedbackTests(unittest.TestCase):
    def assert_bytes(self, a, b):
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        self.assertTrue(a.tobytes() == b.tobytes())

    def test_exact_endpoint_mode_and_tick_rewards_for_all_layouts(self):
        init, n, length = 343, 8, 12
        for layout, (sensors, motors) in enumerate(SHAPES):
            with self.subTest(layout=layout):
                path, actions, ticks = _record(init, layout, length)
                self.assert_bytes(ticks[:, :, -1], path[:, 1:])
                for a in (path, actions, ticks):
                    a.setflags(write=False)
                reference, commands, branches, expected = streams.labelled(init, layout, n, length)
                x, endpoint = tick_feedback.score(init, layout, path, actions, ticks, average=False)
                y, averaged = tick_feedback.score(init, layout, path, actions, ticks, average=True)
                self.assert_bytes(x, y)
                self.assert_bytes(actions, commands)
                self.assert_bytes(x[:, : length + 1], reference)
                self.assert_bytes(x[:, length + 1 :].reshape(branches.shape), branches)
                self.assert_bytes(endpoint, expected)

                # Derive the hidden and reached goals independently of the label functions.
                width = min(sensors, 2)
                shift = np.random.default_rng([init, 611, sensors, motors])
                goals = shift.uniform(-0.55, 0.55, (n, width))
                goals[shift.permutation(n)[: round(n / 3)]] = 0
                reached = np.random.default_rng([init, 940, sensors, motors])
                ids = reached.permutation(n)[: n // 2]
                anchors = reached.integers(1, length + 1, len(ids))
                goals[ids] = path[ids, anchors, :width]
                for i in range(n):
                    for j, records in enumerate(ticks[i]):
                        rewards = []
                        for sample in records:
                            distance = sum((float(sample[k]) - float(goals[i, k])) ** 2 for k in range(width))
                            rewards.append(2 / (1 + distance / 0.6**2) - 1)
                        self.assertAlmostEqual(endpoint[i, j], rewards[-1], places=14)
                        self.assertAlmostEqual(averaged[i, j], sum(rewards) / 4, places=14)
                self.assertTrue(np.all(endpoint[ids, anchors - 1] == 1))
                self.assertTrue(np.any(averaged[ids, anchors - 1] < 1))
                self.assert_bytes(averaged[:, 3:length:4], averaged[:, length::4])

    def test_changing_one_intermediate_branch_frame_changes_only_its_scalar(self):
        path, commands, ticks = _record(45, 2, 8)
        original, rewards = tick_feedback.score(45, 2, path, commands, ticks, average=True)
        ticks[3, 10, 1, 0] += 5.0
        changed, new = tick_feedback.score(45, 2, path, commands, ticks, average=True)
        self.assert_bytes(original, changed)
        np.testing.assert_array_equal(np.argwhere(rewards != new), [[3, 10]])

        def pack(x, labels):
            return streams.pack((x[:, :9], commands, x[:, 9:].reshape(8, 2, 4, 4), labels), 8)

        before, actions, labels = pack(original, rewards)
        after, other, revised = pack(changed, new)
        self.assert_bytes(before, after)
        self.assert_bytes(actions, other)
        np.testing.assert_array_equal(np.argwhere(labels != revised), [[6, 1, 0, 4]])

    def test_constant_frames_and_invalid_alignment(self):
        path, actions, _ = _record(66, 0, 4)
        ticks = np.repeat(path[:, 1:, None, :], 4, axis=2)
        for a, b in zip(
            tick_feedback.score(66, 0, path, actions, ticks, average=True),
            tick_feedback.score(66, 0, path, actions, ticks, average=False),
            strict=True,
        ):
            self.assert_bytes(a, b)
        invalid = ticks.copy()
        invalid[0, 0, 1, 0] = np.nan
        for layout, x, u, frames, average in (
            (0, path[:, :-1], actions, ticks, False),
            (0, path, actions[:, :-1], ticks, True),
            (0, path, actions, ticks[:, :, :3], True),
            (0, path, actions, ticks, 1),
            (1, path, actions, ticks, True),
            (0, path, actions, ticks[:, ::-1], True),
            (0, path, actions, invalid, True),
        ):
            with self.assertRaises(ValueError):
                tick_feedback.score(66, layout, x, u, frames, average=average)
