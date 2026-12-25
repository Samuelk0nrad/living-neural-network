"""Verify the reversal at the cable and the independent steady flight reference."""

import hashlib
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import flight, policy, streaming
from lab.continual.loop import flight_reversal as reversal


class Prefix:
    windows = ()

    def __init__(self):
        self.digest = hashlib.sha256()

    def observe(self, step, first, second, mean, calls):
        for row in (first, second, mean):
            self.digest.update(np.asarray(row, dtype="<f8").tobytes())


class FlightReversalTest(TestCase):
    def test_equal_cycle_averages_cannot_hide_different_receipts(self):
        tapes = (np.zeros((250, 1)), np.zeros((1, 1000), bool), np.ones(32, np.uint8))
        with (
            patch.object(reversal, "_visit", side_effect=[(*tapes, b"a"), (*tapes, b"b")]),
            self.assertRaisesRegex(ValueError, "40 ms"),
        ):
            reversal.measure(object(), [401], 40)

    def test_native_flight_and_independent_digest(self):
        rng = np.random.default_rng(952)

        def draw(*shape):
            return rng.uniform(-0.2, 0.2, shape).astype(np.float32)

        net = policy.Weights(draw(6, 17), draw(6), draw(8, 3), draw(8), attention=True, change=40.0)
        seeds = list(range(8920500, 8920503))
        for delay in (0, 40):
            with self.subTest(delay=delay):
                data = reversal.measure(net, seeds, delay)
                reversal.check(**data)
                scores = reversal.outcomes(data["frames"], data["events"])
                self.assertEqual(scores.shape, (2, len(seeds), 6))
                self.assertEqual(scores.dtype, np.float64)
                original, events = flight.measure("parent", net, seeds, delay)
                self.assertEqual(scores[0, :, 5].tobytes(), original[:, 0, 0].tobytes())
                np.testing.assert_array_equal(data["events"][0], events[:, :1000])
                self.assertFalse(np.array_equal(data["frames"][0, 125:], data["frames"][1, 125:]))
                trace = Prefix()
                schedule = np.full((125, len(seeds)), 2)
                streaming.rollout(net, flight.BODY, seeds, delay, length=125, schedule=schedule, trace=trace)
                self.assertEqual(data["prefix"][0].tobytes(), trace.digest.digest())

    def test_queued_command_at_switch_is_reversed_but_pending_stays_raw(self):
        before = np.array([0.25, -0.5])
        now = np.array([-0.75, 0.125])
        after = np.array([0.75, -0.875])
        for delay in (0, 40):
            with self.subTest(delay=delay):
                v = reversal._Switched(8920510)
                v.ticks = 498
                with patch.object(v.body, "step", wraps=v.body.step) as step:
                    v.move(before.copy(), delay)
                    self.assertEqual(v.ticks, 500)
                    np.testing.assert_array_equal(step.call_args.args[0], np.zeros(2) if delay else before)
                    np.testing.assert_array_equal(v.pending, before)
                    v.move(now.copy(), delay)
                    np.testing.assert_array_equal(step.call_args.args[0], -before if delay else -now)
                    np.testing.assert_array_equal(v.pending, now)
                    v.move(after.copy(), delay)
                    np.testing.assert_array_equal(step.call_args.args[0], -now if delay else -after)
                    np.testing.assert_array_equal(v.pending, after)

    def test_outcome_boundaries(self):
        self.assertEqual(reversal.MODES, ("steady", "switched"))
        self.assertEqual(reversal.FIELDS, ("early", "late", "crashes", "clear10", "clear20", "reward"))
        frames = np.full((2, 250, 3), -1.0)
        frames[1, 125:150, 2] = 0.25
        frames[1, 150:, 2] = 0.75
        events = np.zeros((2, 3, 1000), dtype=bool)
        events[:, 0, 499] = True
        events[1, 1, [500, 999]] = True
        scores = reversal.outcomes(frames, events)
        np.testing.assert_array_equal(scores[:, 0, 2:5], [[0, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(scores[:, 1, 2:5], [[0, 1, 1], [2, 1, 0]])
        np.testing.assert_array_equal(scores[1, 2], [0.25, 0.65, 0, 1, 1, -0.175])

    def test_invalid_or_unpaired_tapes(self):
        frames = np.zeros((2, 250, 1))
        events = np.zeros((2, 1, 1000), dtype=bool)
        prefix = np.tile(np.arange(32, dtype=np.uint8), (2, 1))
        reversal.check(frames, events, prefix)
        for index, value in (
            (0, frames.astype(np.float32)),
            (0, frames[:, :-1]),
            (1, events.astype(np.uint8)),
            (1, events[..., :-1]),
            (2, prefix.astype(np.int64)),
            (2, prefix[:, :-1]),
            (2, np.zeros_like(prefix)),
        ):
            rows = [frames, events, prefix]
            rows[index] = value
            with self.assertRaises(ValueError):
                reversal.check(*rows)
        for index, position, value in (
            (0, (1, 124, 0), -0.0),
            (0, (0, 249, 0), np.nan),
            (1, (0, 0, 499), True),
            (1, (1, 0, [500, 550]), True),
            (2, (0, 31), 0),
        ):
            rows = [frames.copy(), events.copy(), prefix.copy()]
            rows[index][position] = value
            with self.assertRaises(ValueError):
                reversal.check(*rows)

    def test_invalid_conditions(self):
        for seeds, delay in (([3], 20), ([3], False), ([3], 40.0), ([], 0), ([3, 3], 0), ([True], 0), ([-3], 0)):
            with self.assertRaises(ValueError):
                reversal.measure(object(), seeds, delay)
