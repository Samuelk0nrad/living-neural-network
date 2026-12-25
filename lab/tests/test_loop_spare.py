"""Spare recurrent calls learn from the issued action and cannot change the motor clock."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import between, policy, spare
from lab.tests.test_loop_allocation import net


class Spare(TestCase):
    seeds = (62, 18, 904, 23)

    def test_only_active_lives_use_the_actual_command_and_next_private_logit(self):
        agent = policy.Stream(net(7), 3, 2, self.seeds)
        agent.receive(np.arange(12).reshape(4, 3) / 12, [0.23, -0.5, 0.1, 0.82], price=0.25)
        agent.issue(np.array([[0.8, -0.2], [1, 1], [1, -1], [-1, -1]]))
        agent.out[..., 4] = 0.0
        original = {k: getattr(agent, k).copy() for k in ("noise", "u", "proposal", "x", "r", "out", "h")}
        touched = []
        trial = agent._trial

        def private(command, rows):
            np.testing.assert_array_equal(command, original["u"][rows])
            touched.append(rows.tolist())
            state, out = trial(command, rows)
            # At the first private readout row 3 wants more, row 1 is done.
            out[..., 4] = np.where(rows == 3, 50.0, -50.0)[:, None, None] if len(touched) == 1 else -50.0
            return state, out

        uniforms = np.array([[0.9, 0.2, 0.5, 0.3], [0.1, 0.1, 0.1, 0.9], [0.1] * 4])
        with patch.object(agent, "_trial", side_effect=private):
            counts = spare.write(agent, uniforms)
        self.assertEqual(touched, [[1, 3], [3]])
        np.testing.assert_array_equal(counts, [0, 1, 0, 2])
        np.testing.assert_array_equal(agent.calls, 1 + counts)
        expected = original.pop("h")
        for key, before in original.items():
            np.testing.assert_array_equal(getattr(agent, key), before)
        for rows in touched:
            expected[rows], _ = agent.net.advance(
                expected[rows],
                agent.x[rows],
                np.zeros_like(agent.x[rows]),
                agent.r[rows],
                np.zeros_like(agent.r[rows]),
                agent.u[rows],
                agent.noise[rows],
                0.0,
                0.25,
            )
        np.testing.assert_array_equal(agent.h, expected)

    def test_fixed_and_variable_schedules_match_the_existing_physical_clock(self):
        weights = net(12)
        cycles = 13
        for lag in (0, 40):
            for key in between.SCHEDULES:
                reference, _ = between.visit(weights, "polar", self.seeds, lag, key, cycles=cycles)
                plan = between.schedule(key, self.seeds, cycles).reshape(2 * cycles, -1)
                actual, used = spare.visit(weights, "polar", self.seeds, lag, cap=4, cycles=cycles, override=plan)
                np.testing.assert_array_equal(reference, actual)
                np.testing.assert_array_equal(plan, used)

    def test_random_draws_keep_a_common_prefix_at_each_depth_and_at_each_price(self):
        zero = policy.Weights(*(np.zeros_like(v) for v in net(43).arrays))
        cycles = 29
        raw = np.stack([np.random.default_rng([s, 120903]).random((2 * cycles, 8)) for s in self.seeds], -1)
        np.testing.assert_array_equal(raw, spare.draws(self.seeds, cycles))
        results = spare.extrapolate(zero, "cartpole", self.seeds, 40, cycles=cycles)
        self.assertEqual(tuple(results), tuple(spare.EXTRA))
        for key, (scores, counts) in results.items():
            cap, _ = spare.EXTRA[key]
            expected = (raw[:, :cap] < 0.5).cumprod(axis=1).sum(1)
            np.testing.assert_array_equal(counts, expected)
            np.testing.assert_array_equal(scores[:, 3], 2 + expected.sum(0) / cycles)
        np.testing.assert_array_equal(results["free"][1], results["costly"][1])
        self.assertGreater(int(results["cap8"][1].max()), 4)

    def test_price_reaches_every_request_and_availability_only_limits_depth(self):
        # A one-feature fixture requests another update only under the cheap tariff.
        mix = np.zeros((2, 11), dtype=np.float32)
        mix[0, -1] = -4
        read = np.zeros((8, 1), dtype=np.float32)
        read[4] = 100
        w = policy.Weights(mix, np.array([2, 10], dtype=np.float32), read, np.zeros(8, dtype=np.float32))
        outputs = spare.extrapolate(w, "cartpole", self.seeds, 40, cycles=3)
        for key, (scores, actual) in outputs.items():
            depth = 0 if key == "costly" else spare.EXTRA[key][0]
            np.testing.assert_array_equal(actual, depth)
            np.testing.assert_array_equal(scores[:, 3], 2 + 2 * depth)

    def test_authorized_budget_replays_match_the_real_updates_and_counts(self):
        weights = net(911)
        cycles = 18
        args = weights, "cartpole", self.seeds, 40
        trials = spare.compare(*args, cycles=cycles)
        self.assertEqual(tuple(trials), spare.METHODS)
        first, counts = trials["learned"]
        replay, _ = spare.visit(*args, cycles=cycles, override=counts)
        np.testing.assert_array_equal(first, replay)
        for key, (values, tape) in trials.items():
            self.assertEqual(values.shape, (len(self.seeds), len(between.FIELDS)))
            self.assertEqual(tape.shape, (2 * cycles, len(self.seeds)))
            self.assertEqual(tape.dtype, np.uint8)
            np.testing.assert_array_equal(values[:, 3], 2 + tape.sum(0) / cycles)
            if key == "shuffled":
                np.testing.assert_array_equal(np.sort(counts, axis=0), np.sort(tape, axis=0))
            if key == "even":
                totals = counts.sum(0).astype(np.int64)
                prefix = np.arange(1, len(tape) + 1)[:, None] * totals // len(tape)
                np.testing.assert_array_equal(tape.cumsum(0), prefix)
            if key == "age":
                np.testing.assert_array_equal(np.sort(counts, axis=1), np.sort(tape, axis=1))
                self.assertFalse(np.array_equal(tape, counts))
            if key in ("none", "one", "two"):
                np.testing.assert_array_equal(tape, ("none", "one", "two").index(key))
        permuted = spare.compare(weights, "cartpole", self.seeds[::-1], 40, cycles=cycles)
        for key, (values, tape) in trials.items():
            np.testing.assert_array_equal(permuted[key][1][:, ::-1], tape)
            np.testing.assert_array_equal(permuted[key][0][::-1], values)

    def test_no_private_call_advances_the_motor_noise_stream(self):
        weights = net(36)
        actual = []
        original = policy.Stream._draw

        def record(agent, noise):
            sample = original(agent, noise)
            actual.append(sample.copy())
            return sample

        with patch.object(policy.Stream, "_draw", record):
            for cap in (0, 2, 8):
                spare.visit(weights, "polar", self.seeds, 0, cycles=15, cap=cap)
        self.assertEqual(len(actual), 45)
        np.testing.assert_array_equal(actual[:15], actual[15:30])
        np.testing.assert_array_equal(actual[:15], actual[30:])

    def test_reject_invalid_caps_clocks_and_partial_tapes(self):
        for key, value in (("cap", 9), ("cap", -1), ("cap", 1.5), ("cycles", 0), ("price", np.nan), ("price", -0.5)):
            with self.assertRaises(ValueError):
                spare.visit(net(9), "polar", self.seeds, 0, **{key: value})
        for override in (np.zeros((4, 4)), np.ones((3, 4), int), np.full((4, 4), -1), np.full((4, 4), 3)):
            with self.assertRaises(ValueError):
                spare.visit(net(9), "polar", self.seeds, 0, cycles=2, override=override)
        with self.assertRaises(ValueError):
            spare.visit(net(9), "polar", self.seeds, 20)
