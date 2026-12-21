"""Synthetic physical checks only. No learned controller or evaluation seeds."""

import json
import unittest
from math import ceil, dist, sqrt

import numpy as np

from lab.continual.tanks import HEIGHT, SCALE, SWAP_TICK, Tanks
from lab.transfer import TICKS
from lab.worlds.base import DT, closeness

SEEDS = range(43000, 43012)


def cables(body, physical):
    """Translate a prescribed pair of bench inputs into hidden motor order."""
    action = np.empty(2)
    action[body._motor_order] = body._motor_sign * physical
    return action


class TanksTests(unittest.TestCase):
    def test_seeded_wiring_and_independent_snapshots(self):
        order, signs = set(), set()
        for seed in SEEDS:
            a, b = Tanks(seed), Tanks(seed)
            self.assertEqual((a.motors, a.crashes), (2, 0))
            self.assertNotEqual(*a.levels)
            self.assertTrue(0.20 <= min(a.target) <= 0.32 and 0.68 <= max(a.target) <= 0.80)
            self.assertTrue(all(0.08 <= area <= 0.12 for area in a.areas))
            self.assertFalse(a.observation.flags.writeable)
            expected = (a.target - a.levels)[a._sensor_order] * a._sensor_sign
            np.testing.assert_array_equal(a.observation, expected)
            order.add(tuple(a._motor_order))
            signs.add(tuple(a._motor_sign))
            snapshot = a.view()
            self.assertEqual(set(snapshot), {"levels", "target", "areas", "flow"})
            self.assertEqual(json.loads(json.dumps(snapshot, allow_nan=False)), b.view())
            snapshot["target"][0] = -1
            self.assertEqual(a.view(), b.view())
            self.assertEqual(a.step([0.3, -0.7]), b.step([0.3, -0.7], ticks=TICKS))
            self.assertEqual(a.view(), b.view())
            np.testing.assert_array_equal(a.observation, b.observation)
        self.assertEqual(len(order), 2)
        self.assertGreater(len(signs), 1)

    def test_undriven_exchange_conserves_volume_and_equalizes_monotonically(self):
        for levels in ([1.0, 0.0], [0.1, 0.8]):
            body = Tanks(43001)
            body.levels[:] = levels
            volume = body.areas @ body.levels
            sign = np.sign(levels[0] - levels[1])
            previous = body.levels.copy()
            root = sqrt(abs(levels[0] - levels[1]))
            decay = 0.5 * body._port * sum(1 / body.areas)
            # The continuous solution reaches zero after root / decay seconds.
            # Allow the implicit discretization time to settle to roundoff.
            for tick in range(1, ceil(root / (decay * DT)) + 21):
                body.step([0, 0], ticks=1)
                self.assertAlmostEqual(body.areas @ body.levels, volume, places=14)
                head = body.levels[0] - body.levels[1]
                exact = sign * max(0, root - decay * tick * DT) ** 2
                self.assertAlmostEqual(head, exact, delta=0.001)
                self.assertGreaterEqual(sign * head, -1e-15)
                self.assertGreaterEqual(sign * (previous[0] - body.levels[0]), -1e-15)
                self.assertAlmostEqual(body.flow, sign * body._port * sqrt(abs(head)), places=12)
                self.assertAlmostEqual((previous[0] - body.levels[0]) * body.areas[0], body.flow * DT, places=12)
                previous = body.levels.copy()
            np.testing.assert_allclose(body.levels, volume / body.areas.sum(), atol=1e-12, rtol=0)

    def test_pumps_follow_exact_lag_and_reverse_after_command_reversal(self):
        body = Tanks(43002)
        for direction, ticks in [(1, 8), (-1, 1), (-1, 10)]:
            physical = direction * np.array([0.8, -0.6])
            initial = body._pumps.copy()
            volume = body.areas @ body.levels
            desired = physical * body._capacity
            body.step(cables(body, physical), ticks=ticks)
            change = (desired - initial) * (1 - np.exp(-ticks * DT / body._lag))
            np.testing.assert_allclose(body._pumps, initial + change, atol=1e-15, rtol=0)
            added = desired * ticks * DT - body._lag * change
            self.assertAlmostEqual(body.areas @ body.levels, volume + sum(added), places=14)
            expected = [1, -1] if direction == 1 or ticks == 1 else [-1, 1]
            np.testing.assert_array_equal(np.sign(body._pumps), expected)

    def test_overflow_and_dry_limit_account_for_incoming_port_flow(self):
        body = Tanks(43003)
        cases = [
            (1.02, 1.01),
            (1.01, 0.2),
            (1.0001, 0.2),
            (1.01, -0.01),
            (0.6, -0.01),
            (0.6, -0.0001),
            (-0.01, -0.02),
            (0.4, 0.4),
        ]
        for x, y in cases:
            for proposed in (np.array([x, y]), np.array([y, x])):
                body._exchange(proposed)
                delta = np.array([-body.flow, body.flow]) * DT / body.areas
                expected = np.clip(proposed + delta, 0, HEIGHT)
                np.testing.assert_allclose(body.levels, expected, rtol=0, atol=1e-15)

        def verify_bounds():
            self.assertTrue(all(0 <= h <= HEIGHT for h in body.levels))
            self.assertLessEqual(abs(body.flow), 0.006)

        for physical in ([1, 1], [-1, -1], [1, -1], [-1, 1]):
            body.step(cables(body, physical), ticks=300, on_tick=verify_bounds)
            np.testing.assert_array_equal(body.levels, (np.array(physical) + 1) / 2)
        self.assertEqual(body.crashes, 0)

    def test_one_swap_after_tick_500_for_both_rates_and_straddling_commands(self):
        self.assertEqual(SWAP_TICK * DT, 10)
        for ticks in (4, 5, 7):
            body = Tanks(43004)
            original = body.target.copy()
            snapshots = []
            while len(snapshots) < 1000:
                before = len(snapshots)
                reward = body.step(
                    [0.1, -0.2], ticks=ticks, on_tick=lambda seen=snapshots, tank=body: seen.append(tank.view())
                )
                scores = [
                    closeness(dist(pose["levels"], original if i < 500 else original[::-1]), SCALE)
                    for i, pose in enumerate(snapshots[before:], start=before)
                ]
                self.assertAlmostEqual(reward, sum(scores) / ticks, places=14)
                readings = (body.target - body.levels)[body._sensor_order] * body._sensor_sign
                np.testing.assert_array_equal(body.observation, readings)
            for tick, pose in enumerate(snapshots, start=1):
                self.assertEqual(pose["target"], original.tolist() if tick < 500 else original[::-1].tolist())
            body.step([0, 0], ticks=500)
            np.testing.assert_array_equal(body.target, original[::-1])

    def test_both_equilibria_hold_and_half_power_spans_the_required_range(self):
        for seed in SEEDS:
            for swapped in (False, True):
                body = Tanks(seed)
                if swapped:
                    body.target = body.target[::-1].copy()
                body.levels[:] = body.target
                body._pumps[:] = [body.flow, -body.flow]
                hold = body._pumps / body._capacity
                self.assertTrue(all(abs(hold) < 0.5))
                reward = body.step(cables(body, hold), ticks=100)
                self.assertAlmostEqual(reward, 1.0, places=13)
                np.testing.assert_allclose(body.levels, body.target, atol=1e-14, rtol=0)

                # Drive from the opposite levels with constant half-power inputs.
                body._pumps.fill(0)
                body.levels[:] = body.target[::-1]
                direction = np.sign(body.target - body.levels)
                body.step(cables(body, 0.5 * direction), ticks=400)
                self.assertTrue(all((body.levels - body.target) * direction > 0))

    def test_clipping_and_invalid_input(self):
        body, other = Tanks(43005), Tanks(43005)
        for action in (None, [], [1], [1, 2, 3], [[1, 1]], [0, np.nan], [np.inf, 1]):
            with self.assertRaises(ValueError):
                body.step(action, on_tick=lambda: self.fail("Advanced after invalid input"))
        for ticks in (True, 0, -5, 1.3):
            with self.assertRaises(ValueError):
                body.step([0, 0], ticks=ticks)
        self.assertEqual(body._ticks, 0)
        self.assertEqual(body.step([8, -8]), other.step([1, -1]))
        self.assertEqual(body.view(), other.view())


if __name__ == "__main__":
    unittest.main()
