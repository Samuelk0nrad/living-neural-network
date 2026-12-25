"""Grouped full-rate score parity, using development fixtures and independent simulator starts."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import (
    latency_check,
    motion_check,
    motor_switch,
    ring,
    timed_goals,
    timing_check,
)
from lab.continual.loop import (
    duration,
    guard_groups,
    guards,
    policy,
    preference,
    rover_history,
)

SEEDS = (64301944, 64301941)


def example():
    rng = np.random.default_rng(921171)
    width = 8

    def draw(*shape):
        return rng.uniform(-0.45, 0.45, shape).astype(np.float32)

    return policy.Weights(
        draw(2 * width, 3 * width + 8), draw(2 * width), draw(8, width), draw(8), attention=True, change=40.0
    )


class Grouped(TestCase):
    def assertExact(self, actual, expected):
        a, b = np.asarray(actual), np.asarray(expected)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, b.dtype)
        self.assertTrue(a.tobytes() == b.tobytes())

    def test_guard_scores_stack_in_start_order(self):
        net = example()
        with (
            patch.object(guards, "MAIN", ("cartpole",)),
            patch.object(motor_switch, "BODIES", ("tracker",)),
            patch.object(ring, "FAMILIES", ("lattice",)),
        ):
            rows = [duration.measure(("parent", 1240, None, seed, None), load=lambda case, i: net) for seed in SEEDS]
            actual = guard_groups.group(net, SEEDS)
            for x, y in zip(actual, zip(*rows, strict=True), strict=True):
                self.assertEqual(x.dtype, np.float64)
                self.assertExact(x, np.stack(y))
        with self.assertRaises(ValueError):
            guard_groups.group(net, ())

    def test_full_timing_queues_and_packets(self):
        net = example()
        for change in (False, True):

            def world(seed, change=change):
                body = motion_check.body("rover", seed)
                return latency_check.Onset(body) if change else timing_check.Delay(body, 3)

            bodies = [world(seed) for seed in SEEDS]
            together = rover_history._Tape(net)
            scores = guard_groups._visit(together, SEEDS, bodies)
            self.assertEqual(len(together.packets), 500)
            for j, seed in enumerate(SEEDS):
                individual = rover_history._Tape(net)
                single = world(seed)
                self.assertExact(scores[j], guards.visit(individual, "full", seed, single))
                self.assertExact(single.pending, bodies[j].pending)
                if change:
                    self.assertEqual(single.elapsed, 1000)
                    self.assertEqual(bodies[j].elapsed, 1000)
                for grouped, independent in zip(together.packets, individual.packets, strict=True):
                    for x, y in zip(grouped, independent, strict=True):
                        self.assertExact(x[j : j + 1] if np.ndim(x) else x, y)

    def test_generated_uses_endpoint_feedback_and_preserves_every_tick(self):
        net = example()
        for cls, family in ((timed_goals._Reversal, "contact"), (preference.Previous, "rotors")):
            bodies = [cls(family, seed) for seed in SEEDS]
            guard_groups._generated(net, SEEDS, bodies)
            for body, seed in zip(bodies, SEEDS, strict=True):
                single = cls(family, seed)
                guards.generated(net, "full", seed, single)
                self.assertEqual(len(body.body.scores), 1000)
                self.assertExact(body.body.scores, single.body.scores)
                self.assertExact(body.observation, single.observation)
