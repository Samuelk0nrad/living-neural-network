"""Development target jump, matched motor interventions, censored holds and archived effects."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import cohort, demo_trials, guard_groups, live_files
from lab.continual.loop import moved_probe as probe


class MovedProbeTest(unittest.TestCase):
    def test_draws_are_matched_across_controllers_and_within_native_support(self):
        for name, (low, high) in probe.LIMITS.items():
            for seed in probe.STARTS:
                old = probe._target(motion_check.body(name, seed))
                goal = probe.replacement(name, seed, old)
                radius = np.linalg.norm(goal)
                self.assertTrue(low <= radius <= high)
                self.assertTrue(0.55 <= np.linalg.norm(goal - old) <= 1.10)
                self.assertLessEqual(abs(old @ goal), 0.5 * np.linalg.norm(old) * radius)
                if name == "polar":
                    self.assertGreaterEqual(abs(radius - np.linalg.norm(old)), 0.15)

    def test_half_gain_on_one_wire_keeps_issued_command_and_other_motor(self):
        issued = np.array([0.75, -0.5], dtype=np.float32)
        for name in probe.LIMITS:
            orders = set()
            for seed in probe.STARTS[:6]:
                body = motion_check.body(name, seed)
                order = body._order if name == "rover" else body._motor_order
                orders.add(tuple(order))
                for physical, wire in enumerate(order):
                    native, external = deepcopy(body), deepcopy(body)
                    native._gain[physical] *= 0.5
                    for _ in range(5):
                        u = probe._apply(issued, wire, 0.5)
                        self.assertEqual(native.step(issued, ticks=2), external.step(u, ticks=2))
                        np.testing.assert_array_equal(probe._position(native), probe._position(external))
                    np.testing.assert_array_equal(issued, [0.75, -0.5])
            self.assertEqual(len(orders), 2)

    def test_sliding_hold_counts_all_ticks_and_keeps_failures_censored(self):
        inside = np.ones((3, 500, 3), bool)
        inside[1, 0, 0] = False
        inside[1, :450, 1] = False
        inside[2, ::50, 1:] = False
        times = probe.first_hold(inside)
        np.testing.assert_equal(times, [[1, 1, 1], [1.02, 10, 1], [1, np.inf, np.inf]])
        report = probe._holds(inside)
        self.assertEqual(report["median_first_held_s"], [1, 1.02, None])
        self.assertEqual(report["both_by_4s"], 1)
        self.assertEqual(report["both_by_10s"], 1)
        self.assertEqual(report["held_both_wires"], 1)

    def test_forks_match_independent_uninterrupted_visits(self):
        model = "r12-long-changing"
        net = live_files.load(model, cohort.FOLDER)
        seeds = probe.STARTS[:2]
        data = probe.measure(net, "rover", seeds)
        expected = demo_trials._wire(net, seeds, "rover")
        np.testing.assert_allclose(data["reward"][0].mean(1).T, expected, rtol=0, atol=2e-15)
        # Set the new goal and native motor sign after the last pre-switch reward,
        # before the next observation. This path has no prefix or memory forks.
        bodies = [motion_check.body("rover", seed) for seed in seeds]
        count = 0

        def step(commands):
            nonlocal count
            scores = [body.step(u, ticks=2) for body, u in zip(bodies, commands, strict=True)]
            count += 1
            if count == 250:
                for body, goal in zip(bodies, data["goals"][1], strict=True):
                    body._target[:] = goal
                    body._polarity[body._order == 1] *= -1
            return np.array(scores)

        moved = guard_groups._visit(net, seeds, bodies, generated_step=step)
        np.testing.assert_allclose(data["reward"][1, 2].mean(0), moved[:, 125:].mean(1), rtol=0, atol=2e-15)

    def test_archived_starts_pair_before_interaction_and_memory_contrasts(self):
        references = {
            ("r12-long-changing", "rover"): (-0.136, 0.105, 44),
            ("r12-long-changing", "polar"): (-0.141, 0.214, 60),
            ("r12-flight-long", "rover"): (0.197, 0.032, 4),
            ("r12-flight-long", "polar"): (0.043, 0.241, 1),
        }
        for (model, name), (interaction, match, held) in references.items():
            with np.load(cohort.FOLDER / f"probes/moved/{model}-{name}.npz") as saved:
                data = dict(saved)
            self.assertEqual(str(data["checkpoint"]), live_files.SPECS[model]["sha256"])
            self.assertEqual(float(data["strength"]), -1)
            np.testing.assert_array_equal(data["seeds"], probe.STARTS[: probe.SIZES[model]])
            goals = [probe.replacement(name, s, g) for s, g in zip(data["seeds"], data["goals"][0], strict=True)]
            np.testing.assert_allclose(goals, data["goals"][1], rtol=0, atol=1e-14)
            report = probe.summary(data)
            self.assertAlmostEqual(report["interaction"]["mean"], interaction, places=3)
            self.assertAlmostEqual(report["moved"]["match"]["mean"], match, places=3)
            self.assertEqual(report["moved"]["held_both_wires"], held)
            if (model, name) == ("r12-long-changing", "rover"):
                parked = report["parked"]["held"]
                self.assertEqual(parked["count"], 56)
                self.assertEqual(parked["positive_fixed_negative_moved"], 56)
                np.testing.assert_allclose(report["interaction"]["ci"], [-0.226, -0.044], atol=0.0005)

    def test_rejects_unpaired_inputs(self):
        for name, seeds, strength in (("polar", (), -1), ("rover", (1, 1), -1), ("arm", (1,), -1), ("rover", (1,), 1)):
            with self.assertRaises(ValueError):
                probe.measure(None, name, seeds, strength=strength)
