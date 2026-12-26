"""CPU checks for the within-visit development interventions."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import adaptation_probe as probe
from lab.continual.loop import cohort, live_files, policy, streaming
from lab.worlds import drone, tracker


class AdaptationProbeTest(unittest.TestCase):
    def test_left_rotor_changes_force_and_preserves_input(self):
        body = motion_check.body("raw_drone", probe.STARTS[0])
        probe._switch(body, "raw_drone", True)
        u = np.array([0.25, 0.25])
        # Native trim no longer suffices on the left. Compare against the
        # exact nominal thrust-equivalent physical input without changing u.
        reference = drone.Drone(seed=probe.STARTS[0] * 1000, raw=True)
        reference.step({"rotors": np.array([-0.0625, 0.25])})
        body._world.step({"rotors": u})
        np.testing.assert_array_equal(body._world.vel, reference.vel)
        self.assertEqual(body._world.spin, reference.spin)
        self.assertLess(body._world.spin, 0)
        np.testing.assert_array_equal(u, [0.25, 0.25])
        mirror = motion_check.body("raw_drone", probe.STARTS[0])
        probe._switch(mirror, "raw_drone", True, rotor=1)
        mirror._world.step({"rotors": u})
        self.assertEqual(mirror._world.spin, -reference.spin)
        self.assertEqual(mirror._world.vel[1], reference.vel[1])
        probe._switch(body, "raw_drone", False)
        body._world.step({"rotors": u})
        reference.step({"rotors": u})
        np.testing.assert_array_equal(body._world.pos, reference.pos)

    def test_rover_keeps_its_motion_and_wires(self):
        body = motion_check.body("rover", probe.STARTS[0])
        body.step(np.ones(2), ticks=2)
        original = deepcopy(body)
        probe._switch(body, "rover", True)
        np.testing.assert_array_equal(body._gain, original._gain * [0.5, 1])
        np.testing.assert_array_equal(body._speed, original._speed)
        np.testing.assert_array_equal(body._order, original._order)
        np.testing.assert_array_equal(body._polarity, original._polarity)
        self.assertEqual(body.view(), original.view())
        probe._switch(body, "rover", False)
        np.testing.assert_array_equal(body._gain, original._gain)

    def test_drag_uses_current_velocity_each_tick_on_its_own_body(self):
        body = motion_check.body("tracker", probe.STARTS[0])
        probe._switch(body, "tracker", True)
        copy = deepcopy(body)
        v = np.array([0.4, -0.5])
        copy._world.vel[:] = v
        copy.step(np.zeros(2), ticks=2)
        np.testing.assert_allclose(copy._world.vel, v * (1 - 6 * tracker.DT) ** 2)
        np.testing.assert_array_equal(body._world.vel, [0, 0])
        probe._switch(copy, "tracker", False)
        copy.step(np.zeros(2), ticks=1)
        np.testing.assert_allclose(copy._world.vel, v * (1 - 6 * tracker.DT) ** 2 * (1 - 2 * tracker.DT))

    def test_nominal_is_full_rate_and_forks_reproduce_the_continuation(self):
        seeds = probe.STARTS[:1]
        net = live_files.load("r12-flight-long", cohort.FOLDER)
        for name in probe.BODIES:
            with self.subTest(name=name):
                x = probe.measure(net, name, seeds)
                expected, _ = streaming.rollout(net, name, seeds, 0, schedule=np.full((75, 1), 2), length=75)
                self.assertAlmostEqual(x["nominal"].mean(), expected[0, 0], places=12)
                np.testing.assert_array_equal(x["nominal"][:, :50], x["changed"][:, :50])
                np.testing.assert_array_equal(x["replay"][:, :51], x["changed"][:, :51])
                for i, label in enumerate(("nominal", "changed")):
                    np.testing.assert_array_equal(x["crossed"][:, i, i, i], x[label][:, 100:])
                self.assertFalse(np.array_equal(x["nominal"], x["changed"]))
                if name == "raw_drone":
                    self.assertEqual(x["rotor_change"].shape, (1, 2, 2))
                    self.assertEqual(x["airborne"].shape, (1, 2))

    def test_constant_commands_cannot_get_credit_for_adaptation(self):
        def zeros(*shape):
            return np.zeros(shape, np.float32)

        net = policy.Weights(zeros(2, 11), zeros(2), zeros(8, 1), zeros(8))
        data = probe.measure(net, "raw_drone", probe.STARTS[:2])
        np.testing.assert_array_equal(data["changed"], data["replay"])
        np.testing.assert_array_equal(data["rotor_change"], 0)
        report = probe.summary(data)
        self.assertEqual(report["feedback"], 0)
        self.assertEqual(report["match"], 0)
        self.assertNotEqual(report["delta"], 0)

    def test_windows_and_matched_minus_mismatched_history(self):
        baseline = np.zeros((1, 150))
        changed = np.repeat([[0, 0, -0.5, 0, 0, 0.25]], 25, axis=1)
        crossed = np.zeros((1, 2, 2, 2, 50))
        crossed[:, :, 0, 0] = 0.75
        crossed[:, :, 1, 1] = -0.25
        row = probe.contrasts({"nominal": baseline, "changed": changed, "replay": baseline, "crossed": crossed})
        self.assertEqual(row["first"][0], -0.5)
        self.assertEqual(row["last"][0], 0.25)
        self.assertEqual(row["delta"][0], -0.0625)
        self.assertEqual(row["match"][0], 0.25)

    def test_rejects_bad_pairs(self):
        for name, seeds in (("rover", ()), ("rover", (1, 1)), ("arm", (1,))):
            with self.assertRaises(ValueError):
                probe.measure(None, name, seeds)
        with self.assertRaises(ValueError):
            probe.measure(None, "rover", rotor=1)
