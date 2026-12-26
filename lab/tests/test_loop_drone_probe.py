"""Small checks of the development-only physical diagnostics."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.loop import anchors, cohort, live_files, streaming
from lab.continual.loop import drone_probe as probe
from lab.worlds import drone, quad


class DroneProbeTest(unittest.TestCase):
    def test_signed_cable_is_inverted_without_touching_history(self):
        for name in probe.BODIES:
            for seed in probe.STARTS:
                visit = probe.Visit(name, seed)
                body = visit.body
                self.assertEqual(body._wiring.last, {})
                raw = np.linspace(-0.2, 0.6, body.motors)
                u = visit.matrix @ raw
                with patch.object(body._world, "step", wraps=body._world.step) as step:
                    visit.send(u, "direct", 0)
                    np.testing.assert_array_equal(step.call_args.args[0]["rotors"], raw)
                self.assertEqual(body._wiring.faults, 0)
                self.assertEqual(visit.ticks, 2)

    def test_native_authority_and_sensor_units(self):
        stick = drone.Drone(seed=probe.STARTS[0] * 1000)
        stick.step({"stick": np.array([0.0, 0.375])})
        np.testing.assert_array_equal(stick.vel, np.zeros(2))
        v = probe.Visit("raw_drone", probe.STARTS[0])
        b = v.body
        self.assertTrue(b._world.raw)
        np.testing.assert_array_equal(stick.target, b._world.target)
        self.assertAlmostEqual(probe.trim("raw_drone"), 0.25)
        v.send(v.matrix @ np.array([1.0, -1.0]), "direct", 0)
        self.assertAlmostEqual(b._world.spin, 3.11186891)
        x = b._world.sense()
        self.assertAlmostEqual(x["imu"][2], b._world.spin / 5)
        np.testing.assert_allclose(x["imu"][3:], b._world.vel / 3)
        np.testing.assert_allclose(x["target"], (b._world.target - b._world.pos) / 2)
        self.assertAlmostEqual(float(x["height"][0]), b._world.pos[1] / 3)
        # Permuting and inverting signs preserves all absolute readings.
        np.testing.assert_array_equal(np.sort(abs(b.observation)), np.sort(abs(np.concatenate(list(x.values())))))

        v = probe.Visit("quad", probe.STARTS[0])
        self.assertAlmostEqual(probe.trim("quad"), -1 / 6)
        v.send(np.zeros(4), "trim", 0)
        w = v.body._world
        self.assertEqual(len(v.body.observation), 38)
        self.assertLess(w.vel[2], 0)  # Even calibrated steady trim has to spin up.
        fraction = 1 - np.exp(-2 * drone.DT / quad.MOTOR_LAG)
        np.testing.assert_allclose(w.thrust, quad.MASS * quad.GRAVITY / 4 * fraction)
        np.testing.assert_allclose(w.sense()["flow"], w.rot.T @ w.vel / 2)

    def test_substitutions_keep_complementary_components_until_clipping(self):
        for n in (2, 4):
            observed = np.linspace(-0.5, 0.1, n)
            ideal = np.linspace(0.5, 0.1, n)
            for case, (mean, diff) in (
                ("expert_lift", (ideal, observed)),
                ("expert_torque", (observed, ideal)),
            ):
                mixed, clipped = probe.substitute(observed, ideal, case)
                self.assertFalse(clipped)
                self.assertAlmostEqual(mixed.mean(), mean.mean())
                np.testing.assert_allclose(mixed - mixed.mean(), diff - diff.mean())
        mixed, clipped = probe.substitute(np.array([1.0, -1.0]), np.ones(2), "expert_lift")
        self.assertTrue(clipped)
        np.testing.assert_array_equal(mixed, [1.0, 0.0])

    def test_flip_and_no_torque_change_only_the_wire(self):
        u = np.array([0.6, -0.2])
        for case, sent in (
            ("flip_one", [-0.6, -0.2]),
            ("flip_other", [0.6, 0.2]),
            ("flip_both", [-0.6, 0.2]),
        ):
            v = probe.Visit("raw_drone", probe.STARTS[0])
            v.send(u, case, 40)
            np.testing.assert_array_equal(v.pending, sent)
            self.assertEqual(v.body._world.spin, 0)
            np.testing.assert_array_equal(u, [0.6, -0.2])
        v = probe.Visit("raw_drone", probe.STARTS[1])
        v.send(u, "no_torque", 0)
        self.assertEqual(v.body._world.spin, 0)
        self.assertAlmostEqual(v.collective[0], (u @ v.matrix).mean())

    def test_direct_is_the_native_rollout(self):
        net = live_files.load("r12-flight-long", cohort.FOLDER)
        for name, delay, cycles in (("raw_drone", 0, 250), ("raw_drone", 40, 250), ("quad", 40, 35)):
            seeds = probe.STARTS[:1]
            expected, _ = streaming.rollout(net, name, seeds, delay, length=cycles, schedule=np.full((cycles, 1), 2))
            row = probe.measure(name, "direct", delay, net, seeds=seeds, cycles=cycles)[0]
            self.assertAlmostEqual(row["reward"], expected[0, 0], places=12)
            self.assertEqual(len(row["crashes"]), expected[0, 3])
            self.assertEqual(row["first_target_tick"], 620 if name == "raw_drone" else None)

    def test_references_are_separate_and_use_real_reward(self):
        seed = probe.STARTS[0]
        for case, reference in anchors.references("raw_drone", [seed], 40).items():
            rows = probe.measure("raw_drone", case, 40, seeds=[seed])
            summary = probe.summary(rows)
            self.assertAlmostEqual(summary["reward"], reference[0, 0], places=12)
            self.assertEqual(summary["events"], reference[0, 1])
            self.assertEqual(summary["clear"], int(reference[0, 1] == 0))
        row = probe.measure("raw_drone", "trim", 0, seeds=[seed])[0]
        self.assertFalse(row["crashes"])
        self.assertLess(row["reward"], 0)
        with self.assertRaises(ValueError):
            probe.measure("raw_drone", "direct", 0)
        with self.assertRaises(ValueError):
            probe.measure("quad", "expert", 0, object())
        with self.assertRaises(ValueError):
            probe.measure("quad", "zero", 20)

    def test_force_at_launch_and_recovery_ticks(self):
        for name, zero, maximum in (
            ("raw_drone", -0.07806921, 0.23420764),
            ("quad", -0.24980801, -0.10892849),
        ):
            for command, v in ((0.0, zero), (1.0, maximum)):
                visit = probe.Visit(name, probe.STARTS[0])
                u = visit.matrix @ np.full(visit.body.motors, command)
                visit.send(u, "direct", 0)
                self.assertAlmostEqual(visit.body._world.vel[-1], v)
        # A forced relaunch can be close, but no control was possible that tick.
        visit = probe.Visit("raw_drone", probe.STARTS[0])
        world = visit.body._world
        visit.down = world.down = 1
        world.target = world.pos.copy()
        visit.body.step(np.zeros(2), ticks=1, on_tick=visit.after_tick)
        self.assertEqual(visit.near, 0)
        self.assertEqual(visit.down, 0)


if __name__ == "__main__":
    unittest.main()
