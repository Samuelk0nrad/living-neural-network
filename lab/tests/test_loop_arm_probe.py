"""Mechanics, feedback controls and reach scoring for the development probe."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import arm_probe as arm
from lab.worlds.arm import LIMITS, Arm


class ArmProbeTest(TestCase):
    def test_matched_goals_are_feasible_but_outside_every_single_joint_orbit(self):
        goals = np.stack([arm.goal(s) for s in arm.SEEDS])
        np.testing.assert_array_equal(goals[0], arm.goal(arm.SEEDS[0]))
        elbow = 2 * np.arccos(np.linalg.norm(goals, axis=1))
        shoulder = np.arctan2(goals[:, 1], goals[:, 0]) - elbow / 2
        shoulder = (shoulder + np.pi) % (2 * np.pi) - np.pi
        angles = np.stack((shoulder, elbow), axis=1)
        self.assertTrue(((angles >= LIMITS[:, 0]) & (angles <= LIMITS[:, 1])).all())
        for n in arm.MOTORS:
            start, limits = arm.geometry(n)
            target_pose = np.zeros((len(goals), n))
            target_pose[:, :: n // 2] = angles
            np.testing.assert_allclose(arm.links(target_pose).sum(1), goals, atol=1e-14)
            bound = arm.single_joint(n, goals)
            self.assertTrue((bound > 0.15).all())
            self.assertLess(arm.RADIUS, 0.15)
            for i, stops in enumerate(limits):
                trial = np.tile(start, (101, 1))
                trial[:, i] = np.linspace(*stops, len(trial))
                distances = np.linalg.norm(arm.links(trial).sum(1) - goals[:, None], axis=-1)
                self.assertTrue((distances >= bound[:, None] - 1e-14).all())

    def test_two_link_ticks_match_project_world_including_joint_stops(self):
        target = arm.goal(arm.SEEDS[0])
        batch = arm.Arms(2, 0, arm.SEEDS[:1], target[None])
        world = Arm()
        world.target, world.target_at = target, np.inf
        order, signs = batch.motors
        for direction in (1, -1):
            sent = np.full((1, 2), direction, dtype=float)
            action = sent[0, order[0]] * signs[0]
            for _ in range(80):
                actual = batch.step(sent)
                expected = [world.step({"muscles": action}) for _ in range(2)]
                np.testing.assert_allclose(1 - 2 * np.tanh(actual[:, 0] / 0.4), expected, atol=1e-14)
                np.testing.assert_allclose(batch.sense()[0], np.concatenate(list(world.sense().values())), atol=1e-14)

    def test_delay_and_replay_use_physical_joint_order(self):
        seeds = arm.SEEDS[:3]
        targets = np.stack([arm.goal(s) for s in seeds])
        instant, lag, replay = (arm.Arms(4, d, seeds, targets) for d in (0, 40, 40))
        start = lag.angles.copy()
        issued = np.arange(12).reshape(3, 4) / 12
        instant.step(issued)
        lag.step(issued)
        replay.step(issued, rotate=True)
        np.testing.assert_array_equal(lag.angles, start)
        np.testing.assert_array_equal(replay.pending, np.roll(lag.pending, 1, axis=1))
        np.testing.assert_allclose(np.sum(issued**2, axis=1), np.sum(replay.pending**2, axis=1))
        lag.step(-issued)
        np.testing.assert_array_equal(lag.angles, instant.angles)

    def test_stale_readings_only_replace_the_intended_sensor_group(self):
        seeds = arm.SEEDS[:3]
        world = arm.Arms(4, 0, seeds, np.stack([arm.goal(s) for s in seeds]))
        initial = world.observe("full")
        world.step(np.ones((len(seeds), 4)))
        current = world.observe("full")
        self.assertFalse(np.array_equal(initial, current))
        order, _ = world.sensors
        for mode, mask in (("fixed_hand", order >= 12), ("fixed_joints", order < 12)):
            np.testing.assert_array_equal(world.observe(mode), np.where(mask, initial, current))

    def test_held_reach_checks_every_physics_tick_and_scores_actual_feedback(self):
        distance = np.zeros((arm.LATE + 2, 2))
        distance[1, 0] = 1
        distance[2, 1] = 1
        rows = arm.scores(np.split(distance, len(distance) // 2), [np.zeros(2)])
        np.testing.assert_array_equal(rows[:, 2], [0, 1])
        np.testing.assert_allclose(rows[:, 0], arm.reward(distance))
        seeds = arm.SEEDS[:2]
        targets = np.stack([arm.goal(s) for s in seeds])
        net = arm.batch_scale.model("parent")
        with patch.object(arm, "CYCLES", 14):
            first = arm.visit(net, 4, 40, seeds, targets, "full")
            second = arm.visit(net, 4, 40, seeds, targets, "full")
            silent = arm.visit(net, 4, 40, seeds, targets, "no_reward")
        np.testing.assert_array_equal(first["full"], second["full"])
        np.testing.assert_array_equal(first["rotated"][:, 3], first["full"][:, 3])
        self.assertTrue((silent["no_reward"][:, 0] != 0).all())
        self.assertFalse(np.array_equal(first["full"], silent["no_reward"]))

    def test_short_collection_has_every_paired_cell_and_named_archive_axis(self):
        seeds = arm.SEEDS[:2]
        with patch.object(arm, "CYCLES", 14), redirect_stdout(StringIO()):
            data = arm.collect(seeds)
            arm.report(data)
        values = data["values"]
        keys = ("motors", "delays", "cases", "modes", "seeds", "fields")
        self.assertEqual(values.shape, tuple(len(data[k]) for k in keys))
        self.assertEqual(values.shape, (2, 2, 3, 5, 2, 4))
        self.assertEqual(len(set(data["sha256"])), 3)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values[..., 2] >= values[..., 1]).all())
        self.assertTrue((np.abs(values[..., 0]) <= 1).all())
        np.testing.assert_array_equal(values[:, :, :, 0, :, 3], values[:, :, :, -1, :, 3])
