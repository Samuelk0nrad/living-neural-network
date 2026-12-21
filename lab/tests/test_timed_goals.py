"""Causality and physical-time checks for the 80/100 ms experiment."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import (
    balanced,
    command_interval,
    planning_check,
    planning_schedule,
    practice_check,
    screen,
    selection,
    timed_goals,
)
from lab.continual.context import ContextAgent
from lab.continual.crane import Crane
from lab.continual.goals import _score
from lab.continual.tray import TiltTray

SEED = screen.seeds(330)[0]


def recorded(method, *args):
    """Capture every input to the learner, including the final observation."""
    trace = []
    observe = ContextAgent.observe

    def record(agent, command, change, *, before):
        trace.append(np.concatenate((command, before, change)))
        observe(agent, command, change, before=before)

    with patch.object(ContextAgent, "observe", record):
        result = method(*args)
    return result, np.asarray(trace)


class TimedGoalTests(unittest.TestCase):
    def setUp(self):
        # A fresh frozen net keeps these checks independent of local training caches.
        self.net = selection.configure(balanced.BalancedProbe(330, "motion", True), "p0.001")

    def test_five_ticks_preserves_commands_and_evidence(self):
        pairs = (
            (planning_schedule.objectives, timed_goals.objectives, ("contact",), 600),
            (planning_check.moving, timed_goals.moving, (), 400),
            (practice_check.switched, timed_goals.switched, ("rover",), 400),
        )
        for original, timed, extra, decisions in pairs:
            with self.subTest(test=timed.__name__):
                old, a = recorded(original, self.net, *extra, SEED, "immediate")
                new, b = recorded(timed, self.net, *extra, SEED, 5)
                self.assertEqual(list(old), list(new))
                self.assertEqual(len(a), decisions)
                np.testing.assert_array_equal(a, b)
                if timed is timed_goals.switched:
                    self.assertEqual(old, new)

    def test_identical_commands_give_identical_tick_scores_and_equal_proposal_budgets(self):
        # The zero command is present in all menus. All visits must then follow
        # identical physics, even though their command endpoints rarely coincide.
        def zero(agent, before, menu, *, horizon, reward):
            self.assertEqual((horizon, reward), (2, True))
            counts.append(len(menu))
            return menu[0].copy()

        outputs = []
        with patch.object(ContextAgent, "choose", zero):
            for ticks in (4, 5):
                counts = []
                goals = timed_goals.objectives(self.net, "slide", SEED, ticks)
                moving = timed_goals.moving(self.net, SEED, ticks)
                menus = np.reshape(counts, (5, 1000 // ticks))
                np.testing.assert_array_equal(menus.sum(axis=1), np.full(5, 5000))
                self.assertEqual(goals["ring"], goals["cross"])
                self.assertEqual(moving["score"], moving["cross"])
                outputs.append((goals, moving))
        self.assertEqual(*outputs)

    def test_moving_feedback_uses_only_the_current_endpoint_and_scores_every_late_tick(self):
        body = planning_check.Moving(SEED, feedback=True)
        targets = timed_goals._targets(SEED)
        self.assertEqual(targets.shape, (1000, 2))
        np.testing.assert_array_equal(targets[4::5], body.targets)
        angles = np.unwrap(np.arctan2(targets[:, 1], targets[:, 0]))
        speeds = np.diff(angles) / 0.02
        self.assertTrue(0.4 <= abs(speeds[0]) <= 1.2)
        np.testing.assert_allclose(speeds, speeds[0])

        # Independently integrate the chosen commands one tick at a time.
        output, trace = recorded(timed_goals.moving, self.net, SEED, 4)
        self.assertEqual(len(trace), 500)
        for i, key in enumerate(("score", "cross")):
            trial = planning_check.Moving(SEED, feedback=True)
            trial.world.ticks = 1
            trial.targets = targets
            feedback = 0.0
            for row in trace[i * 250 : (i + 1) * 250]:
                np.testing.assert_array_equal(row[3:9], np.append(trial.observation, feedback))
                for _ in range(4):
                    actual = trial.step(row[:3])
                feedback = actual if i == 0 else _score(trial.observation, 0)
            self.assertEqual(output[key], float(np.mean(trial.actual[500:])))

    def test_reversal_occurs_after_tick_500_in_original_wires(self):
        body = timed_goals._Reversal("lattice", SEED)
        body.world.ticks = 1
        target = body.body.target.copy()
        held = timed_goals._Held(body)
        for end in range(4, 1001, 4):
            reward = held.step(np.zeros(3), ticks=4)
            actual = body.body.observation
            np.testing.assert_array_equal(body.observation, actual[body.order])
            self.assertEqual(reward, _score(actual, target if end <= 500 else -target))
        self.assertEqual(len(body.body.scores), 1000)

    def test_motor_flip_keeps_the_chosen_command_and_uses_physical_windows(self):
        class Clock:
            motors = 1
            crashes = 0
            observation = np.zeros(2)

            def __init__(self):
                self.applied = []

            def step(self, action, *, ticks):
                start = len(self.applied)
                self.applied.extend([action[0]] * ticks)
                # Vary reward within the scoring windows to catch off-by-one cuts.
                return float(action[0] * (start + (ticks + 1) / 2) / 1000)

        for ticks in (4, 5):
            steady, flip = Clock(), Clock()
            with (
                patch.object(practice_check, "body", side_effect=[steady, flip]),
                patch.object(ContextAgent, "choose", return_value=np.array([1.0])),
            ):
                row, trace = recorded(timed_goals.switched, self.net, "arm", SEED, ticks)
            self.assertEqual(steady.applied, [1.0] * 1000)
            self.assertEqual(flip.applied, [1.0] * 500 + [-1.0] * 500)
            np.testing.assert_array_equal(trace[:, 0], np.ones(2000 // ticks))
            for key, expected in (("early", 0.5505), ("late", 0.7505)):
                self.assertAlmostEqual(row[key], -expected)
                self.assertAlmostEqual(row["steady_" + key], expected)

    def test_tray_and_crane_hold_the_command_and_keep_the_old_default(self):
        for cls in (TiltTray, Crane):
            action = np.full(cls.motors, 0.75)
            default, explicit = cls(SEED), cls(SEED)
            self.assertEqual(default.step(action), explicit.step(action, ticks=5))
            self.assertEqual(default.view(), explicit.view())
            batch, single = cls(SEED), cls(SEED)
            for ticks in (4, 5):
                poses = []
                reward = batch.step(
                    action, ticks=ticks, on_tick=lambda poses=poses, batch=batch: poses.append(batch.view())
                )
                reference, scores = [], []
                for _ in range(ticks):
                    scores.append(single.step(action, ticks=1))
                    reference.append(single.view())
                self.assertEqual(poses, reference)
                self.assertAlmostEqual(reward, np.mean(scores))
                np.testing.assert_array_equal(batch.observation, single.observation)
            for invalid in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    batch.step(action, ticks=invalid)
                self.assertEqual(batch.view(), single.view())

    def test_reject_other_clocks_before_running_a_visit(self):
        with patch.object(command_interval, "visit") as visit:
            for invalid in (0, 2, 4.0, 8, True):
                with self.assertRaises(ValueError):
                    timed_goals.moving(self.net, SEED, invalid)
            visit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
