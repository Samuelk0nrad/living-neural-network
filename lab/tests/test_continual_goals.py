import unittest

import numpy as np

from lab.continual.data import SHAPES, datasets
from lab.continual.generalize import Baseline, make_body
from lab.continual.goals import shifted_examples, trials
from lab.continual.lifetime import STEPS, schedule, visit_body
from lab.continual.value import examples


class Trace(Baseline):
    """Keep control independent of the rewards to compare complete trajectories."""

    def __init__(self):
        self.before = []
        self.after = []
        self.commands = []

    def choose(self, observation, candidates, **options):
        return candidates[1].copy()

    def observe(self, action, change, *, before):
        self.before.append(before.copy())
        self.after.append(before + change)
        self.commands.append(action.copy())


class GoalTests(unittest.TestCase):
    def test_training_keeps_the_same_transitions_and_isolates_rng_by_shape(self):
        original = datasets(2, 48, shapes=SHAPES, prepare=examples)
        varied = datasets(2, 48, shapes=SHAPES, prepare=shifted_examples(examples, 2))
        for plain, shifted in zip(original, varied, strict=True):
            np.testing.assert_array_equal(plain[0], shifted[0])
            np.testing.assert_array_equal(plain[1], shifted[1])
            np.testing.assert_array_equal(plain[2][:, :-1], shifted[2][:, :-1])
            same = (plain[2][:, -1] == shifted[2][:, -1]).reshape(12, -1)
            self.assertEqual(int(same.all(axis=1).sum()), 4)
            self.assertTrue(np.all(np.abs(shifted[2][:, -1]) <= 1))

        # A callback may be invoked in any order, independent of other shapes.
        def capture(x, u, r, h):
            return r.copy()

        def labels(callback, sensors):
            x = np.zeros((12, 4, sensors))
            u = np.zeros((12, 3, 2))
            return callback(x, u, np.zeros((12, 3)), 8)

        callback = shifted_examples(capture, 2)
        one = labels(callback, 1)
        two = labels(callback, 2)
        np.testing.assert_array_equal(labels(callback, 1), one)
        self.assertFalse(np.array_equal(one, two))
        self.assertFalse(np.array_equal(one, labels(shifted_examples(capture, 3), 1)))

    def test_training_uses_one_fixed_target_per_episode_and_post_action_readings(self):
        # Three known post-action readings uniquely identify the two target coordinates.
        obs = np.zeros((12, 5, 4))
        obs[:, 0] = 9
        obs[:, 2, 0] = 1
        obs[:, 3, 1] = 1
        obs[:, 4, 2:] = 7
        actions = np.zeros((12, 4, 3))
        old = np.zeros((12, 4))
        callback = shifted_examples(lambda x, u, r, h: r, 4)
        rewards = callback(obs, actions, old, 8)
        distance2 = (2 / (rewards + 1) - 1) * 0.6**2
        target = (1 + distance2[:, :1] - distance2[:, 1:3]) / 2
        self.assertTrue(np.all(np.abs(target) <= 0.55))
        self.assertEqual(int((np.linalg.norm(target, axis=1) < 1e-12).sum()), 4)
        np.testing.assert_allclose(distance2, ((obs[:, 1:, :2] - target[:, None]) ** 2).sum(axis=2), atol=1e-14)
        np.testing.assert_array_equal(old, np.zeros_like(old))

    def test_trials_match_original_visits_and_reverse_only_post_action_scores(self):
        agents = []

        def factory():
            agents.append(Trace())
            return agents[-1]

        rows = trials(factory, 6005)
        self.assertEqual(len(agents), 8)
        self.assertEqual(len({(r["name"], r["task"]) for r in rows}), 8)
        traces = {}
        for row, trace in zip(rows, agents, strict=True):
            name, task = row["name"], row["task"]
            traces[name, task] = trace
            self.assertEqual(row["seed"], 6005)
            before, after = np.array(trace.before), np.array(trace.after)
            self.assertEqual(len(after), 200)
            self.assertEqual(before[0, -1], 0)
            np.testing.assert_allclose(before[1:], after[:-1], atol=1e-14)
            self.assertAlmostEqual(row["quarter3"], np.mean(after[100:150, -1]))
            self.assertAlmostEqual(row["quarter4"], np.mean(after[150:200, -1]))
            self.assertAlmostEqual(row["late"], (row["quarter3"] + row["quarter4"]) / 2)
            if task in ("centered", "native"):
                body = make_body(name, 6005)
                draws = schedule(6005, 0, body.motors, STEPS, grid=False)
                reference = Trace()
                original, _ = visit_body(reference, body, draws, horizon=2, reward=True, last_reward=0)
                self.assertEqual({key: row[key] for key in original}, original)
                np.testing.assert_array_equal(trace.after, reference.after)
                np.testing.assert_array_equal(trace.commands, reference.commands)

        for name in ("slide", "contact"):
            center, shifted, reversal = (traces[name, task] for task in ("centered", "shifted", "reversal"))
            for trace in (shifted, reversal):
                np.testing.assert_array_equal(center.commands, trace.commands)
                np.testing.assert_array_equal(np.array(center.after)[:, :-1], np.array(trace.after)[:, :-1])
            np.testing.assert_array_equal(shifted.after[:100], reversal.after[:100])
            np.testing.assert_array_equal(shifted.before[:101], reversal.before[:101])
            state = np.array(reversal.after)
            target = np.random.default_rng([6005, 612, state.shape[1] - 1, len(reversal.commands[0])]).choice(
                [-0.45, 0.45], size=2
            )
            for trace, switch in ((shifted, 200), (reversal, 100)):
                targets = np.tile(target, (200, 1))
                targets[switch:] *= -1
                expected = 2 / (1 + np.sum((state[:, :2] - targets) ** 2, axis=1) / 0.6**2) - 1
                np.testing.assert_allclose(np.array(trace.after)[:, -1], expected, atol=1e-14)
