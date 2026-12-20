"""Cross-check learned and simulated continuations against independent rollouts."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import branches
from lab.continual.core import advance
from lab.continual.ports import PortPredictor


class BranchDataTests(unittest.TestCase):
    def setUp(self):
        self.body, self.actions, self.alt = branches.collect(100, "contact", 7, 0)
        self.initial = self.body.observation.copy()
        self.base = branches.base_data(self.body, self.actions)

    def test_simulator_and_teacher_receive_identical_prefixes_and_commands(self):
        teacher = PortPredictor(3, width=48)
        before = deepcopy(teacher.weights)
        for depth in (1, 4, 8):
            real_changes = branches.physical(self.body, self.actions, self.alt, depth)
            measured = branches.branch_data(self.base[0], self.alt, depth, measured=real_changes)
            imagined = branches.branch_data(self.base[0], self.alt, depth, teacher=teacher)
            np.testing.assert_array_equal(measured[1], imagined[1])
            np.testing.assert_array_equal(measured[0][::depth], self.base[0][::depth])
            np.testing.assert_array_equal(imagined[0][::depth], self.base[0][::depth])
            np.testing.assert_array_equal(measured[1], self.alt.swapaxes(0, 1).reshape(-1, 2))
            actions = measured[1].reshape(-1, depth, 2)
            rollout = teacher.rollout(self.base[0][::depth], actions)
            np.testing.assert_allclose(rollout.reshape(-1, 2), imagined[2], atol=1e-14)
            if depth > 1:
                for x, u, y in (measured, imagined):
                    np.testing.assert_array_equal(x[1::depth], advance(x[::depth], u[::depth], y[::depth]))
        for old, current in zip(before, teacher.weights, strict=True):
            np.testing.assert_array_equal(old, current)
        np.testing.assert_array_equal(self.initial, self.body.observation)

    def test_physical_alternatives_restart_before_the_fork_and_never_change_recording(self):
        measured = branches.physical(self.body, self.actions, self.alt, 4)
        head = deepcopy(self.body)
        for t, command in enumerate(self.actions):
            if t % 4 == 0:
                copy = deepcopy(head)
                for k, action in enumerate(self.alt[t : t + 4]):
                    old = copy.observation
                    copy.step(action)
                    np.testing.assert_array_equal(measured[:, t + k], copy.observation - old)
            head.step(command)
        control = branches.physical(self.body, self.actions, self.actions, 4)
        np.testing.assert_array_equal(control.reshape(-1, 2), self.base[2])

    def test_model_cannot_read_the_replaced_future_history(self):
        teacher = PortPredictor(4)
        past = self.base[0].copy()
        generated = branches.branch_data(past, self.alt, 4, teacher=teacher)
        past[np.arange(len(past)) % 4 != 0] = np.nan
        for a, b in zip(generated, branches.branch_data(past, self.alt, 4, teacher=teacher), strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            branches.branch_data(past, self.alt, 4, teacher=teacher, measured=generated[2])
        with self.assertRaises(ValueError):
            branches.branch_data(past, self.alt, 3, teacher=teacher)

    def test_small_paired_training_budget_and_distinct_source_streams(self):
        source = branches.collect(100, "contact", 7, 1)
        self.assertFalse(np.array_equal(source[1], self.actions))
        teacher, steps, learners = branches.fit_students(100, episodes=16, epochs=1)
        self.assertEqual(steps, 8)
        self.assertEqual(tuple(learners), branches.CASES)
        for case, (student, updates) in learners.items():
            self.assertEqual(updates, steps * (2 if case == "longer" else 1))
            self.assertEqual(sum(w.size for w in student.weights), 3745)
            self.assertFalse(np.shares_memory(student.weights[0], teacher.weights[0]))
        self.assertFalse(np.array_equal(learners["repeat"][0].weights[0], learners["learned_1"][0].weights[0]))
        drift = branches.drift(teacher, 100, count=3)
        self.assertEqual(set(drift), set(branches.FAMILIES))
        for scores in drift.values():
            self.assertEqual(set(scores), {"1", "2", "4", "8"})
            self.assertTrue(all(v["still"] > 0 and np.isfinite(v["error"]) for v in scores.values()))
