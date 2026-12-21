import unittest

import numpy as np

from lab.continual import balanced, demo, motor_switch
from lab.continual.context import examples
from lab.continual.data import datasets
from lab.continual.generalize import make_body
from lab.continual.goals import shifted_examples


class MotorSwitchTests(unittest.TestCase):
    def test_exact_half_have_one_episode_local_cut(self):
        obs = np.arange(32 * 33 * 2.0).reshape(32, 33, 2)
        acts = np.ones((32, 32, 2))
        rewards = np.arange(1024.0).reshape(32, 32)

        def identity(o, a, r, h):
            return o, a, r

        a = motor_switch.relabel_examples(identity, 19)(obs, acts, rewards, 8)
        b = motor_switch.relabel_examples(identity, 19)(obs, acts, rewards, 8)
        np.testing.assert_array_equal(a[0], obs)
        np.testing.assert_array_equal(a[2], rewards)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(acts, np.ones_like(acts))
        np.testing.assert_array_equal(a[1][..., 0], a[1][..., 1])
        np.testing.assert_array_equal(a[1][:, :8], 1)
        self.assertEqual((a[1][:, 24, 0] < 0).sum(), 16)
        self.assertTrue((np.diff(a[1], axis=1) <= 0).all())

    def test_only_issued_actions_and_their_causal_history_change(self):
        init = 31
        prep = shifted_examples(examples, init)
        base = datasets(init, 32, shapes=((2, 2),), prepare=prep)
        mixed = datasets(init, 32, shapes=((2, 2),), prepare=motor_switch.relabel_examples(prep, init))
        for (x, a, y), (xx, aa, yy) in zip(base, mixed, strict=True):
            np.testing.assert_array_equal(x[..., 2:], xx[..., 2:])
            np.testing.assert_array_equal(y, yy)
            self.assertFalse(np.shares_memory(a, aa))
            self.assertFalse(np.array_equal(a, aa))
            history = xx.reshape(32, 32, 9, -1)
            np.testing.assert_array_equal(history[:, 1:, -2, :2], aa.reshape(32, 32, 2)[:, :-1])
            np.testing.assert_array_equal(history[:, 0, :8, :2], 0)

    def test_midpoint_prefix_and_unchanged_reference(self):
        model = demo.load(centered=True)
        for name in motor_switch.BODIES:
            scores = {key: motor_switch.controlled_trial(model, name, 27100, key)[0] for key in motor_switch.SCHEDULES}
            np.testing.assert_array_equal(scores["unchanged"][:100], scores["midpoint"][:100])
            self.assertFalse(np.array_equal(scores["midpoint"][100:], scores["unchanged"][100:]))
            self.assertFalse(np.array_equal(scores["midpoint"][:100], scores["reversed_start"][:100]))
            if name != "rover":
                expected = balanced.visit(model, make_body(name, 27100), 27100)
                self.assertEqual(scores["unchanged"].mean(), expected["mean"])

    def test_recovery_requires_both_windows_and_respects_signed_scores(self):
        reference = [-0.4] * 200
        self.assertEqual(motor_switch.recovery(reference, reference), 110)
        self.assertIsNone(motor_switch.recovery([-0.8] * 190 + [-0.4] * 10, reference))
        self.assertEqual(motor_switch.recovery([-1.0] * 180 + [-0.5] * 20, reference), 190)
        self.assertIsNone(motor_switch.recovery([-1.0] * 181 + [-0.5] * 19, reference))
