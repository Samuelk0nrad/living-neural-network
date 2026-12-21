"""Training histories may change. The two independent alternatives at each fork must stay paired."""

import unittest
from functools import partial

import numpy as np

from lab.continual import command_history, latency_training, rank_training
from lab.continual.data import LENGTH
from lab.continual.worlds import Batch


class CommandHistoryTests(unittest.TestCase):
    def test_histories_are_causal_and_leave_the_branch_commands_alone(self):
        actions = np.random.default_rng(42).uniform(-1, 1, (LENGTH, 64, 3))
        actions.setflags(write=False)
        for name in command_history.CASES:
            apply = partial(command_history.sequence, seed=331, shape_id=2, slot=3, case=name)
            result = apply(actions)
            np.testing.assert_array_equal(result[rank_training.PREFIXES], actions[rank_training.PREFIXES])
            np.testing.assert_array_equal(result[0], actions[0])
            self.assertTrue(np.all(np.abs(result) <= 1))
            for k in rank_training.PREFIXES:
                # The command being compared and its suffix are still unknown.
                modified = actions.copy()
                modified[k:] *= -1
                np.testing.assert_array_equal(result[:k], apply(modified)[:k])
            if name != "base":
                self.assertFalse(np.array_equal(result, actions))
        for name, length in (("hold2", 2), ("hold4", 4)):
            result = command_history.sequence(actions, 331, 2, 3, case=name)
            for k in rank_training.PREFIXES[:-1]:
                for j in range(length):
                    np.testing.assert_array_equal(result[k + j], actions[k])

    def test_replay_real_parent_state_and_both_alternatives(self):
        from copy import deepcopy

        delay = np.array([0, 0, 2, 2])
        for name in command_history.CASES:
            seed, shape, slot = 341, 1, 1
            kwargs = {
                "zero": True,
                "ticks": 4,
                "delay_ticks": delay,
                "commands": partial(command_history.sequence, case=name),
            }
            obs, actions, ends = rank_training.collect(seed, shape, slot, 4, **kwargs)
            rng = np.random.default_rng([seed, 30, shape, slot])
            body = Batch(rng, 4, family=rank_training.FAMILIES[slot], sensors=2, motors=2, ticks=4, delay_ticks=delay)
            original = rng.uniform(-1, 1, (LENGTH, 4, 2))
            np.testing.assert_array_equal(obs[:, 0], body.observation)
            for t, u in enumerate(actions.swapaxes(0, 1)):
                if t in rank_training.PREFIXES:
                    index = t // rank_training.STRIDE
                    np.testing.assert_array_equal(u, original[t])
                    for j, choice in enumerate((u, np.zeros_like(u))):
                        trial = deepcopy(body)
                        for step in (0, 1):
                            trial.step(choice)
                            np.testing.assert_array_equal(ends[:, index, 2 * j + step], trial.observation)
                body.step(u)
                np.testing.assert_array_equal(obs[:, t + 1], body.observation)

    def test_original_and_all_methods_train_at_the_same_budget(self):
        params = {"episodes": 32, "epochs": 1}
        reference, expected = latency_training.fit(340, "ends", **params)
        for name in command_history.CASES:
            net, updates = command_history.fit(340, name, **params)
            self.assertEqual(updates, expected)
            self.assertEqual(sum(a.size for a in net.weights), 4058)
            equal = all(np.array_equal(a, b) for a, b in zip(reference.weights, net.weights, strict=True))
            self.assertEqual(equal, name == "base")

    def test_reject_unknown_schedules_and_bad_commands(self):
        with self.assertRaises(ValueError):
            command_history.fit(340, "other", episodes=32, epochs=1)
        for value in [np.nan, 2.0]:
            with self.assertRaises(ValueError):
                rank_training.collect(340, 1, 0, 4, commands=lambda a, *_, value=value: np.full_like(a, value))
