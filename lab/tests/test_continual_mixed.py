import unittest

import numpy as np

from lab.continual import mixed
from lab.continual.lifetime import ROUTE, schedule


class MixedHistoryTests(unittest.TestCase):
    def test_only_pre_cut_history_slots_change(self):
        history, length, episodes, width = 3, 10, 4, 5
        packed = np.arange(episodes * length * (history + 1) * width, dtype=float).reshape(
            episodes * length, history + 1, width
        )
        changed = mixed.replace_history(packed, seed=19, history=history, length=length)
        before = packed.reshape(episodes, length, history + 1, width)
        after = changed.reshape(episodes, length, history + 1, width)
        for episode in range(episodes):
            for t in range(length):
                diff = np.any(before[episode, t] != after[episode, t], axis=1)
                # The last row is the current absolute reading and is never replaced.
                self.assertFalse(diff[-1])
                if diff.any():
                    self.assertGreaterEqual(t, 8)
                    self.assertLess(t, 10)
                    self.assertTrue(np.all(diff[:-1]))
        np.testing.assert_array_equal(changed[:, -1], packed[:, -1])

    def test_prepare_preserves_commands_and_targets(self):
        episodes, length, sensors, motors, history = 4, 32, 2, 1, 3
        observations = np.arange(episodes * (length + 1) * sensors, dtype=float).reshape(episodes, length + 1, sensors)
        actions = np.arange(episodes * length * motors, dtype=float).reshape(episodes, length, motors)
        rewards = np.arange(episodes * length, dtype=float).reshape(episodes, length)
        expected = mixed.value.examples(observations, actions, rewards, history)
        actual = mixed.mixed_prepare(23)(observations, actions, rewards, history)
        np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_array_equal(actual[2], expected[2])
        np.testing.assert_array_equal(actual[0][:, -1], expected[0][:, -1])

    def test_seeded_donors_are_independent_and_repeatable(self):
        rng = np.random.default_rng([41, 705])
        donor = mixed._derangement(rng, 8)
        self.assertTrue(np.all(donor != np.arange(8)))
        self.assertEqual(set(donor), set(range(8)))
        packed = np.arange(8 * 32 * 4).reshape(256, 4, 1)
        first = mixed.replace_history(packed, seed=41, history=3)
        second = mixed.replace_history(packed, seed=41, history=3)
        np.testing.assert_array_equal(first, second)

    def test_routes_pair_seeded_six_visit_draws(self):
        self.assertEqual(tuple(mixed.ROUTES), ("lab", "generated"))
        self.assertEqual(len(mixed.ROUTES["lab"]), 3)
        self.assertEqual(len(mixed.ROUTES["generated"]), 3)
        self.assertEqual(tuple(ROUTE), (0, 1, 0, 2, 1, 0))
        bodies = [mixed._body("generated", name, 10100, i) for i, name in enumerate(mixed.ROUTES["generated"])]
        self.assertEqual([body.motors for body in bodies], [3, 3, 3])
        self.assertEqual([len(body.observation) for body in bodies], [5, 5, 5])
        self.assertEqual(list(range(10_000 + 2 * 4, 10_000 + 3 * 4)), [10_008, 10_009, 10_010, 10_011])
        for seed in (10000, 10100):
            a = schedule(seed, 0, 3, 4, grid=False)
            b = schedule(seed, 0, 3, 4, grid=False)
            for left, right in zip(a, b, strict=True):
                self.assertEqual(left[0], right[0])
                np.testing.assert_array_equal(left[1], right[1])
                np.testing.assert_array_equal(left[2], right[2])


if __name__ == "__main__":
    unittest.main()
