import unittest

import numpy as np

from lab.continual.memory import samples
from lab.continual.switch_training import mix_suffixes, train_switch


class SwitchTrainingTests(unittest.TestCase):
    def test_mixing_preserves_transition_pairs_and_prefix(self):
        observations, actions = samples(2, 1, 64)
        mixed_observations, mixed_actions = mix_suffixes(observations, actions, 19)
        source_delta = np.diff(observations, axis=1)
        mixed_delta = np.diff(mixed_observations, axis=1)
        np.testing.assert_array_equal(mixed_actions[:, :8], actions[:, :8])
        np.testing.assert_allclose(mixed_delta[:, :8], source_delta[:, :8], rtol=0, atol=2e-15)
        for start in range(0, len(actions), 32):
            for step in range(32):
                np.testing.assert_array_equal(
                    np.sort(actions[start : start + 32, step], axis=0),
                    np.sort(mixed_actions[start : start + 32, step], axis=0),
                )
                for episode in range(start, start + 32):
                    self.assertTrue(
                        any(
                            np.array_equal(mixed_actions[episode, step], actions[source, step])
                            and np.allclose(mixed_delta[episode, step], source_delta[source, step], rtol=0, atol=2e-15)
                            for source in range(start, start + 32)
                        )
                    )
        np.testing.assert_allclose(mixed_observations[:, 1:], np.cumsum(mixed_delta, axis=1), rtol=0, atol=1e-15)

    def test_transform_and_small_fit_are_reproducible(self):
        observations, actions = samples(3, 1, 32)
        first = mix_suffixes(observations, actions, 42)
        second = mix_suffixes(observations, actions, 42)
        for left, right in zip(first, second, strict=True):
            np.testing.assert_array_equal(left, right)
        model_a = train_switch(3, episodes=32)
        model_b = train_switch(3, episodes=32)
        self.assertEqual(model_a.width, 32)
        self.assertEqual(len(model_a.fit_losses), 6)
        for left, right in zip(model_a.weights, model_b.weights, strict=True):
            np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
