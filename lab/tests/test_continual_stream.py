import itertools
import unittest

import numpy as np

from lab.continual.gated import GatedModel
from lab.continual.gated import fit as fit_gated
from lab.continual.memory import samples
from lab.continual.stream import (
    episode_data,
    fit_carried,
    fit_condition,
    terminal_state,
)


class StreamTests(unittest.TestCase):
    def test_reset_models_are_bit_identical_to_original_fitter(self):
        for condition in ("ordinary", "single"):
            obs, actions = episode_data(11, condition, 64)
            expected = fit_gated(obs, actions, 11, epochs=2, width=32)
            actual = fit_condition(11, condition, episodes=64, epochs=2)
            for left, right in zip(expected.weights, actual.weights, strict=True):
                np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(expected.fit_losses, actual.fit_losses)

    def test_carry_is_detached_and_persists_within_and_across_epochs(self):
        obs, actions = samples(12, 1, 64)
        trace = []
        model = fit_carried(obs, actions, 12, epochs=2, trace=lambda *row: trace.append(row))
        self.assertEqual(len(trace), 4)
        np.testing.assert_array_equal(trace[0][2], np.zeros((32, 32)))
        for prior, current in itertools.pairwise(trace):
            np.testing.assert_array_equal(prior[3], current[2])
        self.assertEqual(trace[2][:2], (1, 0))
        self.assertEqual(trace[3][:2], (1, 1))

        order = np.random.default_rng([12, 5]).permutation(64)[:32]
        delta = np.diff(obs, axis=1)
        initial_model = GatedModel(12, 32)
        expected = terminal_state(initial_model, actions[order], delta[order], np.zeros((32, 32)))
        np.testing.assert_array_equal(trace[0][3], expected)
        self.assertEqual(sum(w.size for w in model.weights), 3750)

    def test_future_batch_data_cannot_change_previous_terminal_state(self):
        obs, actions = samples(15, 1, 64)
        order = np.random.default_rng([15, 5]).permutation(64)
        first = set(order[:32])
        altered_obs, altered_actions = obs.copy(), actions.copy()
        for episode in range(64):
            if episode not in first:
                altered_obs[episode] = np.linspace(-7, 9, altered_obs.shape[1] * 2).reshape(-1, 2)
                altered_actions[episode] = 0.9
        trace_a, trace_b = [], []
        fit_carried(obs, actions, 15, epochs=2, trace=lambda *row: trace_a.append(row))
        fit_carried(altered_obs, altered_actions, 15, epochs=2, trace=lambda *row: trace_b.append(row))
        np.testing.assert_array_equal(trace_a[0][3], trace_b[0][3])


if __name__ == "__main__":
    unittest.main()
