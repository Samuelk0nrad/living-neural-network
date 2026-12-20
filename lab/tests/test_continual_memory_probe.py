import unittest

import numpy as np

from lab.continual.gated import GatedModel, RecurrentAgent
from lab.continual.memory import samples
from lab.continual.memory_probe import _state_probe, mix_blocks


class _Body:
    motors = 2

    def __init__(self):
        self.state = np.array([0.2, -0.1])

    @property
    def observation(self):
        return self.state.copy()

    def step(self, action):
        self.state += 0.02 * np.asarray(action)
        return -float(np.sum(self.state**2))


class MemoryProbeTests(unittest.TestCase):
    def test_multiple_switches_keep_pairs_and_change_donors_at_every_boundary(self):
        observations, actions = samples(8, 1, 64)
        mixed_obs, mixed_actions = mix_blocks(observations, actions, 43)
        delta, mixed_delta = np.diff(observations, axis=1), np.diff(mixed_obs, axis=1)
        for start in range(0, 64, 32):
            previous = None
            for block in range(4):
                left = block * 8
                # The whole block multiset and action/change pairing survive.
                original_pairs = sorted(
                    (actions[i, t].tobytes(), np.round(delta[i, t], 13).tobytes())
                    for i in range(start, start + 32)
                    for t in range(left, left + 8)
                )
                mixed_pairs = sorted(
                    (mixed_actions[i, t].tobytes(), np.round(mixed_delta[i, t], 13).tobytes())
                    for i in range(start, start + 32)
                    for t in range(left, left + 8)
                )
                self.assertEqual(original_pairs, mixed_pairs)
                donor = []
                for i in range(start, start + 32):
                    match = next(
                        j
                        for j in range(start, start + 32)
                        if np.array_equal(mixed_actions[i, left : left + 8], actions[j, left : left + 8])
                        and np.allclose(mixed_delta[i, left : left + 8], delta[j, left : left + 8], rtol=0, atol=1e-14)
                    )
                    donor.append(match)
                    self.assertNotEqual(match, i)
                if previous is not None:
                    for i, current in enumerate(donor):
                        self.assertNotEqual(current, previous[i])
                previous = donor

    def test_reset_probe_is_private_and_deterministic(self):
        agent = RecurrentAgent(GatedModel(3), "slow", 5)
        agent.hidden[:] = 0.25
        body = _Body()
        initial_body = body.observation.copy()
        initial_hidden = agent.hidden.copy()
        initial_weights = [weight.copy() for weight in agent.model.weights]
        draws = [(False, np.array([0.2, -0.4]), np.random.default_rng(i).uniform(-1, 1, (25, 2))) for i in range(50)]
        first = _state_probe(agent, body, draws, horizon=2, reset_hidden=True)
        second = _state_probe(agent, body, draws, horizon=2, reset_hidden=True)
        frozen = RecurrentAgent(agent.model, "frozen", 5)
        frozen.hidden[:] = initial_hidden
        carry_slow = _state_probe(agent, body, draws, horizon=2, reset_hidden=False)
        carry_frozen = _state_probe(frozen, body, draws, horizon=2, reset_hidden=False)
        self.assertEqual(first, second)
        self.assertEqual(carry_slow, carry_frozen)
        np.testing.assert_array_equal(agent.hidden, initial_hidden)
        np.testing.assert_array_equal(body.observation, initial_body)
        self.assertEqual(agent.opt.steps, 0)
        self.assertIs(agent.opt.model, agent.model)
        for expected, actual in zip(initial_weights, agent.model.weights, strict=True):
            np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    unittest.main()
