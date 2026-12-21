"""Cold history must mean the same thing during preparation and online planning."""

import unittest

import numpy as np

from lab.continual import closed_loop_training
from lab.continual.attention import examples, retrieval
from lab.continual.context import ContextAgent
from lab.continual.core import advance
from lab.continual.ports import PortPredictor


class MaskedRolloutTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(128)

    def test_mask_advances_independently_on_shared_and_batched_histories(self):
        histories = self.rng.normal(size=(5, 8, 6))
        lengths = np.array([0, 1, 3, 7, 8])
        masks = np.arange(8) >= 8 - lengths[:, None]
        histories[:, -1] = 0  # A measured zero must still count in the normalization.
        commands = self.rng.normal(size=(5, 10, 2))
        for mode in ("attention", "signed"):
            dynamics = retrieval.Predictor(341, 41, 8, 16, mode).dynamics
            for shared in (True, False):
                past = histories[2] if shared else histories
                valid = masks[2] if shared else masks
                before, bits = past.copy(), valid.copy()
                got = dynamics.rollout(past, commands, valid=valid)
                np.testing.assert_array_equal(past, before)
                np.testing.assert_array_equal(valid, bits)
                for i, sequence in enumerate(commands):
                    j = 2 if shared else i
                    history = np.where(masks[j, :, None], histories[j], 0)
                    for t, action in enumerate(sequence):
                        mask = np.arange(8) >= 8 - lengths[j] - t
                        expected = dynamics.predict(history, action[None], valid=mask)[0]
                        np.testing.assert_allclose(got[i, t], expected, atol=1e-14, rtol=0)
                        history = advance(history, action, expected)

    def test_full_histories_and_legacy_dense_predictions_are_unchanged(self):
        past = self.rng.normal(size=(3, 8, 6))
        past[:, :4] = 0
        commands = self.rng.normal(size=(3, 3, 2))
        for model in (PortPredictor(3), retrieval.Predictor(3, 41, 8, 16, "attention").dynamics):
            expected = model.rollout(past, commands)
            np.testing.assert_array_equal(expected, model.rollout(past, commands, valid=np.ones((1, 8))))
            if type(model) is PortPredictor:
                np.testing.assert_array_equal(expected, model.rollout(past, commands, valid=np.arange(8) >= 4))
            for bad in (np.ones(7), np.ones((3, 1)), np.ones((2, 8)), np.full(8, 0.5)):
                with self.assertRaises(ValueError):
                    model.rollout(past, commands, valid=bad)

    def test_batched_actor_and_prepared_features_match_online_two_step_scores(self):
        # A longer reward dataset can supply both short and long motion models.
        n, h, m, s = 7, 40, 2, 3
        lengths = np.array([0, 1, 3, 8, 12, 31, 40])
        packed = self.rng.normal(size=(n, h + 1, m + 2 * s + 2))
        packed[:, :-1, -1] = np.arange(h) >= h - lengths[:, None]
        packed[:, :-1] *= packed[:, :-1, -1:]
        actions = self.rng.normal(size=(n, 2, m))
        labels = self.rng.normal(size=(n, 2, 2, s + 1))
        now = packed[:, -1, m : m + s]
        for mode, history, size in (("original", 8, 0), ("attention", 8, 16), ("signed", 32, 16)):
            net = retrieval.Predictor(341, 41, history, size, mode)
            net.penalty = 0.001
            net.importance[2][:] = self.rng.normal(0, 0.1, size=24)
            past = packed[:, -history - 1 : -1, : m + s]
            memory = packed[:, -history - 1 : -1, m + s :]
            batched = closed_loop_training.forecasts(net, past, memory, now, actions)
            rows = examples.window(examples.prepare(net, packed, actions, labels), 8)
            prepared = examples.predict(rows, {"age": np.zeros(8)}, "age", np.eye(8))
            for i in range(n):
                agent = ContextAgent(net, "frozen", 0)
                agent.connect(s + 1, m)
                agent.past[:] = past[i]
                agent.memory[:] = memory[i]
                expected = agent.forecasts(np.append(now[i], 0), actions[i], horizon=2)
                np.testing.assert_allclose(batched[i], expected, atol=1e-10, rtol=0)
                np.testing.assert_allclose(prepared[i], expected.ravel(), atol=1e-10, rtol=0)
