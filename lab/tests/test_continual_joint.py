import unittest
from copy import deepcopy

import numpy as np

from lab.continual import joint
from lab.continual.data import with_reward
from lab.continual.value import ValuePredictor, examples
from lab.continual.wire_memory import FixedSequence, WireAgent, WireMemory
from lab.continual.worlds import generate


class JointTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.obs, self.act, self.reward = generate(self.rng, 3, 10, family="contact", sensors=5, motors=3)
        self.rows = joint.sequences(0, False)(self.obs, self.act, self.reward, 8)

    def test_derivatives_through_shared_state_and_two_losses(self):
        model = WireMemory(3, history=5, width=8)
        model.readout[-1][:] = self.rng.normal(0, 0.2, model.readout[-1].shape)
        model.readout[2][:] = self.rng.normal(0, 0.1, model.readout[2].shape)
        initial = self.rng.normal(0, 0.5, (3, 5, 8))
        _, gradients = model.loss_and_gradients(*self.rows, initial)
        eps = 1e-6
        for w, g in zip(model.weights, gradients, strict=True):
            original = w.copy()
            direction = self.rng.normal(size=w.shape)
            w[:] = original + eps * direction
            high = model.loss_and_gradients(*self.rows, initial)[0]
            w[:] = original - eps * direction
            low = model.loss_and_gradients(*self.rows, initial)[0]
            w[:] = original
            self.assertAlmostEqual(np.sum(g * direction), (high - low) / (2 * eps), delta=2e-8)

    def test_fixed_comparator_is_identical_to_original_history(self):
        old = ValuePredictor(3, motion=True)
        reference = FixedSequence(3)
        loss, grads = old.loss_and_gradients(*examples(self.obs, self.act, self.reward, 8))
        actual, gradients = reference.loss_and_gradients(*self.rows)
        self.assertEqual(loss, actual)
        for g, other in zip(grads, gradients, strict=True):
            np.testing.assert_array_equal(g, other)
        self.assertEqual(sum(w.size for w in reference.weights), 4010)
        self.assertEqual(sum(w.size for w in WireMemory(3).weights), 4002)

    def test_sequence_loss_matches_deployment_without_leakage(self):
        model = WireMemory(4)
        readings, commands, targets = self.rows
        changes, scores = [], []
        for i in range(len(readings)):
            state = np.zeros((8, 8))
            for t in range(commands.shape[1]):
                action = commands[i, t]
                predicted, score = model.forecast(state, readings[i, t], action[None])
                changes.append(predicted[0])
                scores.append(score[0])
                state = model.advance(state, action, targets[i, t, :-1])
        error = (np.array(changes) - targets[..., :-1].reshape(-1, 5)) / 0.1
        expected = np.mean(np.hypot(1, error) - 1) + 0.5 * np.mean((scores - targets[..., -1].ravel()) ** 2)
        self.assertAlmostEqual(model.loss_and_gradients(*self.rows)[0], expected, places=13)
        _, g = model.loss_and_gradients(*(v[:, :1] for v in self.rows))
        self.assertTrue(all(not np.any(grad) for grad in g[-len(model.cell) :]))

    def test_switches_move_intact_transitions_without_duplicates_or_jumps(self):
        raw = generate(self.rng, 64, 32, family="slide", sensors=5, motors=3)
        ordinary = joint.sequences(3, False)(*raw, 8)
        switched = joint.sequences(3, True)(*raw, 8)
        ordinary = np.concatenate(ordinary, axis=-1)
        switched = np.concatenate(switched, axis=-1)
        self.assertEqual(
            sorted(v.tobytes() for seq in ordinary for v in seq), sorted(v.tobytes() for seq in switched for v in seq)
        )
        np.testing.assert_array_equal(ordinary[:, :8], switched[:, :8])
        for i in range(64):
            changed = np.flatnonzero(np.any(ordinary[i] != switched[i], axis=1))
            self.assertGreaterEqual(changed[0], 8)
            self.assertLessEqual(changed[0], 24)
            np.testing.assert_array_equal(changed, np.arange(changed[0], 32))

    def test_wire_reordering_preserves_loss_and_gradients(self):
        readings, commands, targets = self.rows
        motors = [2, 0, 1]
        sensors = [1, 4, 0, 2, 3]
        model = WireMemory(4)
        expected, base = model.loss_and_gradients(*self.rows)
        result, other = model.loss_and_gradients(
            readings[..., sensors], commands[..., motors], targets[..., sensors + [5]]
        )
        self.assertAlmostEqual(expected, result, places=13)
        for a, b in zip(base, other, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-13)

    def test_reordered_wires_keep_the_same_multistep_scores_and_choice(self):
        order = np.array([4, 1, 0, 3, 2])
        motors = np.array([2, 0, 1])
        frames = with_reward(self.obs, self.reward)[0]
        agents = [WireAgent(WireMemory(12), "slow", 12) for _ in range(2)]
        for agent, s, m in zip(agents, [np.arange(5), order], [np.arange(3), motors], strict=True):
            agent.connect(6, 3)
            actual = frames[:, np.append(s, 5)]
            for t, action in enumerate(self.act[0]):
                agent.observe(action[m], actual[t + 1] - actual[t], before=actual[t])
        choices = self.rng.uniform(-1, 1, (25, 3))
        observed = frames[-1]
        shuffled = observed[np.append(order, 5)]
        original, other = agents
        np.testing.assert_allclose(other.past, original.past[:, np.r_[motors, 3 + order]], atol=2e-13)
        np.testing.assert_allclose(
            original.forecasts(observed, choices, horizon=5),
            other.forecasts(shuffled, choices[:, motors], horizon=5),
            atol=2e-13,
        )
        np.testing.assert_array_equal(
            original.choose(observed, choices, horizon=5)[motors], other.choose(shuffled, choices[:, motors], horizon=5)
        )

    def test_real_state_changes_once_and_shape_change_keeps_optimizer(self):
        frames = with_reward(self.obs, self.reward)[0]
        agent = WireAgent(WireMemory(4), "slow", 2)
        agent.connect(6, 3)
        initial = deepcopy(agent.model.cell)
        for t, action in enumerate(self.act[0]):
            agent.observe(action, frames[t + 1] - frames[t], before=frames[t])
        saved = deepcopy(agent)
        agent.choose(frames[-1], self.act[1], horizon=4)
        agent.connect(6, 3)
        np.testing.assert_array_equal(saved.past, agent.past)
        self.assertEqual(len(agent.rows), 10)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(initial, agent.model.cell, strict=True)))
        agent.connect(3, 1)
        self.assertFalse(agent.past.any())
        self.assertEqual(agent.past.shape, (8, 3))
        self.assertEqual(len(agent.rows), 0)
        self.assertEqual(agent.optimizer.steps, 10)
        self.assertIs(agent.optimizer.model, agent.model)
        for a, b in zip(saved.model.weights, agent.model.weights, strict=True):
            np.testing.assert_array_equal(a, b)
        agent.observe(np.ones(1), np.array([0.1, -0.1, 0.2]), before=np.zeros(3))
        self.assertEqual(agent.optimizer.steps, 11)
        self.assertEqual(saved.optimizer.steps, 10)

    def test_training_visits_all_shapes_and_frozen_choice_is_isolated(self):
        for learned in (False, True):
            model, steps = joint.fit(91, learned, True, episodes=128, epochs=1)
            self.assertEqual(steps, 32)
            before = deepcopy(model.weights)
            agent = (WireAgent if learned else joint.ValueAgent)(model, "frozen", 9)
            for s, m in ((1, 1), (5, 3), (8, 2), (11, 4)):
                agent.connect(s + 1, m)
                obs = np.zeros(s + 1)
                command = agent.choose(obs, self.rng.normal(size=(25, m)), horizon=2)
                self.assertEqual(command.shape, (m,))
                agent.observe(command, self.rng.normal(size=s + 1), before=obs)
            for a, b in zip(model.weights, before, strict=True):
                np.testing.assert_array_equal(a, b)
