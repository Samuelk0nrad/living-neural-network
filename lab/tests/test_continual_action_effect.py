"""Verify physical pairs, both objectives and the private two-step evaluation."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import action_effect as study
from lab.continual.core import advance
from lab.continual.ports import PortPredictor
from lab.transfer.heldout import Trial
from lab.transfer.model import SCALE


class ActionEffectTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.model = PortPredictor(8, history=4, width=3)
        self.past = rng.normal(size=(5, 4, 5))
        self.actions = rng.uniform(-1, 1, (5, 2))
        self.changes = rng.normal(0, 0.1, (5, 2, 3))
        self.changes[1, 1, 2] = 2.0

    def test_both_labels_start_at_exactly_the_recorded_pre_action_state(self):
        start, commands, _ = study.collect(83, "contact", 3, 0)
        initial = start.observation.copy()
        past, actions, changes = study.paired_data(start, commands)
        np.testing.assert_array_equal(start.observation, initial)
        body = deepcopy(start)
        history = np.zeros((3, study.HISTORY, 4))
        for t, command in enumerate(commands):
            rows = slice(t, None, len(commands))
            np.testing.assert_array_equal(past[rows], history)
            np.testing.assert_array_equal(actions[rows], command)
            for index, direction in enumerate((1, -1)):
                fork = deepcopy(body)
                fork.step(direction * command)
                np.testing.assert_array_equal(changes[rows, index], fork.observation - body.observation)
            before = body.observation
            body.step(command)
            history = advance(history, command, body.observation - before)

    def test_control_matches_ordinary_prediction_and_both_losses_are_sign_symmetric(self):
        reference = self.model.loss_and_gradients(
            np.concatenate((self.past, self.past)),
            np.concatenate((self.actions, -self.actions)),
            np.concatenate((self.changes[:, 0], self.changes[:, 1])),
        )
        for case in study.CASES:
            loss = study.PairedLoss(self.model, case)
            value, gradients = loss.loss_and_gradients(self.past, self.actions, self.changes)
            flipped = loss.loss_and_gradients(self.past, -self.actions, self.changes[:, ::-1])
            for expected, derivatives in ([flipped, reference] if case == "paired" else [flipped]):
                self.assertAlmostEqual(value, expected)
                for actual, other in zip(gradients, derivatives, strict=True):
                    np.testing.assert_allclose(actual, other, atol=1e-14)
            with self.assertRaises(ValueError):
                loss.loss_and_gradients(self.past, self.actions, self.changes[:, :1])

    def test_every_effect_gradient_against_differences_of_public_predictions(self):
        def loss():
            plus = (self.model.predict(self.past, self.actions) - self.changes[:, 0]) / SCALE
            minus = (self.model.predict(self.past, -self.actions) - self.changes[:, 1]) / SCALE

            def robust(error):
                return np.mean(np.sqrt(1 + error**2) - 1)

            return (robust(plus) + robust(minus)) / 4 + robust((plus - minus) / 2) / 2

        objective = study.PairedLoss(self.model, "effect")
        value, gradients = objective.loss_and_gradients(self.past, self.actions, self.changes)
        self.assertAlmostEqual(value, loss())
        epsilon = 1e-5
        for weight, gradient in zip(self.model.weights, gradients, strict=True):
            numeric = np.empty_like(weight)
            for index in np.ndindex(weight.shape):
                old = weight[index]
                weight[index] = old + epsilon
                high = loss()
                weight[index] = old - epsilon
                low = loss()
                weight[index] = old
                numeric[index] = (high - low) / (2 * epsilon)
            np.testing.assert_allclose(gradient, numeric, atol=1e-9, rtol=1e-6)

    def test_same_initial_weights_minibatches_and_update_count(self):
        batches = {case: [] for case in study.CASES}
        initial = {}
        original = study.PairedLoss.loss_and_gradients

        def record(objective, *data):
            if not batches[objective.case]:
                initial[objective.case] = deepcopy(objective.weights)
            batches[objective.case].append(data)
            return original(objective, *data)

        with patch.object(study.PairedLoss, "loss_and_gradients", record):
            models = study.fit(12, episodes=4, epochs=2)
        for model, steps in models.values():
            self.assertEqual(steps, 4)
            self.assertEqual(sum(w.size for w in model.weights), 3745)
        for left, right in zip(initial["paired"], initial["effect"], strict=True):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(batches["paired"], batches["effect"], strict=True):
            for a, b in zip(left, right, strict=True):
                np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(models["paired"][0].weights[0], models["effect"][0].weights[0]))

    def test_two_step_effect_uses_private_futures_and_causal_replay_prefixes(self):
        model = PortPredictor(11, history=study.HISTORY)
        commands = np.random.default_rng(15).uniform(-1, 1, (12, 2))
        for name in ("arm", "delayed_arm"):
            replay = Trial(name, 19)
            past, effects = study.held_effects(deepcopy(replay), commands)
            history = np.zeros((study.HISTORY, 4))
            predictions = []
            for t, action in enumerate(commands):
                np.testing.assert_array_equal(past[t], history)
                plus, minus = deepcopy(replay), deepcopy(replay)
                plus.step(action)
                minus.step(-action)
                if name == "delayed_arm":
                    np.testing.assert_array_equal(plus.observation, minus.observation)
                plus.step(action)
                minus.step(-action)
                np.testing.assert_array_equal(effects[t], plus.observation - minus.observation)

                futures = []
                for command in (action, -action):
                    first = model.predict(history, command[None])[0]
                    imagined = advance(history, command, first)
                    futures.append(first + model.predict(imagined, command[None])[0])
                predictions.append(futures[0] - futures[1])
                before = replay.observation
                replay.step(action)
                history = advance(history, action, replay.observation - before)
            self.assertGreater(np.linalg.norm(effects), 0)
            expected = np.sqrt(np.mean((np.array(predictions) - effects) ** 2))
            self.assertAlmostEqual(study.two_step_error(model, past, commands, effects), expected)
