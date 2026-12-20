"""Numerical, causal and simulator checks for the matched rollout objectives."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import multistep as study
from lab.continual.core import Agent, advance, transitions
from lab.continual.ports import PortPredictor
from lab.continual.worlds import generate
from lab.transfer.heldout import Trial
from lab.transfer.model import GRID, SCALE


class MultiStepLossTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        # A block longer than the history exercises both feedback and eviction.
        self.model = PortPredictor(7, history=2, width=3)
        self.past = rng.normal(size=(2, 2, 5))
        self.actions = rng.uniform(-1, 1, (2, 4, 2))
        self.changes = rng.normal(0, 0.1, size=(2, 4, 3))

    def test_all_weight_derivatives_against_public_rollout_including_partial_clipping(self):
        def loss(case):
            errors = (self.model.rollout(self.past, self.actions) - self.changes) / SCALE
            if case == "path":
                errors = errors.cumsum(axis=1)
            return np.mean(np.sqrt(1 + errors**2) - 1)

        for case in ("delta", "path"):
            for bias in (0, 4):
                with self.subTest(case=case, bias=bias):
                    self.model.weights[-1][:] = bias
                    if bias:
                        feedback = self.model.rollout(self.past, self.actions)[:, :-1] / SCALE
                        self.assertTrue(np.any(feedback > 4) and np.any(feedback < 4))
                    objective = study.BlockLoss(self.model, case)
                    value, gradients = objective.loss_and_gradients(self.past, self.actions, self.changes)
                    self.assertAlmostEqual(value, loss(case))
                    for w, grad in zip(self.model.weights, gradients, strict=True):
                        numeric = np.empty_like(w)
                        for index in np.ndindex(w.shape):
                            initial = w[index]
                            w[index] = initial + 1e-5
                            high = loss(case)
                            w[index] = initial - 1e-5
                            low = loss(case)
                            w[index] = initial
                            numeric[index] = (high - low) / 2e-5
                        np.testing.assert_allclose(grad, numeric, atol=1e-9, rtol=1e-6)

    def test_every_one_step_loss_and_gradient_matches_original_predictor(self):
        expected, gradients = self.model.loss_and_gradients(self.past, self.actions[:, 0], self.changes[:, 0])
        for case in study.CASES:
            loss, current = study.BlockLoss(self.model, case).loss_and_gradients(
                self.past, self.actions[:, :1], self.changes[:, :1]
            )
            self.assertAlmostEqual(expected, loss)
            for left, right in zip(gradients, current, strict=True):
                np.testing.assert_allclose(left, right, atol=1e-14)

    def test_rollout_never_reads_targets_or_later_commands_as_inputs(self):
        initial = self.past.copy()
        for case in ("delta", "path"):
            objective = study.BlockLoss(self.model, case)
            altered = self.actions.copy()
            altered[:, -1] *= -1
            with patch.object(self.model, "_forward", wraps=self.model._forward) as forward:
                loss, _ = objective.loss_and_gradients(self.past, self.actions, self.changes)
                other, _ = objective.loss_and_gradients(self.past, altered, self.changes + 10)
            self.assertNotEqual(loss, other)
            calls = forward.call_args_list
            self.assertEqual(len(calls), 8)
            expected = initial
            for t in range(4):
                for call, commands in ((calls[t], self.actions), (calls[t + 4], altered)):
                    np.testing.assert_array_equal(call.args[0], expected)
                    np.testing.assert_array_equal(call.args[1], commands[:, t])
                command = self.actions[:, t]
                expected = advance(expected, command, self.model.predict(expected, command))
            np.testing.assert_array_equal(self.past, initial)

    def test_teacher_reconstructs_precise_ordinary_examples_without_episode_crossing(self):
        observations, actions, _ = generate(np.random.default_rng(12), 3, 12, family="contact", sensors=3)
        grouped = study.blocks(observations, actions, 4, history=2)
        ordinary = transitions(observations, actions, 2)
        np.testing.assert_array_equal(grouped[0], ordinary[0][::4])
        np.testing.assert_array_equal(grouped[0][::3], 0)
        with patch.object(self.model, "loss_and_gradients", wraps=self.model.loss_and_gradients) as original:
            study.BlockLoss(self.model, "teacher").loss_and_gradients(*grouped)
        for measured, expected in zip(original.call_args.args, ordinary, strict=True):
            np.testing.assert_array_equal(measured, expected)
        # 36 rows divide by nine globally but no individual episode does.
        with self.assertRaises(ValueError):
            study.blocks(observations, actions, 9)
        for case in study.CASES:
            with self.assertRaises(ValueError):
                study.BlockLoss(self.model, case).loss_and_gradients(
                    self.past, self.actions, self.changes[:, :1]
                )


class MultiStepStudyTests(unittest.TestCase):
    def test_paired_fit_starts_identically_and_visits_same_blocks_with_same_updates(self):
        batches = {case: [] for case in study.CASES}
        starts = {}
        original = study.BlockLoss.loss_and_gradients

        def record(objective, *data):
            if not batches[objective.case]:
                starts[objective.case] = deepcopy(objective.weights)
            batches[objective.case].append(data)
            return original(objective, *data)

        with patch.object(study.BlockLoss, "loss_and_gradients", record):
            models = study.fit(987, episodes=8, epochs=2)
        self.assertEqual(tuple(models), study.CASES)
        for case, (model, steps) in models.items():
            self.assertEqual(sum(w.size for w in model.weights), 3745)
            self.assertEqual(steps, 4)
            for left, right in zip(starts[case], starts["teacher"], strict=True):
                np.testing.assert_array_equal(left, right)
            for batch, expected in zip(batches[case], batches["teacher"], strict=True):
                self.assertEqual(batch[1].shape, (32, 4, 2))
                for left, right in zip(batch, expected, strict=True):
                    np.testing.assert_array_equal(left, right)
        self.assertFalse(np.array_equal(models["delta"][0].weights[0], models["teacher"][0].weights[0]))
        self.assertFalse(np.array_equal(models["delta"][0].weights[0], models["path"][0].weights[0]))

    def test_forecast_drift_against_measured_endpoints_and_scalar_predictions(self):
        model = PortPredictor(3)
        data = study.source_blocks(999, count=2)
        self.assertEqual(tuple(data), study.FAMILIES)
        for i, family in enumerate(study.FAMILIES):
            observations, actions, _ = generate(np.random.default_rng([999, 31, i]), 2, 32, family=family)
            scores = study.drift(model, data[family])
            self.assertEqual(set(scores), {"1", "2", "4", "8"})
            errors = {k: [] for k in study.HORIZONS}
            actual = {k: [] for k in study.HORIZONS}
            for path, commands in zip(observations, actions, strict=True):
                for offset in (8, 16, 24):
                    context = np.zeros((8, 4))
                    for t in range(offset - 8, offset):
                        context = advance(context, commands[t], path[t + 1] - path[t])
                    guess = path[offset].copy()
                    for k, action in enumerate(commands[offset : offset + 8], 1):
                        change = model.predict(context, action[None])[0]
                        guess += change
                        context = advance(context, action, change)
                        if k in errors:
                            errors[k].append(guess - path[offset + k])
                            actual[k].append(path[offset + k] - path[offset])
            for k, rows in errors.items():
                self.assertAlmostEqual(scores[str(k)]["error"], np.sqrt(np.mean(np.square(rows))))
                self.assertAlmostEqual(scores[str(k)]["still"], np.sqrt(np.mean(np.square(actual[k]))))

    def test_grid_regret_uses_private_forks_and_a_clean_recording_on_delayed_arm(self):
        seed = 22468
        data, probe = study.replay("delayed_arm", seed)
        prefixes, observations, costs = probe
        self.assertEqual(costs.shape, (8, 25))
        commands = np.random.default_rng([seed, 4]).uniform(-1, 1, (200, 2))
        original = Trial("delayed_arm", seed)
        model = PortPredictor(3)
        before_weights = deepcopy(model.weights)
        agent = Agent(model, "frozen", seed)
        agent.connect(2, 2)
        differences = []
        readings = [original.observation]
        for t, action in enumerate(commands):
            if t in range(8, 192, 24):
                i = len(differences)
                np.testing.assert_array_equal(prefixes[i], agent.past)
                np.testing.assert_array_equal(observations[i], original.observation)
                choice = agent.choose(original.observation, GRID, horizon=2)
                distances = []
                for candidate in GRID:
                    fork = deepcopy(original)
                    fork.step(candidate)
                    fork.step(candidate)
                    distances.append(fork.observation @ fork.observation)
                    if np.array_equal(candidate, choice):
                        selected = distances[-1]
                np.testing.assert_allclose(costs[i], distances)
                differences.append(selected - min(distances))
            original.step(action)
            agent.observe(action, original.observation - readings[-1])
            readings.append(original.observation)
        np.testing.assert_array_equal(data[1].reshape(-1, 2), commands[8:])
        np.testing.assert_array_equal(data[2].reshape(-1, 2), np.diff(readings, axis=0)[8:])
        self.assertAlmostEqual(study.regret(model, probe), np.mean(differences))
        for old, current in zip(before_weights, model.weights, strict=True):
            np.testing.assert_array_equal(old, current)
