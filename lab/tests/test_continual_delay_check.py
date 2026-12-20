"""Verify the paired timing intervention, private physical probes and frozen forecasts."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import delay_check as study
from lab.continual.core import advance, transitions
from lab.continual.ports import PortPredictor
from lab.transfer.generate import generate
from lab.transfer.heldout import Trial


class DelayDataTests(unittest.TestCase):
    def test_only_delay_changes_in_training_even_when_the_extra_draw_is_made(self):
        fixed = study.training_data(987, "fixed", 16)
        original = generate(np.random.default_rng([987, 1]), 16, 32, randomized=True)
        for actual, expected in zip(fixed, transitions(*original, 8), strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertNotIn(study.TICKS, study.TRAIN_DELAYS)
        varied = study.training_data(987, "varied", 16)
        repeat = study.training_data(987, "varied", 16)
        for a, b in zip(varied, repeat, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(fixed[1], varied[1])
        np.testing.assert_array_equal(fixed[0][..., :2], varied[0][..., :2])
        self.assertFalse(np.array_equal(fixed[2], varied[2]))
        # With delay forced to zero the extra RNG call must leave every row identical.
        with patch("lab.transfer.generate.TRAIN_DELAYS", (0,)):
            same = study.training_data(987, "varied", 16)
        for a, b in zip(fixed, same, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_both_fits_have_identical_shuffled_commands_and_shared_probes(self):
        original = PortPredictor.loss_and_gradients
        batches = []

        def capture(model, past, actions, delta):
            batches.append(actions.copy())
            return original(model, past, actions, delta)

        with patch.object(PortPredictor, "loss_and_gradients", capture):
            sample = study.measure(987, episodes=8, epochs=2, trials=1, probes=3)
        self.assertEqual(len(batches), 8)
        np.testing.assert_array_equal(batches[:4], batches[4:])
        self.assertEqual(sample, study.measure(987, episodes=8, epochs=2, trials=1, probes=3))
        json.dumps(sample, allow_nan=False)
        fixed, varied = (sample["cases"][name] for name in study.CASES)
        for case in (fixed, varied):
            self.assertEqual((case["parameters"], case["updates"], case["physical"]), (3745, 4, 256))
        a, b = fixed["trials"][0], varied["trials"][0]
        self.assertEqual(a["seed"], b["seed"])
        for left, right in ((a, b), (a["matched"], b["matched"])):
            for name in (*study.ARMS, "gap"):
                self.assertEqual(left[name]["none"], right[name]["none"])

    def test_braking_aligns_angles_speeds_and_pending_motion_after_all_eight_commands(self):
        for seed in range(981, 985):
            opening, probes = study.draws(seed, 8, matched=True)
            self.assertLessEqual(np.max(np.abs(opening)), 0.6)
            starts = [Trial(name, seed) for name in study.ARMS]
            for commands, probe in zip(opening, probes, strict=True):
                (direct, first), (delayed, second) = (study.replay(start, commands) for start in starts)
                np.testing.assert_array_equal(first[:, :2], commands)
                np.testing.assert_array_equal(second[:, :2], commands)
                self.assertFalse(np.array_equal(first, second))
                np.testing.assert_allclose(direct._world.angles, delayed._world.angles, rtol=0, atol=1e-14)
                np.testing.assert_array_equal(direct._world.target, delayed._world.target)
                self.assertIsNone(direct._pending)
                np.testing.assert_array_equal(delayed._pending, np.zeros(2))
                for trial in (direct, delayed):
                    np.testing.assert_allclose(trial._world.speeds, 0, atol=1e-14)
                    before = trial.observation.copy()
                    study.endpoint(trial, probe)
                    np.testing.assert_array_equal(before, trial.observation)
                    trial.step(np.zeros(2))
                    np.testing.assert_allclose(before, trial.observation, rtol=0, atol=1e-14)
            for start in starts:
                self.assertEqual(start._world.time, 0)

    def test_forks_and_observed_prefix_match_independent_physical_replays(self):
        for matched in (False, True):
            source, probes = study.draws(989, 5, matched=matched)
            histories, commands, labels = study.collect(989, 5, matched=matched)
            np.testing.assert_array_equal(commands, probes)
            for i, (prefix, probe) in enumerate(zip(source, probes, strict=True)):
                for name in study.ARMS:
                    endpoints = []
                    for sign in (1, -1):
                        # Replay from scratch, explicitly delaying commands on the ordinary arm.
                        trial = Trial("arm", 989)
                        sent = np.vstack((prefix, sign * probe, sign * probe))
                        applied = sent if name == "arm" else np.vstack((np.zeros(2), sent[:-1]))
                        readings = [trial.observation]
                        for action in applied:
                            trial.step(action)
                            readings.append(trial.observation)
                        actual = transitions(np.array(readings)[None], sent[None], 8)[0][8]
                        np.testing.assert_array_equal(actual, histories[name][i])
                        endpoints.append(trial.observation)
                    np.testing.assert_array_equal(endpoints[0] - endpoints[1], labels[name][i])


class DelayScoreTests(unittest.TestCase):
    def test_each_history_swap_and_timing_gap_against_individual_rollouts(self):
        histories, commands, labels = study.collect(990, 5)
        model = PortPredictor(3, width=48)
        originals = deepcopy((model.weights, histories))
        scores = study.score(model, histories, commands, labels)

        def forecast(context, command):
            total = np.zeros(2)
            for _ in range(2):
                change = model.predict(context, command[None])[0]
                total += change
                context = advance(context, command, change)
            return total

        def error(values):
            return np.sqrt(np.mean(np.square(values)))

        predicted = {}
        for name, other in (("arm", "delayed_arm"), ("delayed_arm", "arm")):
            self.assertAlmostEqual(scores[name]["none"], error(labels[name]))
            for k in ("0", "2", "4", "8", "swapped"):
                responses = []
                for i, command in enumerate(commands):
                    if k == "swapped":
                        context = histories[other][i]
                    else:
                        context = np.zeros((8, 4))
                        for t in range(8 - int(k), 8):
                            context[t] = histories[name][i, t]
                    responses.append(forecast(context, command) - forecast(context, -command))
                self.assertAlmostEqual(scores[name][k], error(responses - labels[name]))
                if k == "8":
                    predicted[name] = np.array(responses)
        actual = labels["arm"] - labels["delayed_arm"]
        expected = predicted["arm"] - predicted["delayed_arm"]
        self.assertAlmostEqual(scores["gap"]["none"], error(actual))
        self.assertAlmostEqual(scores["gap"]["8"], error(expected - actual))
        for before, after in zip(originals[0], model.weights, strict=True):
            np.testing.assert_array_equal(before, after)
        for name in study.ARMS:
            np.testing.assert_array_equal(histories[name], originals[1][name])
