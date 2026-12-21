"""Validate the second motor input, branch endpoints, objective and saved development comparison."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import (
    balanced,
    experience_choice,
    goals,
    latency_training,
    rank_training,
    reached_branches,
    refinement_choice,
)
from lab.continual import second_action as study
from lab.continual.core import advance
from lab.continual.data import LENGTH, SHAPES
from lab.continual.worlds import FAMILIES, Batch
from lab.transfer.model import SCALE


class SecondActionTests(TestCase):
    def test_only_the_second_command_changes_and_mixed_reuses_the_random_draw(self):
        for slot in range(len(FAMILIES)):
            delays = np.array([0, 2, 0, 2])
            reference = rank_training.collect(340, 2, slot, 4, ticks=4, zero=True, delay_ticks=delays)
            streams = {case: study.collect(340, 2, slot, delays, case) for case in study.CASES}
            original, random, zero, mixed = (streams[k][3] for k in study.CASES)
            for x, y in zip(reference, streams["base"][:3], strict=True):
                np.testing.assert_array_equal(x, y)
            for observations, actions, endpoints, plans in streams.values():
                np.testing.assert_array_equal(observations, reference[0])
                np.testing.assert_array_equal(actions, reference[1])
                np.testing.assert_array_equal(endpoints[:, :, ::2], reference[2][:, :, ::2])
                np.testing.assert_array_equal(plans[:, :, 0, 0], actions[:, rank_training.PREFIXES])
                np.testing.assert_array_equal(plans[:, :, 1, 0], 0)
            np.testing.assert_array_equal(original[:, :, :, 0], original[:, :, :, 1])
            np.testing.assert_array_equal(random[:, :, 0, 1], random[:, :, 1, 1])
            np.testing.assert_array_equal(zero[:, :, :, 1], 0)
            self.assertLess(float(np.max(abs(random))), 1)
            use_random = np.any(mixed[:, :, 1, 1] != 0, axis=-1)
            np.testing.assert_array_equal(use_random.sum(axis=1), 4)
            np.testing.assert_array_equal(mixed[use_random], random[use_random])
            np.testing.assert_array_equal(mixed[~use_random], original[~use_random])
            for case, ids in (("base", ~use_random), ("common-random", use_random)):
                np.testing.assert_array_equal(streams["mixed"][2][ids], streams[case][2][ids])

    def test_delayed_endpoints_from_independent_tick_replay(self):
        # Replay every fork including the one beyond the main trajectory. Pass
        # the pending drive explicitly to check each copy's actuation timing.
        delays = np.array([2, 0, 0, 2])
        for layout, family in enumerate(FAMILIES):
            sensors, motors = SHAPES[layout]
            observations, actions, ends, plans = study.collect(340, layout, layout, delays, "common-random")
            rng = np.random.default_rng([340, 30, layout, layout])
            world = Batch(rng, 4, family=family, sensors=sensors, motors=motors, ticks=4, delay_ticks=delays)
            for t, action in enumerate(actions.swapaxes(0, 1)):
                if t in rank_training.PREFIXES:
                    index = t // rank_training.STRIDE
                    for branch in (0, 1):
                        copy = deepcopy(world)
                        pending = world._pending.copy()
                        for step in (0, 1):
                            drive = np.matvec(copy._axes, copy._gain * plans[:, index, branch, step])
                            for tick in range(4):
                                copy._tick(np.where(tick < delays[:, None], pending, drive))
                            pending = drive
                            np.testing.assert_array_equal(copy._read(), ends[:, index, 2 * branch + step])
                world.step(action)
                np.testing.assert_array_equal(world.observation, observations[:, t + 1])

    def test_prefix_and_goals_match_the_current_trainer(self):
        for layout in range(len(SHAPES)):
            delays = latency_training.delays(340, layout, 16, "ends")
            normal = reached_branches.labelled(340, layout, 16, 8, variant="future", ticks=4, delay_ticks=delays)
            prefix, first, labels = rank_training.pack_branches(*normal, 8, zero=True)
            for case in study.CASES:
                packed, commands, targets = study.dataset(340, layout, 16, 8, case)
                np.testing.assert_array_equal(packed, prefix)
                np.testing.assert_array_equal(commands[:, :, 0], first)
                np.testing.assert_array_equal(targets[:, :, 0], labels[:, :, 0])
                if case == "base":
                    np.testing.assert_array_equal(targets, labels)
                else:
                    self.assertFalse(np.array_equal(targets[:, 0, 1], labels[:, 0, 1]))

    def test_reached_and_shifted_goals_are_shared_by_both_steps_and_branches(self):
        layout, n = 2, 32
        sensors, motors = SHAPES[layout]
        delay = latency_training.delays(340, layout, n, "ends")
        rows = [study.collect(340, layout, i, d, "common-random") for i, d in enumerate(np.split(delay, 4))]
        readings, _, ends, _ = (np.concatenate(x) for x in zip(*rows, strict=True))
        before = readings[:, rank_training.PREFIXES]
        points = ends.reshape(n, -1, 2, 2, sensors)
        expected = points.copy()
        expected[:, :, :, 0] -= before[:, :, None]
        expected[:, :, :, 1] -= points[:, :, :, 0]
        rng = np.random.default_rng([340, 611, sensors, motors])
        goal = rng.uniform(-0.55, 0.55, (n, 2))
        goal[rng.permutation(n)[: round(n / 3)]] = 0
        rng = np.random.default_rng([340, 940, sensors, motors])
        use = rng.permutation(n)[: n // 2]
        goal[use] = readings[use, rng.integers(1, LENGTH + 1, len(use)), :2]
        scores = goals._score(points, goal[:, None, None, None, :])
        labels = study.dataset(340, layout, n, 8, "common-random")[2].reshape(n, -1, 2, 2, sensors + 1)
        np.testing.assert_allclose(labels[..., :-1], expected, atol=1e-14)
        np.testing.assert_allclose(labels[..., -1], scores, atol=1e-14)

    def test_forecast_uses_both_executed_commands_and_only_predicted_movement(self):
        model = balanced.BalancedProbe(340, "motion", True, width=8, features=7)
        data = tuple(x[::7] for x in study.dataset(340, 2, 8, 8, "common-random"))
        packed, commands, labels = data
        split = commands.shape[-1] + labels.shape[-1] - 1
        past = packed[:, :-1, :split].repeat(2, axis=0)
        first, second = commands.reshape(-1, 2, commands.shape[-1]).swapaxes(0, 1)
        delta = model.dynamics._forward(past, first)[0]
        updated = advance(past, first, SCALE * delta)
        more = model.dynamics._forward(updated, second)[0]
        objective = study.SequenceLoss(model, 60)
        with patch.object(objective, "_endpoint_loss", wraps=objective._endpoint_loss) as score:
            objective.loss_and_gradients(*data)
        context, _, memory, prediction, measured, rewards = score.call_args.args
        np.testing.assert_array_equal(context, past.repeat(2, axis=0))
        np.testing.assert_array_equal(memory, packed[:, :-1, split:].repeat(4, axis=0))
        np.testing.assert_array_equal(prediction[::2], delta)
        np.testing.assert_array_equal(prediction[1::2], delta + more)
        np.testing.assert_array_equal(measured, labels[..., :-1].cumsum(axis=2).reshape(measured.shape))
        np.testing.assert_array_equal(rewards, labels[..., -1].ravel())

    def test_path_gradient_with_two_different_commands(self):
        model = balanced.BalancedProbe(340, "motion", True, width=8, features=7)
        model.importance[-1][:] = np.linspace(-0.2, 0.2, 7)
        data = tuple(x[::7] for x in study.dataset(340, 2, 8, 8, "mixed"))
        objective = study.SequenceLoss(model, 60)
        gradient = objective.loss_and_gradients(*data)[1]
        rng = np.random.default_rng(340)
        for w, g in zip(model.weights, gradient, strict=True):
            original = w.copy()
            direction = rng.normal(size=w.shape)
            eps = 1e-6
            w[:] = original + eps * direction
            hi = objective.loss_and_gradients(*data)[0]
            w[:] = original - eps * direction
            lo = objective.loss_and_gradients(*data)[0]
            w[:] = original
            truth = np.sum(direction * g)
            self.assertAlmostEqual(truth, (hi - lo) / (2 * eps), delta=1e-7 + 1e-5 * abs(truth))

    def test_small_baseline_training_matches_byte_for_byte(self):
        reference, expected = latency_training.fit(340, "ends", ticks=4, episodes=128, epochs=1)
        model, steps = study.fit(340, "base", episodes=128, epochs=1)
        self.assertEqual((steps, expected), (32, 32))
        for x, y in zip(model.weights, reference.weights, strict=True):
            self.assertEqual(x.tobytes(), y.tobytes())
        with self.assertRaises(ValueError):
            study.fit(340, "invalid", episodes=128, epochs=1)

    def test_selection_data_has_all_paired_records_and_reproduces_the_reference(self):
        raw = json.loads(study.SOURCE.read_text())
        deltas = refinement_choice.scores(raw, "second-action", experience_choice.STUDIES)
        self.assertIn("common-zero", study.report(raw))
        self.assertEqual(tuple(deltas), study.CASES[1:])
        for row in raw["runs"]:
            self.assertEqual(row["parameters"], 4058)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
        previous = json.loads(study.scale_current.SOURCE.read_text())
        recorded = {r["init"]: r["sha256"] for r in previous["runs"] if r["case"] == study.scale_current.DEFAULT}
        self.assertEqual(recorded, {r["init"]: r["sha256"] for r in raw["runs"] if r["case"] == "base"})
        raw["runs"][0]["delayed"][0]["mean"] += 0.01
        with self.assertRaises(ValueError):
            study.report(raw)
