"""Verify the branch loss against independent simulator trajectories and derivatives."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import balanced, screen
from lab.continual import rank_training as rank
from lab.continual.context import ContextAgent, examples
from lab.continual.data import LENGTH, SHAPES, datasets
from lab.continual.goals import _score, shifted_examples
from lab.continual.worlds import FAMILIES, Batch
from lab.transfer.model import SCALE


class RankTrainingTests(unittest.TestCase):
    def setUp(self):
        self.net = balanced.BalancedProbe(39, "motion", True, width=8, features=7)
        self.net.importance[-1][:] = np.linspace(-0.25, 0.3, 7)
        self.batch = tuple(x[::5] for x in rank.dataset(42, 2, 4, self.net.history))

    def test_packed_history_and_main_command_match_unbranched_episodes(self):
        regular = datasets(42, 16, shapes=SHAPES, prepare=shifted_examples(examples, 42))
        for i, (prefix, actions, labels) in enumerate(regular):
            rows = np.arange(rank.STRIDE - 1, len(prefix), rank.STRIDE)
            for zero in (False, True):
                p, u, y = rank.dataset(42, i, 4, 8, zero=zero)
                np.testing.assert_array_equal(p, prefix[rows])
                np.testing.assert_array_equal(u[:, 0], actions[rows])
                np.testing.assert_array_equal(u[:, 1], 0 if zero else -actions[rows])
                np.testing.assert_array_equal(y[:, 0, 0], labels[rows])

    def test_each_endpoint_and_both_labels_reconstruct_from_the_same_prefix(self):
        sensors, motors = SHAPES[2]
        rng = np.random.default_rng([42, 611, sensors, motors])
        goals = rng.uniform(-0.55, 0.55, (4, 1, 2))
        goals[rng.permutation(4)[:1]] = 0
        for zero in (False, True):
            _, commands, target = rank.dataset(42, 2, 4, 8, zero=zero)
            row = 0
            for i, family in enumerate(FAMILIES):
                rng = np.random.default_rng([42, 30, 2, i])
                body = Batch(rng, 1, family=family, sensors=sensors, motors=motors)
                for t, action in enumerate(rng.uniform(-1, 1, (LENGTH, 1, motors))):
                    if t in rank.PREFIXES:
                        for branch, cmd in enumerate(commands[row]):
                            copied = deepcopy(body)
                            for label in target[row, branch]:
                                before = copied.observation
                                copied.step(cmd[None])
                                np.testing.assert_array_equal(label[:-1], (copied.observation - before)[0])
                                self.assertAlmostEqual(label[-1], _score(copied.observation, goals[i])[0])
                        row += 1
                    body.step(action)
            self.assertEqual(row, len(target))

    def test_custom_sensor_shape_and_relabelled_branches(self):
        shapes = ((10, 5),)
        seeded = [rank.collect(65, 0, i, 1, zero=True, shapes=shapes) for i in range(len(FAMILIES))]
        observations, actions, endpoints = (np.concatenate(col) for col in zip(*seeded, strict=True))
        readings = np.concatenate((observations, endpoints.reshape(4, -1, 10)), axis=1)
        rewards = shifted_examples(lambda x, a, r, h: r, 65)(readings, actions, np.empty((4, 64)), 8)
        manual = rank.pack_branches(observations, actions, endpoints, rewards, 8, zero=True)
        direct = rank.dataset(65, 0, 4, 8, zero=True, shapes=shapes)
        for observed, expected in zip(manual, direct, strict=True):
            np.testing.assert_array_equal(observed, expected)
        self.assertEqual([x.shape for x in manual], [(32, 9, 27), (32, 2, 5), (32, 2, 2, 11)])
        rewards[:, LENGTH:] += 1
        prefix, commands, labels = rank.pack_branches(observations, actions, endpoints, rewards, 8, zero=True)
        np.testing.assert_array_equal(prefix, manual[0])
        np.testing.assert_array_equal(commands, manual[1])
        np.testing.assert_array_equal(labels[..., :-1], manual[2][..., :-1])
        np.testing.assert_array_equal(labels[..., -1], manual[2][..., -1] + 1)
        with self.assertRaises(ValueError):
            rank.pack_branches(observations, actions, endpoints, rewards[:, :-1], 8, zero=True)

    def test_loss_equals_direct_inference_on_both_branches(self):
        agent = ContextAgent(self.net, "frozen", 3)
        losses, gaps = [], []
        for prefix, commands, labels in zip(*self.batch, strict=True):
            motors, sensors = commands.shape[-1], labels.shape[-1] - 1
            agent.connect(sensors + 1, motors)
            agent.memory[:] = prefix[:-1, motors + sensors :]
            agent.past = prefix[:-1, : motors + sensors]
            now = prefix[-1, motors : motors + sensors]
            rewards = agent.forecasts(np.append(now, 0), commands, horizon=2)
            predictions = self.net.dynamics.rollout(agent.past, commands[:, None].repeat(2, axis=1))
            observed = labels[..., :-1]
            err = rewards - labels[..., -1]
            motion = np.hypot(1, np.cumsum(predictions - observed, axis=1) / SCALE) - 1
            losses.append(np.mean(motion) + 0.5 * np.mean(err**2))
            gaps.append((np.mean(err[0]) - np.mean(err[1])) / 2)
        for strength in (0.0, 12.0, 60.0):
            loss, _ = rank.RankLoss(self.net, strength).loss_and_gradients(*self.batch)
            expected = np.mean(losses) + 0.5 * strength * np.mean(np.square(gaps))
            self.assertAlmostEqual(loss, expected, places=12)

    def test_derivatives_include_first_step_history_and_all_readout_parameters(self):
        trainer = rank.RankLoss(self.net, 12.0)
        rng = np.random.default_rng(42)
        for bias in (0.0, 5.0):
            self.net.dynamics.weights[-1][:] = bias
            _, gradients = trainer.loss_and_gradients(*self.batch)
            for i, (w, g) in enumerate(zip(self.net.weights, gradients, strict=True)):
                original = w.copy()
                direction = rng.normal(size=w.shape)
                eps = 1e-6
                w[:] = original + eps * direction
                high = trainer.loss_and_gradients(*self.batch)[0]
                w[:] = original - eps * direction
                low = trainer.loss_and_gradients(*self.batch)[0]
                w[:] = original
                with self.subTest(bias=bias, group=i):
                    self.assertAlmostEqual((high - low) / (2 * eps), (g * direction).sum(), delta=2e-8)

    def test_branch_order_is_irrelevant(self):
        p, u, y = self.batch
        model = rank.RankLoss(self.net, 12.0)
        loss, gradients = model.loss_and_gradients(p, u, y)
        reverse_loss, reverse_gradients = model.loss_and_gradients(p, u[:, ::-1], y[:, ::-1])
        self.assertAlmostEqual(loss, reverse_loss, places=13)
        for a, b in zip(gradients, reverse_gradients, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13)

    def test_mixed_training_preserves_measured_examples_and_update_count(self):
        branches, grouped = rank.dataset(42, 2, 4, self.net.history, zero=True, include_base=True)
        regular = datasets(42, 16, shapes=SHAPES, prepare=shifted_examples(examples, 42))[2]
        for expected, mixed in zip(regular, grouped, strict=True):
            np.testing.assert_array_equal(expected, mixed.reshape(expected.shape))
        combined = rank.MixedLoss(self.net, 60.0)
        for trainer, batch, grouped_batch in (
            (self.net, regular, grouped),
            (rank.RankLoss(self.net, 60.0), branches, branches),
        ):
            expected, gradients = trainer.loss_and_gradients(*batch)
            actual, mixed_gradients = combined.loss_and_gradients(*grouped_batch)
            self.assertEqual(expected, actual)
            for a, b in zip(gradients, mixed_gradients, strict=True):
                np.testing.assert_array_equal(a, b)
        for name in rank.MIXED:
            model, updates = rank.fit(8, name, episodes=16, epochs=2)
            self.assertEqual((updates, sum(w.size for w in model.weights)), (8, 4058))

    def test_observers_cannot_change_trajectory_or_each_others_scores(self):
        seed = 43
        ordinary = balanced.visit(self.net, screen.body("tracker", seed), seed)
        self.net.gains = []
        alternative = deepcopy(self.net)
        alternative.penalty = 1.0
        models = {"observer": alternative, "centered": self.net, "same": self.net}
        result = rank.compare_choices(models, screen.body("tracker", seed), seed)
        self.assertEqual(ordinary["mean"], result["mean"])
        self.assertEqual(self.net.gains, [])
        self.assertEqual(alternative.gains, [])
        self.assertEqual(len(result["samples"]), 12)
        for row in result["samples"]:
            self.assertEqual(row["choices"]["centered"], row["choices"]["same"])
            self.assertEqual(row["reward"]["centered"], row["reward"]["same"])
            self.assertLessEqual(max(row["reward"].values()), row["best"])
            self.assertLessEqual(row["zero"], row["best"])

    def test_deterministic_fit_keeps_original_architecture(self):
        for variant in ("fork", "gap", "zero"):
            model, updates = rank.fit(8, variant, episodes=16, epochs=1)
            self.assertIs(type(model), balanced.BalancedProbe)
            self.assertEqual((updates, sum(w.size for w in model.weights)), (4, 4058))
            again, _ = rank.fit(8, variant, episodes=16, epochs=1)
            for a, b in zip(model.weights, again.weights, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_invalid_inputs(self):
        for strength in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rank.RankLoss(self.net, strength)
        p, u, y = self.batch
        with self.assertRaises(ValueError):
            rank.RankLoss(self.net, 12).loss_and_gradients(p, u, y[:, :1])
        with self.assertRaises(ValueError):
            rank.fit(4, "no-such-objective", episodes=16)
        with self.assertRaises(ValueError):
            rank.fit(4, "gap", episodes=15)
        with self.assertRaises(ValueError):
            rank.fit(4, "mix_strong", episodes=16, epochs=3)
        with self.assertRaises(ValueError):
            rank.dataset(4, 2, 3, 8)
