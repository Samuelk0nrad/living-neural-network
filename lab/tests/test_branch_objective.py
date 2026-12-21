"""Check the command preference against direct forecasts and numerical derivatives."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import balanced, core, rank_training
from lab.continual import branch_objective as study
from lab.continual.context import ContextAgent


class PreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = rank_training.dataset(42, 2, 4, 8, zero=True)
        cls.base = tuple(x[::5] for x in examples)
        cls.mask = np.array([True, False, True, True, False, True, True])
        cls.gap = np.array([0.03, np.nan, -0.07, 0.0, 0.6, 0.15, -0.02])
        cls.batch = study.dataset(cls.base, cls.mask, cls.gap)

    def setUp(self):
        self.net = balanced.BalancedProbe(39, "motion", True, width=8, features=7)
        self.net.importance[-1][:] = np.linspace(-0.25, 0.3, 7)
        self.objective = study.PreferenceLoss(self.net)

    def test_weights_at_ties_and_saturation(self):
        gap = np.array([0.03, -0.03, 0, 0.03, 0.03])
        predicted = np.array([0, 0, 0.1, 1000, -1000])
        with np.errstate(over="raise", invalid="raise"):
            loss, derivative = study.preference(predicted, gap, 60.0)
        np.testing.assert_allclose(derivative, [-0.45, 0.45, 0, 0, -0.9])
        self.assertAlmostEqual(loss[0], 30 * 0.03**2 * np.log(2))
        np.testing.assert_allclose(loss[2:], [0, 0, 900])

    def test_targets_are_the_only_change_and_shuffle_with_their_forks(self):
        packed, actions, target = self.batch
        self.assertIs(packed, self.base[0])
        self.assertIs(actions, self.base[1])
        np.testing.assert_array_equal(target[..., :-1], self.base[2])
        expected = np.where(self.mask, self.gap, 0.0)
        np.testing.assert_array_equal(target[..., -1], np.broadcast_to(expected[:, None, None], (7, 2, 2)))
        indices = np.array([4, 2, 0, 6])
        selected = study.dataset(tuple(x[indices] for x in self.base), self.mask[indices], self.gap[indices])
        np.testing.assert_array_equal(selected[2], target[indices])

    def test_loss_adds_measured_logistic_terms_over_the_full_minibatch(self):
        extra = []
        for i, (prefix, commands, labels) in enumerate(zip(*self.base, strict=True)):
            sensors, motors = labels.shape[-1] - 1, commands.shape[-1]
            agent = ContextAgent(self.net, "frozen", 3)
            agent.connect(sensors + 1, motors)
            agent.memory[:] = prefix[:-1, motors + sensors :]
            agent.past = prefix[:-1, : motors + sensors]
            now = prefix[-1, motors : motors + sensors]
            values = agent.forecasts(np.append(now, 0), commands, horizon=2)
            p = values[0].mean() - values[1].mean()
            g = self.gap[i] if self.mask[i] else 0.0
            extra.append(30 * 0.03 * abs(g) * np.logaddexp(0, -np.sign(g) * p / 0.03))
        original, _ = rank_training.RankLoss(self.net, 60).loss_and_gradients(*self.base)
        actual, _ = self.objective.loss_and_gradients(*self.batch)
        self.assertAlmostEqual(actual, original + np.mean(extra), places=12)

    def test_zero_weight_and_inactive_forks_are_exact(self):
        # Alternate active and inactive batches on the same trainer.
        self.objective.loss_and_gradients(*self.batch)
        for strength, mask, gap in (
            (60, np.zeros_like(self.mask), self.gap),
            (60, self.mask, np.zeros_like(self.gap)),
            (0, self.mask, self.gap),
        ):
            batch = study.dataset(self.base, mask, gap)
            objective = self.objective if strength else study.PreferenceLoss(self.net, 0)
            original, reference = rank_training.RankLoss(self.net, strength).loss_and_gradients(*self.base)
            loss, gradients = objective.loss_and_gradients(*batch)
            self.assertEqual(loss, original)
            for actual, expected in zip(gradients, reference, strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_inactive_examples_keep_their_full_primary_gradients_in_a_mixed_batch(self):
        x, y = self.objective.loss_and_gradients(*self.batch)
        reference = rank_training.RankLoss(self.net, 60.0)
        values = []
        for i in range(len(self.mask)):
            active = self.mask[i] and self.gap[i] != 0
            loss = self.objective if active else reference
            source = self.batch if active else self.base
            values.append(loss.loss_and_gradients(*(array[i : i + 1] for array in source)))
        self.assertAlmostEqual(x, np.mean([item[0] for item in values]), places=12)
        for j, actual in enumerate(y):
            expected = np.mean([item[1][j] for item in values], axis=0)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)

    def test_swap_command_and_zero_and_negate_the_signed_gap(self):
        packed, actions, target = self.base
        reverse = study.dataset((packed, actions[:, ::-1], target[:, ::-1]), self.mask, -self.gap)
        original, reference = self.objective.loss_and_gradients(*self.batch)
        loss, gradients = self.objective.loss_and_gradients(*reverse)
        self.assertAlmostEqual(loss, original, places=12)
        for actual, expected in zip(gradients, reference, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-13)

    def test_directional_derivatives_for_every_parameter_group_and_clipped_history(self):
        rng = np.random.default_rng(42)
        eps = 1e-6
        for bias in (0.0, 5.0):
            self.net.dynamics.weights[-1][:] = bias
            _, gradients = self.objective.loss_and_gradients(*self.batch)
            for i, (w, gradient) in enumerate(zip(self.net.weights, gradients, strict=True)):
                original = w.copy()
                direction = rng.normal(size=w.shape)
                w[:] = original + eps * direction
                high = self.objective.loss_and_gradients(*self.batch)[0]
                w[:] = original - eps * direction
                low = self.objective.loss_and_gradients(*self.batch)[0]
                w[:] = original
                with self.subTest(bias=bias, group=i):
                    self.assertAlmostEqual((high - low) / (2 * eps), (gradient * direction).sum(), delta=2e-8)

    def test_inactive_minibatches_reproduce_short_training(self):
        reference = deepcopy(self.net)
        inactive = study.dataset(self.base, np.zeros_like(self.mask), self.gap)
        steps = core.train(self.objective, [inactive], 42, epochs=1, batch=4)
        other = core.train(rank_training.RankLoss(reference, 60.0), [self.base], 42, epochs=1, batch=4)
        self.assertEqual(steps, other)
        for weight, expected in zip(self.net.weights, reference.weights, strict=True):
            np.testing.assert_array_equal(weight, expected)

    def test_reject_ambiguous_gap_or_mask(self):
        for mask, gap in (
            (self.mask.astype(int), self.gap),
            (self.mask[:, None], self.gap),
            (self.mask, self.gap[:-1]),
            (np.ones_like(self.mask), self.gap),
        ):
            with self.assertRaises(ValueError):
                study.dataset(self.base, mask, gap)
        packed, actions, labels = self.batch
        invalid = labels.copy()
        invalid[0, 0, 0, -1] += 1
        with self.assertRaises(ValueError):
            self.objective.loss_and_gradients(packed, actions, invalid)


if __name__ == "__main__":
    unittest.main()
