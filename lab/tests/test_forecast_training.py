"""Cross-check rollout gradients, measured-prefix isolation and matched branch labels."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import (
    balanced,
    center_path,
    diverse_training,
    forecast_training,
    rank_training,
    reached_branches,
    screen,
)
from lab.continual.context import examples
from lab.continual.worlds import generate


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(108)
        self.data = generate(self.rng, 3, 16, family="contact", sensors=5, motors=3)
        self.model = balanced.BalancedProbe(1, "motion", True, width=6, features=5)
        self.model.importance[-1][:] = self.rng.normal(0, 0.3, 5)

    def test_one_and_two_steps_match_the_original_objectives(self):
        for h in (1, 2):
            new = forecast_training.ForecastLoss(self.model, h)
            batch = forecast_training.blocks(h)(*self.data, 8)
            loss, gradients = new.loss_and_gradients(*batch)
            if h == 1:
                reference = self.model.loss_and_gradients(*examples(*self.data, 8))
            else:
                reference = center_path.PairLoss(self.model, "path").loss_and_gradients(*batch)
            self.assertAlmostEqual(loss, reference[0], places=13)
            for x, y in zip(gradients, reference[1], strict=True):
                np.testing.assert_allclose(x, y, atol=1e-13, rtol=1e-11)

    def test_forecast_clipping_discount_and_truncated_histories(self):
        trainer = forecast_training.ForecastLoss(self.model, 8, 0.75)
        batch = forecast_training.blocks(8)(*self.data, 8)
        for bias in (0.0, 4.7):
            self.model.dynamics.weights[-1][:] = bias
            _, gradients = trainer.loss_and_gradients(*batch)
            for i, (w, gradient) in enumerate(zip(self.model.weights, gradients, strict=True)):
                original = w.copy()
                direction = self.rng.normal(size=w.shape)
                w[:] = original + direction * 1e-6
                high = trainer.loss_and_gradients(*batch)[0]
                w[:] = original - direction * 1e-6
                low = trainer.loss_and_gradients(*batch)[0]
                w[:] = original
                with self.subTest(bias=bias, group=i):
                    self.assertAlmostEqual((high - low) / 2e-6, float((direction * gradient).sum()), delta=4e-8)

    def test_later_measured_prefixes_are_inaccessible(self):
        batch = forecast_training.blocks(4)(*self.data, 8)
        trainer = forecast_training.ForecastLoss(self.model, 4)
        loss, gradients = trainer.loss_and_gradients(*batch)
        other = deepcopy(batch)
        other[0][:, 1:] = np.nan
        measured, changed = trainer.loss_and_gradients(*other)
        self.assertEqual(loss, measured)
        for expected, actual in zip(gradients, changed, strict=True):
            np.testing.assert_array_equal(expected, actual)
        other[-1][:, -1, -1] += 0.7
        self.assertNotEqual(loss, trainer.loss_and_gradients(*other)[0])

    def test_training_budget_and_errors(self):
        net, steps = forecast_training.fit(7, episodes=16, epochs=2, horizon=4)
        self.assertEqual((steps, sum(w.size for w in net.weights)), (8, 4058))
        for bad in (0, 3, 0.9):
            with self.assertRaises(ValueError):
                forecast_training.blocks(bad)(*self.data, 8)
        with self.assertRaises(ValueError):
            forecast_training.ForecastLoss(self.model, 4, discount=0)
        with self.assertRaises(ValueError):
            forecast_training.fit(9, horizon=3)
        with self.assertRaises(ValueError):
            screen.seeds(340)
        self.assertEqual([s for i in screen.INITS for s in screen.seeds(i)], list(range(43000, 43012)))

    def test_achieved_goal_has_same_past_and_first_label_with_or_without_a_fork(self):
        for variant in ("future", "future-view-wide"):
            shape_id = 2 if variant == "future" else 3
            shapes = diverse_training.WIDE if variant.endswith("wide") else rank_training.SHAPES
            original = diverse_training.datasets(43, 64, shapes=shapes, prepare=diverse_training.augment(43, variant))[
                shape_id
            ]
            # Undo the ordinary block layout and look up real commands at the fork locations.
            actual = [
                x.reshape(16, 32, *x.shape[2:])[:, rank_training.PREFIXES].reshape(-1, *x.shape[2:]) for x in original
            ]
            for zero in (False, True):
                past, commands, labels = reached_branches.dataset(43, shape_id, 16, 8, variant=variant, zero=zero)
                np.testing.assert_allclose(past, actual[0], atol=1e-13)
                np.testing.assert_array_equal(commands[:, 0], actual[1])
                np.testing.assert_allclose(labels[:, 0, 0], actual[2], atol=1e-13)
                np.testing.assert_array_equal(
                    commands[:, 1], np.zeros_like(commands[:, 0]) if zero else -commands[:, 0]
                )
        with self.assertRaises(ValueError):
            reached_branches.dataset(43, 1, 16, 8, variant="bad")
        net, steps = reached_branches.fit(9, "future", episodes=16, epochs=1)
        self.assertEqual((steps, sum(w.size for w in net.weights)), (4, 4058))
