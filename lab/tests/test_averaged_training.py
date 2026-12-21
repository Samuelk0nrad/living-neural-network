"""Numerical checks for averaging a single optimizer trajectory."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import averaged_training as study
from lab.continual import balanced, core, latency_training


class AveragedTrainingTests(unittest.TestCase):
    def test_running_sums_match_direct_suffix_geometric_and_epoch_means(self):
        samples = np.random.default_rng(340).normal(size=(8192, 4))
        samples[:, 0] = 3.25
        samples[:, 1] = np.arange(8192)
        bank = study.Averages(8192, 8, 4)
        for sample in samples:
            bank.add(sample)
        results = bank.results()
        self.assertEqual(set(results), set(study.CASES) - {"final"})
        for n in study.SUFFIXES:
            np.testing.assert_allclose(results[f"mean-{n}"], samples[-n:].mean(axis=0), atol=1e-14)
        for h in study.HALF_LIVES:
            weights = 2 ** (-np.arange(8191, -1, -1) / h)
            expected = np.average(samples, axis=0, weights=weights)
            np.testing.assert_allclose(results[f"ema-{h}"], expected, atol=1e-12, rtol=1e-12)
        endpoints = samples[[5119, 6143, 7167, 8191]]
        np.testing.assert_array_equal(results["endpoints"], endpoints.mean(axis=0))

    def test_average_uses_every_post_update_state_of_the_unchanged_optimizer(self):
        points = []
        original_update = core.Adam.update

        def capture(optimizer, *args):
            original_update(optimizer, *args)
            points.append(study.flatten(optimizer.model.weights))

        with patch.object(core.Adam, "update", capture):
            expected, steps = latency_training.fit(341, "ends", ticks=4, episodes=32, epochs=4)
        models, updates = study.fits(341, episodes=32, epochs=4)
        self.assertEqual(steps, 32)
        self.assertEqual(steps, updates)
        self.assertEqual(len(points), steps)
        np.testing.assert_array_equal(study.flatten(models["final"].weights), study.flatten(expected.weights))
        np.testing.assert_allclose(study.flatten(models["mean-32"].weights), np.mean(points, axis=0), atol=1e-14)
        np.testing.assert_allclose(
            study.flatten(models["endpoints"].weights), np.mean(points[7::8], axis=0), atol=1e-14
        )
        for model in models.values():
            self.assertEqual(sum(w.size for w in model.weights), 4058)
            self.assertIs(model.dynamics.weights[0], model.weights[0])
        before = study.flatten(models["mean-32"].weights)
        models["final"].weights[0][:] = 0
        np.testing.assert_array_equal(study.flatten(models["mean-32"].weights), before)

    def test_checkpoint_mismatch_fails_before_saving_any_alternative(self):
        original = balanced.BalancedProbe(342, "motion", True)
        changed = balanced.BalancedProbe(342, "motion", True)
        changed.weights[0].flat[0] = np.nextafter(changed.weights[0].flat[0], 1)
        models = dict.fromkeys(study.CASES, changed)
        with (
            patch.object(study, "fits", return_value=(models, 8192)),
            patch.object(study.demo, "load", return_value=original),
            patch.object(study.demo, "save") as save,
        ):
            with self.assertRaisesRegex(ValueError, "Unaveraged weights differ"):
                study.build(342, Path("."), Path("."))
            save.assert_not_called()

    def test_reject_incomplete_and_extra_updates(self):
        for total, epochs in ((0, 4), (30, 8), (10, 2)):
            with self.assertRaises(ValueError):
                study.Averages(total, epochs, 1)
        bank = study.Averages(4, 4, 1)
        with self.assertRaises(ValueError):
            bank.results()
        for _ in range(4):
            bank.add(np.ones(1))
        with self.assertRaises(ValueError):
            bank.add(np.ones(1))
