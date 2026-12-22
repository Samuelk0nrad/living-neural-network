"""Cause and effect checks for the two exploratory studies."""

import importlib.util
import unittest

import numpy as np

from lab.continual import worlds
from lab.continual.trust import (
    distribution,
    diversity,
    generate,
    relative,
    replication,
    scenes,
    spec,
)
from lab.tests.test_trust_history import predictor


class TrainingWorlds(unittest.TestCase):
    def make(self, variant, seed=765):
        rng = np.random.default_rng(seed)
        args = (rng, 32, 2, worlds.FAMILIES[1])
        if variant == "baseline":
            return scenes.Scene(*args)
        return diversity.Mixed(*args, net=predictor(), stream=[10035, seed], recipe=variant)

    def test_report_noise_does_not_change_physics_or_true_scores_given_same_actions(self):
        clean, plain, noisy = (self.make(k) for k in ("baseline", "original", "noise"))
        rng = np.random.default_rng(998)
        differences = 0
        for _ in range(scenes.LENGTH):
            u = rng.normal(size=(32, clean.body.motors))
            before = clean.step(u)
            x, y, z = plain.step(u)
            bad = noisy.step(u)
            for a, b in zip(before, (x, y, z), strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(bad[0], x)
            np.testing.assert_array_equal(bad[2], z)
            differences += int((bad[1] != y).sum())
        self.assertGreater(differences, 0)
        self.assertLess(differences, 32 * scenes.LENGTH)

    def test_teacher_target_equals_unit_gain_response_and_other_objective_is_independent(self):
        x = self.make("teacher")
        self.assertIsNone(self.make("uncertain").teacher)
        x.mix[:] = 1
        obs, reported, actual = x.step(np.zeros((32, x.body.motors)))
        expected = predictor()._features(obs, 1.0)[0]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(reported, actual)
        independent = self.make("independent")
        independent.mix[:] = 1
        obs, _, actual = independent.step(np.zeros((32, x.body.motors)))
        np.testing.assert_allclose(actual, 2 * np.power(0.5, (obs**2).mean(1) / independent.radius**2) - 1)

    def test_matched_surprises_and_forks_in_every_variant(self):
        for case in dict.fromkeys((*diversity.TRAIN, *diversity.TEST)):
            scene = self.make(case)
            rng = np.random.default_rng(1230)
            for t in range(scenes.LENGTH):
                u = np.repeat(rng.uniform(-1, 1, (16, scene.body.motors)), 2, 0)
                rows = rng.integers(32, size=47)
                fork = scene.fork(rows)
                main = scene.step(u)
                for x, y in zip(main, fork.step(u[rows]), strict=True):
                    np.testing.assert_array_equal(x[rows], y)
                twins = np.isin(scene.kind[::2], ("outlier", "sensor-blip")) & (t <= scene.event[::2])
                for observed in main[:2]:
                    np.testing.assert_array_equal(observed[::2][twins], observed[1::2][twins])

    def test_benefits_and_losses_are_in_reward_units(self):
        menu = np.zeros((4, 3, 5))
        menu[:, :2, 0] = 1
        menu[:, 0, 1:3] = 1
        menu[:, 1, 3:] = 1
        y = np.array([[0.25, 0.75, 4], [0.25, 0.5, 4], [0.75, 0.5, 4], [0, 0, 4]])
        h = np.zeros((4, 16, 8))
        impact = distribution.impact(h, menu, y)
        self.assertEqual((impact["helped"], impact["hurt"], impact["disagree"]), (2, 1, 4))
        self.assertEqual(distribution.pool([impact])["ratio"], 3)
        self.assertEqual(impact["live"], 0.25)
        self.assertEqual(impact["prior"], 0.75)

    def test_training_seeds_and_personal_memory_never_overlap(self):
        self.assertFalse(set(replication.P.INITS).intersection(diversity.PILOTS))
        self.assertFalse(set(replication.P.INITS).intersection(spec.FITS))
        self.assertEqual([x for i in replication.P.INITS for x in replication.P.seeds(i)], list(range(180000, 180096)))
        h = np.ones((5, 16, 8))
        for case in replication.CASES:
            out = replication.history_for(case, h)
            np.testing.assert_array_equal(out, 0 if case in replication.BLANK else 1)
        np.testing.assert_array_equal(h, 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "training environment")
    def test_blank_history_is_removed_during_training_and_deployment(self):
        rng = np.random.default_rng(142)
        h = rng.normal(size=(17, 16, 8))
        h[..., 0] = 1
        menu = rng.normal(size=(17, 21, 5))
        menu[..., 0] = 1
        y = rng.normal(size=menu.shape[:2])
        for case in replication.BLANK:
            w = relative.fit("relative-regret", replication.history_for(case, h), menu, y, seed=547)
            rule = replication.Rank(case, w)
            np.testing.assert_array_equal(rule.scores(h, menu), rule.scores(h * 1e6, menu))
            np.testing.assert_array_equal(rule.scores(h, menu), relative.scores("relative-regret", w, h * 0, menu))
            self.assertEqual(
                generate.digest(w), generate.digest(relative.fit("relative-regret", h * 0, menu, y, seed=547))
            )
