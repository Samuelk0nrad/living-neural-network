"""Check both pretraining losses against independent forecasts and numerical derivatives."""

import unittest
from copy import deepcopy

import numpy as np

from lab.continual import balanced, center_path, demo
from lab.continual.context import examples
from lab.continual.core import advance
from lab.continual.lifetime import STEPS, schedule
from lab.continual.polar import PolarArm
from lab.continual.worlds import generate
from lab.transfer.model import SCALE


class CenterPathTests(unittest.TestCase):
    def setUp(self):
        self.data = generate(np.random.default_rng(42), 4, 12, family="contact", sensors=5, motors=3)
        self.batch = center_path.pairs(*self.data, 8)
        self.net = balanced.BalancedProbe(72, "motion", True, width=8, features=7)
        # Activate the entire gain path before checking its gradients.
        self.net.importance[-1][:] = np.linspace(-0.3, 0.4, 7)
        self.path = center_path.PairLoss(self.net, "path")

    def test_pairs_preserve_measured_histories_and_one_step_gradients(self):
        rows = examples(*self.data, 8)
        for paired, original in zip(self.batch, rows, strict=True):
            np.testing.assert_array_equal(paired.reshape(original.shape), original)
        teacher = center_path.PairLoss(self.net, "teacher")
        self.assertIs(teacher.weights, self.net.weights)
        expected_loss, expected_gradients = self.net.loss_and_gradients(*rows)
        observed_loss, observed_gradients = teacher.loss_and_gradients(*self.batch)
        self.assertEqual(observed_loss, expected_loss)
        for observed, expected in zip(observed_gradients, expected_gradients, strict=True):
            np.testing.assert_array_equal(observed, expected)
        x, u, r = self.data
        with self.assertRaises(ValueError):
            center_path.pairs(x[:, :-1], u[:, :-1], r[:, :-1], 8)
        with self.assertRaises(ValueError):
            teacher.loss_and_gradients(*(x[:, :1] for x in self.batch))

    def test_second_measured_history_cannot_affect_open_loop_loss_or_gradient(self):
        loss, gradients = self.path.loss_and_gradients(*self.batch)
        packed, commands, labels = deepcopy(self.batch)
        packed[:, 1] = np.nan
        changed_loss, changed_gradients = self.path.loss_and_gradients(packed, commands, labels)
        self.assertEqual(loss, changed_loss)
        for actual, expected in zip(changed_gradients, gradients, strict=True):
            np.testing.assert_array_equal(actual, expected)
        # The second measured reward is used as a target.
        labels[:, 1, -1] += 2
        self.assertNotEqual(loss, self.path.loss_and_gradients(packed, commands, labels)[0])

    def test_loss_matches_sequential_predictions_with_one_measured_correction(self):
        # Reconstruct each trajectory directly from the simulator records. No
        # vectorized gradient or pairing helpers enter this reference.
        observations, commands, rewards = self.data
        terms = []
        for x, u, r in zip(observations, commands, rewards, strict=True):
            history = np.zeros((8, 8))
            memory = np.zeros((8, 7))
            for i in range(0, len(u), 2):
                correction = self.net.adjust(memory, history)
                imagined, reading = history, x[i]
                for j in (i, i + 1):
                    change = self.net.dynamics.predict(imagined, u[None, j])[0]
                    reading = reading + change
                    value = self.net.score(reading[None], correction)[0]
                    motion = np.mean(np.hypot(1, (reading - x[j + 1]) / SCALE) - 1)
                    terms.append(motion + 0.5 * (value - r[j]) ** 2)
                    imagined = advance(imagined, u[j], change)
                for j in (i, i + 1):
                    history = advance(history, u[j], x[j + 1] - x[j])
                    memory[:-1] = memory[1:]
                    memory[-1] = np.r_[x[j + 1], r[j], 1]
        loss, _ = self.path.loss_and_gradients(*self.batch)
        self.assertAlmostEqual(loss, float(np.mean(terms)), places=13)

    def test_every_gradient_group_with_and_without_clipped_history(self):
        rng = np.random.default_rng(73)
        for bias in (0.0, 5.0):
            self.net.dynamics.weights[-1][:] = bias
            _, gradients = self.path.loss_and_gradients(*self.batch)
            for i, (w, g) in enumerate(zip(self.net.weights, gradients, strict=True)):
                original = w.copy()
                direction = rng.normal(size=w.shape)
                eps = 1e-6
                w[:] = original + eps * direction
                high = self.path.loss_and_gradients(*self.batch)[0]
                w[:] = original - eps * direction
                low = self.path.loss_and_gradients(*self.batch)[0]
                w[:] = original
                with self.subTest(bias=bias, group=i):
                    self.assertAlmostEqual((high - low) / (2 * eps), (g * direction).sum(), delta=2e-8)

    def test_small_paired_training_preserves_size_and_eval_freezes_both_weight_sets(self):
        models, steps = center_path.fit(8, episodes=16, epochs=2)
        self.assertEqual(steps, 8)
        saved = deepcopy(models)
        self.assertEqual(set(models), {"teacher", "path"})
        self.assertFalse(np.array_equal(models["teacher"].weights[0], models["path"].weights[0]))
        row = center_path.trial(models, "polar", 74)
        for key, model in models.items():
            self.assertEqual(sum(w.size for w in model.weights), 4058)
            for current, original in zip(model.weights, saved[key].weights, strict=True):
                np.testing.assert_array_equal(current, original)
            self.assertEqual(row[key], balanced.visit(model, PolarArm(74), 74))
        for key in ("neutral", "random"):
            body = PolarArm(74)
            draws = schedule(74, 0, body.motors, STEPS, grid=False)
            rewards = [body.step(u if key == "random" else np.zeros(body.motors)) for _, u, _ in draws]
            self.assertEqual(row[key]["mean"], float(np.mean(rewards)))

    def test_first_pair_of_checkpoints_reproduces_the_saved_polar_visit(self):
        from lab.continual.results import read

        record = read("center-path")["runs"][0]
        self.assertEqual((record["init"], record["updates"], record["parameters"]), (320, 8192, 4058))
        first = next(t for t in record["trials"] if t["body"] == "polar" and t["seed"] == 42000)
        for key in ("teacher", "path"):
            model = demo.load(demo.FOLDER / f"center-{key}-320.npz", centered=True)
            self.assertEqual(first[key], balanced.visit(model, PolarArm(42000), 42000))
