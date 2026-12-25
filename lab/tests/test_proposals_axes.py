"""Mechanics, feedback timing and paired accounting on independent slider worlds."""

import unittest
from itertools import product

import numpy as np

from lab.continual.proposals import axes


class Sliders(unittest.TestCase):
    def test_paired_worlds_and_isolated_motor_effects(self):
        for seed in (230000, 230023):
            ref = axes.Sliders(seed, 16, 0, False)
            for width in axes.PORTS:
                body = axes.Sliders(seed, width, 2, True)
                for key in ("signs", "gain", "drag", "target"):
                    np.testing.assert_array_equal(getattr(body, key), getattr(ref, key)[:width])
                np.testing.assert_array_equal(body.wiring, ref.wiring[ref.wiring < width])
                self.assertTrue(((abs(body.target) >= 0.4) & (abs(body.target) <= 0.8)).all())
                for j, motor in enumerate(body.wiring):
                    test = axes.Sliders(seed, width, 0, False)
                    test.step(np.eye(width)[motor])
                    np.testing.assert_array_equal(np.flatnonzero(test.position), [j])
                    self.assertEqual(np.sign(test.position[j]), test.signs[j])

    def test_scalar_delay_damping_and_tick_rewards(self):
        for delay in (0, 2):
            body = axes.Sliders(230001, 4, delay, False)
            command = [0.0] * 4
            x, v = [0.0] * 4, [0.0] * 4
            for action in ([-1, 0.5, 0.25, 1], [1, 0, -0.5, 0], [0] * 4, [0] * 4):
                rewards = []
                for tick in range(4):
                    applied = command if tick < delay else action
                    for i in range(4):
                        drive = body.gain[i] * body.signs[i] * applied[body.wiring[i]]
                        v[i] += 0.02 * (drive - body.drag[i] * v[i])
                        x[i] += 0.02 * v[i]
                    mse = sum((x[i] - body.target[i]) ** 2 for i in range(4)) / 4
                    rewards.append(2 / (1 + mse / 0.36) - 1)
                self.assertAlmostEqual(body.step(action), sum(rewards) / 4, places=14)
                np.testing.assert_array_equal(body.velocity, v)
                np.testing.assert_array_equal(body.position, x)
                np.testing.assert_array_equal(body.observation, body.target - x)
                command = action

    def test_rails_and_release(self):
        body = axes.Sliders(230001, 2, 0, False)
        drive = np.empty(2)
        drive[body.wiring] = body.signs * [1, -1]
        for _ in range(60):
            body.step(drive)
        np.testing.assert_array_equal(body.position, [1.5, -1.5])
        np.testing.assert_array_equal(body.velocity, [0, 0])
        contacts = body.contacts
        self.assertGreater(contacts, 0)
        body.step(drive)
        self.assertEqual(body.contacts, contacts + 8)
        body.step(-drive)
        self.assertTrue((abs(body.position) < 1.5).all())
        self.assertEqual(body.contacts, contacts + 8)

    def test_goal_reversal_changes_feedback_only_after_the_51st_choice(self):
        for delay in (0, 2):
            fixed, changed = [axes.Sliders(230003, 8, delay, g) for g in (False, True)]
            drive = np.zeros(8)
            drive[fixed.wiring] = np.sign(fixed.target) * fixed.signs * 0.02
            for _ in range(50):
                self.assertEqual(fixed.step(drive), changed.step(drive))
            np.testing.assert_array_equal(fixed.observation, changed.observation)
            self.assertGreater(fixed.step(drive), changed.step(drive))
            np.testing.assert_array_equal(fixed.position, changed.position)
            np.testing.assert_allclose(fixed.observation - changed.observation, 2 * fixed.target)
            changed.step(drive)
            np.testing.assert_array_equal(changed.target, -fixed.target)

    def test_invalid_inputs_cannot_advance_state(self):
        for args in ((1, 0, True), (2, 1, False), (2, 2, 1)):
            with self.assertRaises(ValueError):
                axes.Sliders(230001, *args)
        body = axes.Sliders(230001, 2, 0, False)
        for cmd in ([1], [[1, 1]], [1, 1.01], [np.nan, 0], [0, -np.inf]):
            with self.assertRaises(ValueError):
                body.step(cmd)
        self.assertEqual(body.step_number, 0)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = axes.read()

    def test_grid_size_and_empirical_reproduction(self):
        self.assertEqual(self.data["reward"].shape, (12, 2, 4, 2, 2, 8, 100))
        self.assertEqual(self.data["proposals"].sum(), 5_376_000)
        self.assertEqual(self.data["seeds"].ravel().tolist(), list(range(230000, 230024)))
        for d, g in product((0, 1), repeat=2):
            actual = axes.visit(1020, "passive", 230000, 2, 2 * d, bool(g), axes.draws(230000, 2))
            for field, value in actual.items():
                np.testing.assert_array_equal(value, self.data[field][0, 0, 0, d, g, -1])
        actual = axes.visit(1020, "refine-slope", 230000, 16, 2, True, axes.draws(230000, 16))
        for field, value in actual.items():
            np.testing.assert_array_equal(value, self.data[field][0, 0, 3, 1, 1, 2])

    def test_invalid_grid_and_tampered_measurements(self):
        for field, index, value in (
            ("seeds", (0, 0), 230001),
            ("ports", 1, 5),
            ("models", (0, 1), "changed"),
            ("power", (0, 0, 0, 0, 0, -1), 0.1),
            ("reward", (0, 0, 0, 0, 0, -1, 88), 0.99),
            ("reward", (0, 0, 0, 0, 0, 0, 1), np.nan),
            ("proposals", (0, 0, 0, 0, 0, 1), 2001),
            ("contacts", (0, 0, 0, 0, 0, 1), 801),
            ("prefix", (0, 0, 0, 0, 0, 1), "0" * 64),
            ("commands", (0, 0, 0, 0, 0, 1), "missing"),
        ):
            with self.subTest(field=field):
                change = self.data[field].copy()
                change[index] = value
                with self.assertRaises(ValueError):
                    axes.validate({**self.data, field: change})
        with self.assertRaises(ValueError):
            axes.validate({**self.data, "power": self.data["power"][:-1]})

    def test_whole_fit_intervals_and_tables(self):
        self.assertTrue(axes.PAGE.read_text().endswith(axes.tables(self.data) + "\n"))
        result = axes.summary(self.data)
        draws = np.random.default_rng(11182).choice(12, size=(20000, 12))
        weights = np.array([(draws == j).sum(axis=1) / 12 for j in range(12)])
        for label, width in (("all", slice(None)), ("16", slice(3, 4))):
            source = self.data["reward"][:, :, width, :, :, :, 50:]
            delta = (source[..., 2, :] - source[..., 0, :]).reshape(12, -1).mean(1)
            lo, hi = np.quantile(delta @ weights, [0.025, 0.975])
            actual = result[label]["refine-slope"]["baseline"]
            self.assertAlmostEqual(actual["delta"], delta.mean())
            self.assertEqual(actual["wins"], int((delta > 0).sum()))
            self.assertAlmostEqual(actual["low"], lo)
            self.assertAlmostEqual(actual["high"], hi)

    def test_coasting_replay_starts_after_identical_feedback(self):
        x = axes.read_coast(self.data)
        q = x["proposals"]
        self.assertTrue((q[..., :-1] == 1019).all())
        self.assertTrue((q[..., -1] == 0).all())
        replay = axes.visit(1020, "direct-select", 230000, 4, 2, True, axes.draws(230000, 4), coast=True)
        for field in ("prefix", "reward", "proposals"):
            np.testing.assert_array_equal(x[field][0, 0, 1, 1, 1], replay[field])
        perturbed = x["reward"].copy()
        perturbed[0, 0, 1, 1, 1, 50] += 1e-5
        with self.assertRaises(ValueError):
            axes.check_coast(self.data, {**x, "reward": perturbed})
        with self.assertRaises(ValueError):
            axes.check_coast(self.data, {**x, "proposals": q + 1})
