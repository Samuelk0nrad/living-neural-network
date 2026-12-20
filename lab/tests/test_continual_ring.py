import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, ring, wire_path
from lab.continual.lifetime import STEPS, GeneratedBody, schedule
from lab.continual.wire_memory import WireAgent, WireMemory
from lab.continual.worlds import FAMILIES


class RingTests(unittest.TestCase):
    def test_radius_and_both_offline_windows(self):
        readings = np.array([[0, 0, 1, 2, 3], [0.6, 0, 4, 5, 6], [0, -0.3, 0, 0, 0], [0.36, 0.48, 0, 4, 0]])
        np.testing.assert_allclose(ring.ring_reward(readings), [-0.6, 1, 0, 1], atol=1e-15)
        measurements = np.repeat(readings, 50, axis=0)
        result = ring.scores(measurements)
        self.assertAlmostEqual(result["center"]["mean"], 0.4)
        self.assertAlmostEqual(result["center"]["late"], 0.3)
        self.assertAlmostEqual(result["ring"]["mean"], 0.35)
        self.assertAlmostEqual(result["ring"]["late"], 0.5)
        for family, feedback in (("cable", "ring"), ("rover", "ring"), ("slide", "other")):
            with self.assertRaises(ValueError):
                ring.RingTrial(family, 3, feedback)

    def test_feedback_cannot_change_physics_or_reveal_a_new_reading(self):
        for name in FAMILIES:
            reference = GeneratedBody(name, 5, sensors=5, motors=3)
            center, circle = (ring.RingTrial(name, 5, feedback) for feedback in ring.FEEDBACK)
            self.assertEqual((circle.motors, circle.observation.shape), (3, (5,)))
            np.testing.assert_array_equal(center.observation, circle.observation)
            received = []
            for action in np.random.default_rng(5).uniform(-1, 1, (STEPS, 3)):
                expected = reference.step(action)
                self.assertEqual(center.step(action), expected)
                reward = circle.step(action)
                np.testing.assert_array_equal(center.observation, reference.observation)
                np.testing.assert_array_equal(circle.observation, reference.observation)
                x, y = reference.observation[:2]
                self.assertAlmostEqual(reward, 2 / (1 + ((np.hypot(x, y) - 0.6) / 0.3) ** 2) - 1, places=14)
                received.append([expected, reward])
            self.assertEqual(ring.scores(np.array(center.readings)), ring.scores(np.array(circle.readings)))
            for i, key in enumerate(ring.FEEDBACK):
                summary = ring.scores(np.array(center.readings))[key]
                self.assertAlmostEqual(summary["mean"], np.mean(np.array(received)[:, i]))
                self.assertAlmostEqual(summary["late"], np.mean(np.array(received)[100:, i]))

    def test_frozen_wire_is_reward_blind_but_temporary_fit_can_respond(self):
        frozen = ring.pair(WireMemory(3), "frozen", "slide", 3)
        self.assertEqual(frozen["center"], frozen["ring"])
        self.assertEqual(frozen["changed"], 0)
        self.assertIsNone(frozen["first_change"])
        model = balanced.BalancedProbe(3, "motion", False)
        result = ring.pair(model, "frozen", "slide", 3)
        self.assertGreater(result["changed"], 0)
        self.assertGreater(result["first_change"], 8)
        self.assertLessEqual(result["changed"], result["plans"])
        self.assertEqual(result["plans"], sum(not e for e, _, _ in schedule(3, 0, 3, STEPS, grid=False)))
        self.assertEqual(result["plans"], frozen["plans"])

    def test_scoring_check_accepts_roundoff_and_rejects_a_changed_reward(self):
        model = WireMemory(3)

        def replay(offset):
            def reported(*args, **kwargs):
                summary, reward = visit_body(*args, **kwargs)
                summary["late"] += offset
                return summary, reward

            with patch.object(ring, "STEPS", 12), patch.object(ring, "visit_body", reported):
                return ring.pair(model, "frozen", "contact", 5)

        visit_body = ring.visit_body
        self.assertEqual(replay(np.finfo(float).eps)["changed"], 0)
        with self.assertRaisesRegex(ValueError, "Offline scoring"):
            replay(0.001)

    def test_online_copies_update_separately_and_never_change_initial_weights(self):
        agents = []

        class Capture(WireAgent):
            def __init__(self, *args):
                super().__init__(*args)
                agents.append(self)

        model = WireMemory(6)
        before = [w.copy() for w in model.weights]
        with patch.object(ring, "WireAgent", Capture), patch.object(ring, "STEPS", 16):
            ring.pair(model, "slow", "contact", 5)
        self.assertEqual(len(agents), 2)
        left, right = agents
        self.assertEqual((left.optimizer.steps, right.optimizer.steps), (16, 16))
        for i in range(8):
            for a, b in zip(left.rows[i][1:3], right.rows[i][1:3], strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(left.rows[i][3][:-1], right.rows[i][3][:-1])
        self.assertNotEqual(left.rows[0][3][-1], right.rows[0][3][-1])
        self.assertTrue(
            any(not np.array_equal(a, b) for a, b in zip(left.model.weights, right.model.weights, strict=True))
        )
        for old, current in zip(before, model.weights, strict=True):
            np.testing.assert_array_equal(old, current)

    def test_shared_controls_use_every_scheduled_random_action_or_none(self):
        actual = ring.controls("rotors", 6)
        for method in ("neutral", "random"):
            body = GeneratedBody("rotors", 6, sensors=5, motors=3)
            readings = []
            for _, command, _ in schedule(6, 0, 3, STEPS, grid=False):
                body.step(command if method == "random" else np.zeros(3))
                readings.append(body.observation)
            self.assertEqual(actual[method], ring.scores(np.asarray(readings)))

    def test_training_recipes_and_both_methods_reuse_one_pretrained_model(self):
        expected = set(product(FAMILIES, range(3, 7)))
        for case in ring.CASES:
            context = case in ("motion", "centered")
            model = balanced.BalancedProbe(3, "motion", case == "centered") if context else WireMemory(3)
            with (
                patch.object(balanced, "fit", return_value=(model, 8192)) as gain_fit,
                patch.object(wire_path, "fit", return_value=(model, 8192)) as wire_fit,
                patch.object(ring, "evaluate") as evaluate,
            ):
                ring.measure(3, case)
            evaluate.assert_called_once()
            if context:
                gain_fit.assert_called_once_with(3, "motion", case == "centered")
                wire_fit.assert_not_called()
            else:
                wire_fit.assert_called_once_with(3, case)
                gain_fit.assert_not_called()
            with (
                patch.object(ring, "pair", side_effect=lambda net, method, name, seed: (name, seed)) as pair,
                patch.object(ring, "controls", side_effect=lambda name, seed: (name, seed)),
            ):
                rows = ring.evaluate(model, 3, case, 8192, 3)
            self.assertEqual([r["method"] for r in rows], ["frozen"] if context else ["frozen", "slow"])
            self.assertEqual(pair.call_count, 16 * len(rows))
            for row in rows:
                self.assertEqual(set(row["trials"]), expected)
                self.assertEqual(row["parameters"], 4058 if context else 4002)
                self.assertEqual("controls" in row, case == "motion")
                if "controls" in row:
                    self.assertEqual(set(row["controls"]), expected)
