"""Public motor interactions, private forecasts, paired scoring and exact singleton replay."""

import io
from contextlib import redirect_stdout
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import hand_coupling as study


class HandCouplingTests(TestCase):
    def test_complete_cube_distinguishes_singleton_error_from_interactions(self):
        for m in study.ARMS:
            signs, commands = study._grid(m)
            self.assertEqual(len(signs), 2**m)
            self.assertEqual(len(np.unique(commands, axis=0)), 1 + 2 * m + 2**m)
            np.testing.assert_array_equal(commands[-len(signs) :], signs * 0.7)
            rng = np.random.default_rng(m)
            single = commands @ rng.normal(size=(m, 2)) + (commands**2) @ rng.normal(size=(m, 2))
            a, b = commands[:, :1], commands[:, 1:2]
            pair = a * b * np.array([3.0, 1.0])
            higher = np.prod(commands, axis=-1, keepdims=True) * np.array([1.0, -2.0])
            # Both extra terms vanish on isolated ports. On the cube they reduce to a slope and a constant.
            extra = np.hstack((a * b**2, a**2 * b**2))
            x = np.array([0.73, 0.13]) + single + pair + higher + extra
            full, summed, residual, mixed = study._parts(x[None], signs)
            cube = slice(-len(signs), None)
            for measured, expected in (
                (full, x - np.array([0.73, 0.13])),
                (summed, single),
                (residual, pair + higher + extra),
                (mixed, pair + higher),
            ):
                np.testing.assert_allclose(measured[0], expected[cube], atol=1e-14, rtol=0)
            np.testing.assert_allclose(mixed.sum(1), 0, atol=1e-13)
            np.testing.assert_allclose(signs.T @ mixed, 0, atol=1e-13)

    def test_skill_against_zero_and_paired_target_resampling(self):
        signs, commands = study._grid(3)
        a, b = (commands / study.AMP).T[:2]
        x = np.column_stack((a, a * b))
        y = np.stack((x, 2 * x))
        counts = np.array([[1, 1], [2, 0], [0, 2]])
        zero = study._scores(np.zeros_like(y), y, signs, counts)
        self.assertEqual(zero["direction"], 50)
        self.assertEqual(zero["full"], 0)
        self.assertEqual(zero["residual_skill"], 0)
        np.testing.assert_array_equal(zero["mixed_skill"], 0)
        self.assertIsNone(zero["cosine"])
        exact = study._scores(y, y, signs, counts)
        self.assertEqual(exact["direction"], 100)
        self.assertEqual(exact["full"], 1)
        self.assertEqual(exact["sum"], 0.5)
        self.assertAlmostEqual(exact["mixed_pct"], 100 / np.sqrt(2))
        self.assertEqual(exact["gain"], 1)
        self.assertAlmostEqual(exact["cosine"], 1)
        np.testing.assert_array_equal(exact["mixed_skill"], 1)
        reversed_second = study._scores(np.stack((x, -2 * x)), y, signs, counts)
        np.testing.assert_allclose(reversed_second["mixed_skill"], [-2.2, 1, -3])
        self.assertAlmostEqual(reversed_second["direction"], 100 / 3)
        self.assertAlmostEqual(reversed_second["cosine"], -0.6)
        weights = study._weights(32)
        self.assertEqual(weights.shape, (4097, 32))
        np.testing.assert_array_equal(weights[0], 1)
        np.testing.assert_array_equal(weights.sum(1), 32)
        np.testing.assert_array_equal(weights, study._weights(32))
        self.assertEqual(study._interval(np.array([99, -1, 1])), "+99.00000 [-0.95000, +0.95000]")

    def test_one_public_start_matches_archive_and_independent_branches(self):
        # Slice only after validation. Run all readers and arms without measuring the full panel.
        data = study.hand_response.read(study.SOURCE)
        for key in ("seeds", "targets"):
            data[key] = data[key][:1]
        for m in study.ARMS:
            data[f"actual{m}"] = data[f"actual{m}"][:, :1]
            data[f"predicted{m}"] = data[f"predicted{m}"][:, :, :1]
        with patch.object(study.hand_response, "read", return_value=data):
            records = study.measure()
        self.assertEqual(tuple(records["names"]), ("long_run", "course-broad-a-rattle", "course-flight-a-rattle"))
        for m in study.ARMS:
            _, commands = study._grid(m)
            predicted = records[f"predicted{m}"]
            self.assertEqual(predicted.shape, (3, 4, 1, len(commands), 2))
            world, packets, tape, noise = study._history(m, data["seeds"], data["targets"])
            # Repeat the last corner as a single trajectory, without vectorized forks or scorer decoding.
            arm = deepcopy(world)
            command = commands[-1:]
            _, net = next(study._models(data))
            reader = study.policy.Stream(net, 3 * m + 2, m, data["seeds"])
            for t, (x, reward) in enumerate(packets):
                reader.receive(x, reward, elapsed=0.5 if t else 1.0, price=0.25, noise=noise[t // 2])
                if t < len(tape):
                    reader.issue(tape[t])
            order, polarity = world.sensors
            total = np.zeros_like(reader.x, dtype=float)
            for step in range(1, 9):
                motion, reward, _ = reader.forecast(command)
                total += motion
                arm.step(command)
                if step in study.TICKS:
                    k = study.TICKS.index(step)
                    hand = (total * polarity)[0, order[0].argsort()[-2:]]
                    np.testing.assert_array_equal(predicted[0, k, 0, -1], hand)
                    np.testing.assert_array_equal(records[f"actual{m}"][k, 0, -1], arm.offset()[0])
                if step < 8:
                    reader.issue(command)
                    reader.receive(reader.x + motion, reward, elapsed=0.5, price=0.25, noise=noise[8 + step // 2])
        with patch.object(study, "measure", return_value=records), redirect_stdout(io.StringIO()) as out:
            study.main([])
        report = study.results(records)
        self.assertEqual(out.getvalue(), report + "\n")
        for phrase in ("synthetic feedback", "R RMS %", "Z skill [95%]", "closed-loop", "4,096", "6019699"):
            self.assertIn(phrase, report)
        changed = records["actual3"].copy()
        changed[0, 0, 1, 0] += 1e-5
        with self.assertRaisesRegex(ValueError, "singleton"):
            study._check_singles(changed, data["actual3"][0], 3)
        with self.assertRaisesRegex(ValueError, "archive"):
            list(study._models(data | {"digest": "changed"}))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            list(study._models(data | {"sha256": np.full_like(data["sha256"], "0" * 64)}))
