"""Verify intervention timing, probability mixing, matching strata and archive integrity."""

import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import silent_value as s


def weights():
    rng = np.random.default_rng(9702)
    return s.policy.Weights(
        *(rng.normal(0, 0.3, a).astype(np.float32) for a in ((16, 32), 16, (8, 8), 8)),
        attention=True,
        change=40.0,
    )


class SilentDecision(TestCase):
    def test_design_separates_starts_and_samples_both_phases(self):
        used = [seed for i in s.cohort.FITS for seed in s.starts(i)]
        self.assertEqual(used, list(range(895000, 895096)))
        self.assertEqual({j % 2 for j in s.CHECKS}, {0, 1})
        self.assertGreaterEqual(min(np.diff(s.CHECKS)), s.WINDOW)
        self.assertLessEqual(s.CHECKS[-1] + s.WINDOW, 2 * s.between.CYCLES)
        with self.assertRaises(ValueError):
            s.trial(1252)

    def test_command_is_fixed_and_delayed_motors_cannot_move_early(self):
        net, seeds, checks = weights(), (897240, 897241, 897242), (0, 9)
        for lag in (0, 40):
            row = s.probe(net, "arm", seeds, lag, cycles=10, checks=checks)
            commands, rewards, calls = (row[k] for k in s.FIELDS)
            np.testing.assert_array_equal(calls[..., 0], np.broadcast_to(np.arange(3), calls.shape[:-1]))
            self.assertTrue(np.all(commands[..., 0, :] == commands[..., :1, 0, :]))
            self.assertTrue(np.any(commands[..., 1, :] != commands[..., :1, 1, :]))
            first = 2 if lag else 1
            self.assertTrue(np.all(rewards[..., :first] == rewards[..., :1, :first]))
            self.assertTrue(np.any(rewards[..., first:] != rewards[..., :1, first:]))
            _, reference, scores = s.spare.visit(net, "arm", seeds, lag, cycles=10, trace=True)
            depth = s._realized(row["pq"], s.spare.draws(seeds, 10)[:, :2], checks)
            np.testing.assert_array_equal(depth, reference[list(checks)])
            for q, t in enumerate(checks):
                for j, k in enumerate(depth[q]):
                    np.testing.assert_array_equal(calls[q, j, k], reference[t : t + 8, j])
                    np.testing.assert_array_equal(rewards[q, j, k], scores[j, t : t + 8])
        for checks in ((-1,), (1, 1), (13,), ()):
            with self.assertRaises(ValueError):
                s.probe(net, "arm", seeds, 0, cycles=10, checks=checks)

    def test_exact_reassignment_preserves_age_and_expected_initial_work(self):
        pq = np.array([[[0.0, 0.7], [0.25, 0.6], [1.0, 1.0]], [[1.0, 0.0], [1.0, 0.35], [0.2, 0.0]]])
        weights = s.probabilities(pq)
        np.testing.assert_allclose(weights[0, 1], [0.75, 0.1, 0.15])
        np.testing.assert_allclose(weights.sum(-1), 1)
        score = np.random.default_rng(701).normal(size=weights.shape)
        v = s.compare(weights, score)
        explicit = [(weights[:, perm] * score).sum(-1) for perm in permutations(range(3))]
        np.testing.assert_allclose(v["reassigned"], np.mean(explicit, 0))
        np.testing.assert_allclose(v["learned"], explicit[0])
        self.assertTrue(np.all(v["hindsight"] >= v["learned"]))
        calls = s.compare(weights, np.broadcast_to(np.arange(3), weights.shape))
        np.testing.assert_allclose(calls["learned"].sum(-1), calls["reassigned"].sum(-1))
        self.assertNotEqual(calls["learned"][0].mean(), calls["learned"][1].mean())

    def test_scores_pay_for_later_calls_and_keep_training_blocks_paired(self):
        shape = (len(s.archive.BODIES), 2, 2, 8)
        pq = np.zeros((*shape, 2))
        pq[..., 4:, 0] = 1
        reward = np.zeros((*shape, 3, 8))
        reward[..., :4, 0, 2:] = 1
        reward[..., 4:, 1, 2:] = 1
        reward[s.statistics.EXTRA] *= -1
        calls = np.zeros_like(reward)
        calls[..., 0] = np.arange(3)
        calls[..., 1, -1] = 2
        study = s.summarize([{"pq": pq, "score": reward, "calls": calls} for _ in s.cohort.FITS])
        windows = study["main"]["horizons"]
        self.assertAlmostEqual(windows["160"]["net"]["means"]["learned"], 0.5 - s.FEE * 0.5 / 4)
        self.assertAlmostEqual(windows["320"]["net"]["means"]["learned"], 0.75 - s.FEE * 1.5 / 8)
        comparisons = windows["320"]["net"]["tests"]["reassigned"]
        np.testing.assert_allclose(comparisons["blocks"], np.full(12, 0.375))
        self.assertEqual(comparisons["positive"], 12)
        self.assertEqual(study["transfer"]["horizons"]["320"]["raw"]["tests"]["reassigned"]["positive"], 0)
        report = s.results(study)
        self.assertIn("320 ms", report)
        self.assertIn("| Learned |", report)
        self.assertNotIn("AQ requests", report)
        json.dumps(study, allow_nan=False)

    def test_portable_archive_and_reference_witness(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "synthetic-model"
        path.write_bytes(b"synthetic")
        net = weights()
        for target, name, value in (
            (s, "ROOT", root / "out"),
            (s, "CHECKS", (0, 9)),
            (s.between, "CYCLES", 10),
            (s.archive, "BODIES", ("cartpole", "arm")),
            (s.timing, "model", lambda i: net),
            (s.timing, "path", lambda i: path),
            (s, "starts", lambda i: tuple(range(897220, 897228))),
            (s, "_run", lambda v: s.probe(net, v[1], s.starts(v[0]), v[2], cycles=10, checks=s.CHECKS)),
        ):
            self.enterContext(patch.object(target, name, value))
        pool = SimpleNamespace(map=map)
        s.collect(pool, 1240, resume=False, replay=False)
        s.collect(pool, 1240, resume=True, replay=False)
        s.collect(pool, 1240, resume=False, replay=True)
        with self.assertRaises(FileExistsError):
            s.collect(pool, 1240, resume=False, replay=False)
        data = s.read(1240)
        for k, pos, new in (
            ("command", (1, 0, 0, 0, 1, 0, 0), 0.75),
            ("command", (0, 0, 0, 0, 0, 0, 1), 0.1),
            ("score", (1, 1, 0, 0, 1, 1), -0.7),
            ("calls", (1, 1, 1, 0, 1, 0), 2),
            ("pq", (1, 1, 0, 0, 0), 1.01),
            ("witness", (0, 1), "incorrect"),
            ("source", (), "incorrect"),
        ):
            broken = data[k].copy()
            broken[pos] = new
            with self.assertRaises(ValueError, msg=k):
                s.check(1240, {**data, k: broken})
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            s.read(1240)
