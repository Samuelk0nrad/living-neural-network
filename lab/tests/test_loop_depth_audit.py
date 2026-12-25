"""Verify depth derivatives and the separation between probes in one training batch."""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import depth_audit as audit


def fixture():
    meta = {
        "fit": 1240,
        "layouts": ((4, 2),),
        "source": "synthetic",
        "steps": 64,
        "batch": 12,
        "positions": audit.POSITIONS,
        "rate": 0.01,
    }
    data = {
        **meta,
        "price": np.full((1, 12), 0.5, np.float32),
        "prob": np.full((1, 12, 2), 0.5, np.float32),
        "draw": np.full((1, 12), 0.75, np.float32),
        "gradient": np.zeros((1, 12, 4, 2), float),
        "calls": np.zeros((1, 12, 4, 64), np.uint8),
        "reward": np.zeros((1, 12, 4, 64), np.float32),
        "commands": np.zeros((1, 12, 4, 64, audit.MAX_MOTORS), np.float32),
    }
    # Every sample stops, every one-call branch also makes two calls later.
    for j, t in enumerate(np.resize(meta["positions"], 12)):
        data["calls"][0, j, 1:, t] = np.arange(3)
        if t < 63:
            data["reward"][0, j, 2:, t + 1] = (0.25, 0.125)
            data["calls"][0, j, 2, t + 1] = 2
    data["gradient"][:] = audit.measures(data)["paid"][2][:, :, None, :]
    return meta, data


class Analysis(TestCase):
    def test_derivatives_are_of_the_conditional_expectation(self):
        x = np.array([[-0.3, 1.4], [2.4, -0.5], [0.0, 0.0]])
        outcomes = np.array([[0.7, -2.0, 1.1], [1.0, 1.0, 1.0], [0, -0.01, -0.02]])

        def expectation(z):
            p, q = (1 / (1 + np.exp(-z))).T
            return (np.stack([1 - p, p * (1 - q), p * q], axis=-1) * outcomes).sum(-1)

        numeric = np.stack([(expectation(x + e) - expectation(x - e)) / 2e-5 for e in np.eye(2) * 1e-5], axis=-1)
        np.testing.assert_allclose(audit.slopes(1 / (1 + np.exp(-x)), outcomes), numeric, rtol=0, atol=1e-10)

    def test_fee_removal_preserves_subsequent_charges_and_conditional_weights(self):
        meta, row = fixture()
        row["gradient"][0, 0, 3] += 4.0
        audit.check(row, meta)
        study = audit.measures(row)
        np.testing.assert_allclose(study["values"][0, 0], [0, 0.235, 0.115])
        sampled, averaged, exact = study["without_local"]
        np.testing.assert_allclose(exact[0, 0], [0.25 * (0.24 + 0.125) / 2, 0.125 * (0.125 - 0.24)])
        np.testing.assert_allclose(sampled, exact, atol=1e-14)
        np.testing.assert_allclose(averaged[0, 0] - sampled[0, 0], 1)
        np.testing.assert_array_equal(exact[:, -1], 0)
        self.assertEqual(study["paid"][2][0, -1, 0], -0.005 * 0.25 * 1.5)
        self.assertEqual(study["paid"][2][0, -1, 1], -0.005 * 0.125)

    def test_rejects_bad_sources_depths_prefixes_and_terminal_gradients(self):
        meta, data = fixture()
        for field, ix in (
            ("commands", (0, 0, 3, 0, 0)),
            ("reward", (0, 0, 1, 32)),
            ("calls", (0, 0, 2, 0)),
            ("gradient", (0, -1, 2, 1)),
            ("draw", (0, 1)),
        ):
            altered = data[field].copy()
            altered[ix] = 0 if field in ("calls", "draw") else 0.125
            with self.subTest(field=field), self.assertRaises((ValueError, AssertionError)):
                audit.check({**data, field: altered}, meta)
        with self.assertRaises(ValueError):
            audit.check({**data, "source": "different"}, meta)

    def test_archive_resume_and_exact_replay(self):
        meta, data = fixture()
        item = {k: v[0] for k, v in data.items() if k not in meta}

        class FakePool:
            def map(self, func, jobs):
                return [item]

        with (
            TemporaryDirectory() as root,
            patch.object(audit, "ROOT", Path(root)),
            patch.object(audit, "identity", return_value=meta),
        ):
            pool = FakePool()
            audit.collect(pool, 1240, resume=False, replay=False)
            audit.collect(None, 1240, resume=True, replay=False)
            audit.collect(pool, 1240, resume=False, replay=True)
            with self.assertRaises(FileExistsError):
                audit.collect(pool, 1240, resume=False, replay=False)
            item["reward"][0, 3, 2] += 0.125
            with self.assertRaises(AssertionError):
                audit.collect(pool, 1240, resume=False, replay=True)

    def test_sign_scores_and_intervals_count_training_blocks(self):
        x = np.tile([0, 0.1, -2, 0], (12, 1))
        y = np.tile([0.5, 0.5, 1, 0], (12, 1))
        marked = audit.alignment(x, y)
        self.assertEqual(marked["agreement"]["gain"], 0.375)
        self.assertEqual(marked["zeros"], 12)
        missing = audit.alignment(x, 0 * y)
        self.assertEqual(missing["agreement"]["undefined"], 12)
        self.assertIsNone(missing["cosine"]["gain"])
        _, row = fixture()
        rows = [{**row, "fit": i} for i in audit.cohort.FITS]
        study = audit.summarize(rows)
        json.dumps(study, allow_nan=False)
        self.assertIn("24 final packets", audit.results(study))
        self.assertEqual((study["histories"], study["terminal"]), (120, 24))
        self.assertEqual(study["decision"]["over_reassigned"]["gain"], 0)
        self.assertAlmostEqual(study["decision"]["over_zero"]["gain"], 0.25 * (0.235 + 0.115))
        with self.assertRaises(ValueError):
            audit.summarize(rows[::-1])


@skipUnless(find_spec("torch"), "Training environment required")
class Training(TestCase):
    def test_original_live_gradient_and_three_complete_replays(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.cell import Loop

        cfg = replace(audit.private_timing.schedule(1240), batch=12, steps=16, width=9)
        positions = (0, 3, 6, 9, 12, 15)
        original = online.extra
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(138)
            net = Loop(cfg.width, attention=True, change=40)
            sample = audit.experiment(net, cfg, (4, 2), 7361, positions)
            self.assertIs(online.extra, original)
            self.assertTrue(np.any(sample["commands"][:, 2] != sample["commands"][:, 1]))
            # A different intervention in another row cannot affect row 0.
            second = audit.experiment(net, cfg, (4, 2), 7361, (0,))
            for key, values in sample.items():
                np.testing.assert_array_equal(values[0], second[key][0])
            with torch.no_grad():
                for param in net.parameters():
                    param.zero_()
            flat = audit.experiment(net, cfg, (4, 2), 7361, positions)
            # State-independent calls and motors make the immediate fee the
            # only effect at every packet, including the end of the visit.
            expected = -cfg.cost * flat["price"][:, None] * np.array([0.375, 0.125])
            for j in range(4):
                np.testing.assert_allclose(flat["gradient"][:, j], expected, atol=1.0e-8, rtol=0)
