"""Synthetic agreement estimates, portable replay checks and small fixed-weight CPU lives."""

import hashlib
import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cohort, coverage, policy
from lab.continual.loop import gradient_share as study


def products(g):
    sums = g.sum(axis=-2)
    return np.einsum("...ik,...jk->...ij", sums, sums), (g**2).sum(axis=-1)


class Agreement(TestCase):
    def test_exact_lag_recipe_and_rig_slots(self):
        cfg = replace(coverage.schedule("lag", 1240), stream=7700001)
        self.assertEqual(study.recipes(), (replace(cfg, auxiliary=0), cfg))
        groups = [[j for j in range(k, k + 4)] for k in range(0, 192, 8)]
        np.testing.assert_array_equal(study.SLOTS, groups)
        self.assertEqual(study.POINTS, (("parent", 0), ("lag", 512), ("lag", 1024)))
        draws = study.resamples()
        self.assertEqual(draws.shape, (20000, 24))
        np.testing.assert_array_equal(draws.sum(axis=1), 24)
        self.assertTrue((draws > 1).any())
        np.testing.assert_array_equal(draws, study.resamples())

    def test_repeated_groups_match_enumeration_of_eligible_window_pairs(self):
        g = np.arange(24, dtype=float).reshape(3, 4, 2) - 7
        samples = [[0, 1, 2], [0, 0, 1], [1, 2, 1], [2, 2, 2]]
        counts = np.asarray([np.bincount(ids, minlength=3) for ids in samples])
        values = study.shares(*products(g), counts)
        for ids, value in zip(samples[:-1], values[:-1], strict=True):
            windows = [(i, u) for i in ids for u in g[i]]
            mean_dot = np.mean([u @ v for i, u in windows for j, v in windows if i != j])
            self.assertAlmostEqual(value, mean_dot / np.mean([u @ u for _, u in windows]))
        self.assertTrue(np.isnan(values[-1]))

    def test_signed_ratio_undefined_draws_and_open_upper_limit(self):
        g = np.array([1.0, 1.0, -1.0])[:, None, None]
        counts = np.array([[2, 1, 0], [1, 0, 2], [0, 3, 0]])
        row = study.describe(*products(g), counts)
        self.assertAlmostEqual(row["share"], -1 / 3)
        self.assertAlmostEqual(row["low"], -0.95)
        self.assertAlmostEqual(row["high"], 0.95)
        self.assertEqual((row["nonpositive"], row["undefined"]), (1, 1))
        self.assertIsNone(row["implied"])
        self.assertTrue(row["unbounded"])
        self.assertIsNone(row["implied_high"])
        self.assertAlmostEqual(row["implied_low"], 80 * 0.05 / 0.95)
        json.dumps(row, allow_nan=False)
        negative = study.describe(*products(g), counts[1:])
        self.assertIsNone(negative["implied_low"])
        self.assertFalse(negative["unbounded"])

    def test_cancellation_and_identical_windows(self):
        counts = np.ones((1, 4), dtype=int)
        g = np.ones((4, 4, 1))
        self.assertEqual(study.describe(*products(g), counts)["implied"], 0)
        g[:, ::2] *= -1
        row = study.describe(*products(g), counts)
        self.assertEqual(row["share"], 0)
        self.assertIsNone(row["implied"])
        self.assertIsNone(row["implied_high"])
        self.assertFalse(row["unbounded"])
        self.assertEqual(study.implied(0.25), 240)

    def test_unequal_multiplicities_never_generate_negative_row_counts(self):
        g = np.array([1.0, 2.0])[:, None, None]
        counts = np.array([[3, 1], [1, 3]])
        row = study.describe(*products(g), counts)
        self.assertEqual(row["above_one"], 1)
        self.assertGreater(row["high"], 1)
        self.assertEqual(row["implied_low"], 0)
        self.assertIsNone(study.implied(8 / 7))
        beyond = study.describe(*products(g), counts[:1])
        self.assertAlmostEqual(beyond["high"], 8 / 7)
        self.assertIsNone(beyond["implied_low"])
        self.assertIsNone(beyond["implied_high"])


class Portable(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cohort, "FOLDER", root))
        self.enterContext(patch.object(study, "ROOT", root / "gradient-share"))
        self.enterContext(patch.object(study, "FILE", study.ROOT / "visits.npz"))
        self.enterContext(patch.object(study.coverage_curves, "path", return_value=root))
        self.meta = {"weights": ["a" * 64] * 3, "slots": study.SLOTS}
        self.enterContext(patch.object(study, "metadata", return_value=self.meta))
        rng = np.random.default_rng(535)
        gram, energy = products(rng.normal(size=(*study.PANEL, *study.SLOTS.shape, 3)))
        self.data = {"gram": gram, "energy": energy}
        for k in ("draws", "gradients"):
            self.data[k] = rng.integers(256, size=study.FIELDS[k][1], dtype=np.uint8)
        self.measure = self.enterContext(patch.object(study, "measure", return_value=self.data))

    def test_collect_replay_and_numpy_report(self):
        mapping = study.collect()
        self.assertEqual(mapping, {"gradient-share/visits.npz": archive.digest(study.FILE)})
        with self.assertRaises(FileExistsError):
            study.collect()
        self.assertEqual(mapping, study.collect(replay=True))
        with patch.object(study, "resamples", return_value=np.ones((1, 24), dtype=int)):
            report = study.summary()
            json.dumps(report, allow_nan=False)
            self.assertIn("Lag 512", study.results(report))
        self.data["gradients"][0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "replay differs"):
            study.collect(replay=True)
        self.assertEqual(mapping, study.validate())
        self.meta["weights"][1] = "b" * 64
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            study.collect(replay=True)
        self.assertEqual(self.measure.call_count, 3)

    def test_archive_rejects_bad_metadata_inventory_and_products(self):
        study.collect()
        archive.output(study.FILE, **self.data, **self.meta, extra=1)
        with self.assertRaisesRegex(ValueError, "protocol"):
            study.read()
        for key, index, value in (
            ("gram", (1, 0, 2, 3), 123.0),
            ("gram", (0, 1, 5, 5), 1e9),
            ("energy", (0, 0, 0, 0), -1.0),
            ("draws", (0, 0), 0),
        ):
            changed = self.data[key].copy()
            changed[index] = value
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                study.check({**self.data, key: changed})
        archive.output(study.ROOT / "extra.npz", extra=1)
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()


@skipUnless(find_spec("torch"), "Training environment required")
class FrozenProbe(TestCase):
    def test_all_slots_and_raw_parameter_gradients_match_skipping_ordinary_worlds(self):
        import torch

        from lab.continual.loop import practice_order
        from lab.continual.loop.cell import Loop

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(729)
        cfg = replace(study.recipes()[1], stream=9170519, width=5, batch=2, steps=8)
        net = Loop(cfg.width, attention=True, change=cfg.change)
        weights = policy.Weights(
            *(p.detach().numpy().copy() for p in net.parameters()), attention=True, change=cfg.change
        )
        slots = study.SLOTS[:3]
        gram, energy, gradients, draws, behavior = study.probe(weights, cfg, slots)
        batches = practice_order.windows(net, cfg)
        tape = []
        digest = hashlib.sha256()
        # Include all ordinary worlds, even when they use the same 8 × 2 layout.
        for j in range(20):
            batch = batches[j % len(batches)]
            stats = batch(j)
            if j % 8 >= 4:
                continue
            row = (j // 8, j % 8)
            np.testing.assert_array_equal(draws[row], study.draw_digest(batch.rig))
            np.testing.assert_array_equal(behavior[row], stats.detach().numpy()[[0, 1, 2, 4]])
            g = torch.cat([p.grad.flatten() for p in net.parameters()]).double().numpy()
            digest.update(g.tobytes())
            tape.append(g)
        self.assertEqual(digest.digest(), gradients.tobytes())
        expected_gram, expected_energy = products(np.asarray(tape).reshape(3, 4, -1))
        np.testing.assert_array_equal(gram, expected_gram)
        np.testing.assert_allclose(energy, expected_energy, rtol=1e-12)
        other = study.probe(weights, replace(cfg, auxiliary=0), slots)
        np.testing.assert_array_equal(other[3], draws)
        np.testing.assert_array_equal(other[4], behavior)
        self.assertNotEqual(other[2].tobytes(), gradients.tobytes())
