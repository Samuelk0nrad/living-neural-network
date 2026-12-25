"""Recompute the direct proposal scale controls using the portable archive."""

import json
import unittest

import numpy as np

from lab.continual.proposals import direct, direct_study, fit
from lab.continual.proposals import direct_scale as scale
from lab.continual.trust import generate


class NestedSamples(unittest.TestCase):
    def test_select_whole_simulator_pairs_and_keep_all_checkpoints(self):
        for seed in scale.SEEDS:
            for i, count in enumerate([8192, 16384, 8192]):
                selected = scale.indices(seed)[i]
                self.assertEqual(len(selected), count // 4)
                self.assertTrue((np.diff(selected) > 0).all())
                pairs = selected.reshape(-1, 8, 32, 2)
                np.testing.assert_array_equal(pairs[..., 0] + 1, pairs[..., 1])
                self.assertTrue((pairs[..., 0] % 2 == 0).all())
                np.testing.assert_array_equal(np.diff(pairs, axis=1), 256)
                np.testing.assert_array_equal(pairs[:, 0, 0, 0] // 2048, np.arange(len(pairs)))
                self.assertFalse(np.array_equal(selected, scale.indices(seed + 1)[i]))

    def test_nested_blocks_use_the_same_source_for_every_field(self):
        blocks = []
        for motors, n in enumerate([8192, 16384, 8192], 1):
            blocks.append({"commands": np.zeros((n, 16, motors)), "id": np.arange(n), "value": 3 * np.arange(n) + 1})
        for b in scale.subset(blocks, 1001):
            np.testing.assert_array_equal(b["value"], 3 * b["id"] + 1)
        with self.assertRaises(ValueError):
            scale.subset(blocks[::-1], 1001)
        with self.assertRaises(ValueError):
            scale.subset(blocks[:2], 1001)

    def test_matched_schedule_and_nested_budget(self):
        self.assertEqual(scale.schedule(1002, 32768, 8), fit.schedule(1002))
        for size in scale.SIZES:
            lengths = [size // 4, size // 2, size // 4]
            cycles = direct.batches(1001, lengths, [1, 2, 3], epochs=scale.epochs(size, 1024))
            shorter = direct.batches(1001, lengths, [1, 2, 3], epochs=scale.epochs(size, 256))
            for _ in range(256):
                i, idx, noise = next(shorter)
                j, other, draws = next(cycles)
                self.assertEqual(i, j)
                self.assertTrue(np.array_equal(idx, other) and np.array_equal(noise, draws))
            self.assertIsNone(next(shorter, None))
            self.assertEqual(sum(1 for _ in cycles), 768)
        with self.assertRaises(ValueError):
            scale.schedule(1001, 32768, 1)
        with self.assertRaises(ValueError):
            list(direct.batches(1, [2], [3], epochs=0))
        with self.assertRaises(ValueError):
            direct._init(1, width=0)


class ArchiveChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = scale.validate(scale.load(scale.ARCHIVE))

    def test_tables_and_pilot_reference(self):
        self.assertTrue(scale.PAGE.read_text().endswith(scale.tables(self.data)))
        pilot = json.loads(direct_study.ARCHIVE.read_text())
        self.assertTrue(direct_study.PAGE.read_text().endswith(direct_study.tables(pilot)))
        self.assertEqual(len(set(self.data["train"])), 4)
        self.assertEqual(len(set(self.data["subset"])), 4)
        self.assertEqual([scale.parameters(w) for w in scale.WIDTHS], [2865, 11665])
        for seed, rows in zip(scale.SEEDS, self.data["selected"], strict=True):
            reference = next(x for x in pilot if x["seed"] == seed)
            for name in ("baseline", "sign"):
                value = reference["groups"]["0"][name]["selected"]
                self.assertAlmostEqual(rows[scale.ALL.index(name)].mean(), value, places=14)

    def test_saturation_and_direct_contrasts(self):
        summary = scale.summarize(self.data)
        np.testing.assert_array_equal(self.data["draws"], 90112)
        self.assertEqual(len(list(scale.comparisons())), 14)
        for i, k in enumerate(scale.KEYS):
            y = self.data["selected"][:, scale.ALL.index(k)]
            control = self.data["selected"][:, scale.ALL.index("shift-" + k)]
            np.testing.assert_allclose(summary["history"][:, i], y.mean(1) - control.mean(1), atol=1e-14)
            by_count = summary["motors"][:, 2 + i]
            np.testing.assert_allclose(y.mean(1), np.average(by_count, axis=1, weights=[1, 2, 1]), atol=1e-14)
            self.assertTrue((summary["clip"][:, i] >= 0).all())

    def test_reject_changed_numeric_records_even_with_new_digest(self):
        for key in ("draws", "selection", "cells", "w16-n8192-s256/direction", "selected", "schedule"):
            bad = {**self.data, key: self.data[key].copy()}
            bad[key].flat[0] = "changed" if key == "schedule" else 23
            del bad["fingerprint"]
            bad["fingerprint"] = np.array(generate.digest(bad))
            with self.subTest(field=key), self.assertRaises(ValueError):
                scale.validate(bad)

    def test_all_saved_weights_can_generate_for_a_different_motor_count(self):
        rng = np.random.default_rng(11600)
        h = rng.uniform(-1, 1, (3, 16, 8))
        h[..., 0] = 1
        u = rng.uniform(-1, 1, (3, 16, 5))
        z = rng.uniform(-1, 1, (3, 12, 5))
        for key in scale.KEYS:
            prefix = key + "/"
            for j in range(len(scale.SEEDS)):
                w = {k.removeprefix(prefix): v[j] for k, v in self.data.items() if k.startswith(prefix)}
                x = direct.propose("direct-select", w, h, u, z)
                self.assertEqual(x.shape, z.shape)
                self.assertTrue(np.all(abs(x) <= 1))
                y = direct.propose("direct-select", w, h, -u[..., ::-1], -z[..., ::-1])
                np.testing.assert_allclose(y, -x[..., ::-1], rtol=0, atol=1e-13)
