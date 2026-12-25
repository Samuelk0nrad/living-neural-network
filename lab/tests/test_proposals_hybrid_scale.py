"""The scaling appendix can be audited without the training stack or generated worlds."""

import unittest
from itertools import product
from statistics import fmean

import numpy as np

from lab.continual.proposals import direct_scale, hybrid
from lab.continual.proposals import hybrid_scale as scale
from lab.tests.test_proposals_hybrid import fixture, inputs


class Scale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = scale.read()

    def test_factorial_budgets_and_nested_pair_selection(self):
        self.assertEqual(scale.SEEDS, tuple(range(1001, 1005)))
        self.assertEqual(scale.CELLS, tuple(product((24, 72), (8192, 32768), (256, 1024))))
        self.assertEqual([scale.epochs(n, t) for _, n, t in scale.CELLS], [8, 32, 2, 8] * 2)
        with self.assertRaises(ValueError):
            scale.epochs(8192, 64)
        for init in scale.SEEDS:
            rows = direct_scale.indices(init)
            self.assertEqual([len(r) for r in rows], [2048, 4096, 2048])
            for block in rows:
                self.assertEqual(len(np.unique(block)), len(block))
                cuts = (block % 256).reshape(-1, 8, 64)
                np.testing.assert_array_equal(cuts, np.repeat(cuts[:, :1], 8, axis=1))
                self.assertTrue((cuts[..., ::2] % 2 == 0).all())
                np.testing.assert_array_equal(cuts[..., ::2] + 1, cuts[..., 1::2])

    def test_direct_and_hybrid_studies_match_states_selections_and_batches(self):
        with np.load(direct_scale.ARCHIVE, allow_pickle=False) as direct:
            for a, b in (("seeds", "seed"), ("source", "train"), ("base", "rank")):
                np.testing.assert_array_equal(self.data[a], direct[b])
            for name in ("selected", "best"):
                np.testing.assert_array_equal(self.data[name][:, 0], direct[name][:, 0])
            indices = np.stack([np.concatenate(direct_scale.indices(init)) for init in scale.SEEDS])
            np.testing.assert_array_equal(indices, direct["selection"])
            np.testing.assert_array_equal(np.tile(self.data["schedule"], (1, 2)), direct["schedule"])

    def test_paired_contrasts_and_published_tables(self):
        effects = scale.effects(self.data)
        self.assertEqual(len(effects), 14)
        # Compare differencing first with averaging first, including the direction of the width effect.
        names = [entry[0] for entry in effects]
        self.assertEqual(len(set(names)), len(names))
        i = names.index("Wider at 32,768 states, 1,024 updates")
        for field, column in (("selected", 1), ("best", 2)):
            value = self.data[field]
            changes = [fmean(wide - narrow) for wide, narrow in zip(value[:, 8], value[:, 4], strict=True)]
            np.testing.assert_allclose(effects[i][column], changes, atol=1e-14, rtol=0)
        self.assertTrue(scale.NOTE.read_text().endswith(scale.report(self.data)))

    def test_deploy_archived_widths_without_autograd(self):
        block = fixture(motors=5)
        noise = block["actions"][:, 9:21]
        order, signs = [3, 0, 4, 1, 2], np.array([1, -1, -1, 1, -1])

        def rewire(x):
            return x[..., order] * signs

        h, u, p, f, s = inputs(block)
        for key, (width, _, _) in zip(scale.labels(), scale.CELLS, strict=True):
            weights = {k.removeprefix(key + "/"): v[0] for k, v in self.data.items() if k.startswith(key + "/")}
            trained = sum(v.size for k, v in weights.items() if k not in ("mean", "scale"))
            self.assertEqual(trained, {24: 1969, 72: 9361}[width])
            output = scale.extra(key, weights, *inputs(block), noise)
            self.assertEqual(output.shape, (8, 12, 5))
            self.assertTrue((abs(output) <= 1).all())
            np.testing.assert_array_equal(output, hybrid.propose("hybrid-utility", weights, *inputs(block), noise))
            rewired = scale.extra(key, weights, h, rewire(u), rewire(p), f, s, rewire(noise))
            np.testing.assert_allclose(rewired, rewire(output), rtol=0, atol=1e-12)

    def test_reader_rejects_misaligned_data_models_and_costs(self):
        for key in ("cells", "subset", "schedule", "weights", "source", "seconds", "24/8192/256/motor", "selected"):
            bad = self.data[key].copy()
            if key == "source":
                bad[0] = bad[1]
            elif key in ("subset", "schedule", "weights"):
                bad.flat[0] = "changed"
            elif key == "seconds":
                bad.flat[0] = -1
            else:
                bad.flat[0] -= 1
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                scale.validate({**self.data, key: bad})
