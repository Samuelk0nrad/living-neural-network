"""Verify that denser observations preserve each measured world and its two branches."""

import unittest

import numpy as np

from lab.continual.attention import density_data, scale, scale_data, streams
from lab.continual.data import SHAPES


class DensityDataTests(unittest.TestCase):
    def test_control_reproduces_both_prior_scale_digests(self):
        expected = scale.prepare(340)[1]
        self.assertEqual(set(expected), {1, 8})
        self.assertEqual(density_data.prepare(340, "standard")[1], expected)

    def test_unchanged_layouts_are_byte_identical(self):
        self.assertEqual(density_data.LAYOUTS["standard"], SHAPES)
        self.assertEqual(density_data.LAYOUTS["expanded"], ((1, 1), (2, 2), (12, 3), (36, 2)))
        for layout in range(4):
            reference = streams.labelled(340, layout, 16)
            for variant in density_data.LAYOUTS:
                if density_data.LAYOUTS[variant][layout] == SHAPES[layout]:
                    actual = density_data.labelled(340, layout, variant, n=16)
                    for a, b in zip(actual, reference, strict=True):
                        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                        self.assertEqual(a.tobytes(), b.tobytes())

    def test_same_normalized_projection_and_permutation_for_every_reading_in_a_visit(self):
        n = 16
        for layout, old, new in ((2, 4, 12), (3, 6, 36)):
            seed = scale_data.block_seed(340, 5)
            path, commands, branches, scores = streams.labelled(seed, layout, n)
            wide, actions, endpoints, rewards = density_data.labelled(seed, layout, "expanded", n)
            np.testing.assert_array_equal(actions, commands)
            np.testing.assert_array_equal(rewards, scores)
            np.testing.assert_array_equal(wide[:, 4::4], endpoints[:, :, 0])
            rng = np.random.default_rng([seed, 7321, layout])
            coeff = rng.normal(size=(n, new - old, old))
            coeff /= np.sqrt((coeff**2).sum(axis=-1, keepdims=True))
            for i in range(n):
                undo = np.argsort(rng.permutation(new))
                for source, result in ((path, wide), (branches, endpoints)):
                    recovered = result[i][..., undo]
                    np.testing.assert_array_equal(recovered[..., :old], source[i])
                    projected = np.einsum("...j,kj->...k", source[i], coeff[i])
                    np.testing.assert_allclose(recovered[..., old:], projected, rtol=0, atol=1e-14)

    def test_blocks_keep_the_original_commands_rewards_and_history_masks(self):
        init, layout = 340, 2
        sensors, motors = density_data.LAYOUTS["expanded"][layout]
        packed, proposed, targets = density_data.dataset(init, layout, "expanded", blocks=2)
        rows = 2 * scale_data.PAIRS
        self.assertEqual(packed.shape, (rows, 9, 2 * sensors + motors + 2))
        self.assertEqual(targets.shape, (rows, 2, 2, sensors + 1))
        baseline, pair, labels = scale_data.dataset(init, layout, 2)
        np.testing.assert_array_equal(proposed, pair)
        np.testing.assert_array_equal(packed[..., :motors], baseline[..., :motors])
        np.testing.assert_array_equal(packed[..., -2:], baseline[..., -2:])
        np.testing.assert_array_equal(targets[..., -1], labels[..., -1])
        second = density_data.labelled(scale_data.block_seed(init, 1), layout, "expanded")
        for actual, expected in zip((packed, proposed, targets), streams.pack(second, 8), strict=True):
            np.testing.assert_array_equal(actual[scale_data.PAIRS :], expected)

    def test_invalid_layout_block_and_episode_counts(self):
        for layout, variant, n in ((4, "expanded", 8), (2, "unknown", 8), (1, "standard", 12)):
            with self.assertRaises(ValueError):
                density_data.labelled(340, layout, variant, n)
        for blocks in (0, 1.5, True):
            with self.assertRaises(ValueError):
                density_data.dataset(340, 2, "expanded", blocks)
