import itertools
import unittest

import numpy as np

from lab.continual.cadence import boundaries, donor_maps, mix_contexts
from lab.continual.memory import samples


class CadenceTests(unittest.TestCase):
    def test_cut_schedules_have_requested_frequency_and_distinct_cadence(self):
        self.assertEqual(boundaries(1, 0, 1, "fixed"), (16,))
        self.assertEqual(boundaries(1, 0, 3, "fixed"), (8, 16, 24))
        for switches in (1, 3):
            for group in range(100):
                cuts = boundaries(3, group, switches, "varied")
                self.assertEqual(len(cuts), switches)
                self.assertEqual(tuple(sorted(cuts)), cuts)
                self.assertTrue(all(0 < cut < 32 for cut in cuts))
                self.assertTrue(all(b - a >= 4 for a, b in zip((0, *cuts), (*cuts, 32))))

    def test_same_donor_maps_and_paired_transition_multisets(self):
        observations, actions = samples(8, 1, 64)
        delta = np.diff(observations, axis=1)
        maps_one = donor_maps(8, 2, 1)
        maps_three = donor_maps(8, 2, 3)
        np.testing.assert_array_equal(maps_one[0][0], maps_three[0][0])
        np.testing.assert_array_equal(maps_one[1][0], maps_three[1][0])
        for maps in maps_three:
            target = np.arange(32)
            self.assertTrue(np.all(maps[0] != target))
            self.assertTrue(np.all(maps[1] != maps[0]))
            self.assertTrue(np.all(maps[2] != maps[1]))

        mixed_obs, mixed_actions = mix_contexts(observations, actions, 8, 3, "varied")
        mixed_delta = np.diff(mixed_obs, axis=1)
        for group in range(2):
            start = group * 32
            cuts = boundaries(8, group, 3, "varied")
            edges = (0, *cuts, 32)
            for t in range(32):
                original = sorted(
                    (actions[i, t].tobytes(), np.round(delta[i, t], 13).tobytes()) for i in range(start, start + 32)
                )
                transformed = sorted(
                    (mixed_actions[i, t].tobytes(), np.round(mixed_delta[i, t], 13).tobytes())
                    for i in range(start, start + 32)
                )
                self.assertEqual(original, transformed)
            for segment, (left, right) in enumerate(itertools.pairwise(edges)):
                source = np.arange(start, start + 32) if segment == 0 else maps_three[group][segment - 1]
                for row in range(32):
                    np.testing.assert_array_equal(
                        mixed_actions[start + row, left:right], actions[source[row], left:right]
                    )
                    np.testing.assert_allclose(
                        mixed_delta[start + row, left:right], delta[source[row], left:right], rtol=0, atol=1e-14
                    )
        np.testing.assert_allclose(mixed_obs[:, 1:], np.cumsum(mixed_delta, axis=1), rtol=0, atol=2e-15)


if __name__ == "__main__":
    unittest.main()
