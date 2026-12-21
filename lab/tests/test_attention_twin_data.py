"""Check paired reward histories independently of the training loss."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual.attention import scale_data, streams, twin_data
from lab.continual.data import LENGTH, SHAPES


def _draws(seed, n, sensors, motors):
    rng = np.random.default_rng([seed, 611, sensors, motors])
    goal = rng.uniform(-0.55, 0.55, (n, min(sensors, 2)))
    goal[rng.permutation(n)[: round(n / 3)]] = 0
    reached = np.random.default_rng([seed, 940, sensors, motors]).permutation(n)[: n // 2]
    return goal, reached


def _rows(scores):
    """Recover the rows directly from a single visit's main path and held/zero branches."""
    rows = np.zeros((LENGTH // 4, 12))
    for j in range(len(rows)):
        before = 4 * j + 3
        prefix = scores[max(0, before - 8) : before]
        rows[j, 8 - len(prefix) : 8] = prefix
        rows[j, 8:] = scores[LENGTH + 4 * j : LENGTH + 4 * j + 4]
    return rows


class TwinDataTests(unittest.TestCase):
    def assert_bytes(self, a, b):
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        self.assertTrue(a.tobytes() == b.tobytes())

    def test_scale_inputs_are_exact_and_unaffected_rewards_identical(self):
        seed, n = 340, scale_data.EPISODES
        for layout, (sensors, motors) in enumerate(SHAPES):
            reference = scale_data.dataset(seed, layout, 1)
            original = np.column_stack((reference[0][:, :-1, -2], reference[2][..., -1].reshape(-1, 4)))
            goals, reached = _draws(seed, n, sensors, motors)
            for variant in ("opposite", "source"):
                with self.subTest(layout=layout, variant=variant):
                    *inputs, twin = twin_data.dataset(seed, layout, 1, variant)
                    for a, b in zip(inputs, reference, strict=True):
                        self.assert_bytes(a, b)
                    self.assertEqual(twin.shape, (scale_data.PAIRS, 12))
                    unchanged = np.zeros(n, bool)
                    unchanged[reached] = True
                    if variant == "opposite":
                        unchanged |= (goals == 0).all(axis=1)
                    elif sensors < 4:
                        unchanged[:] = True
                    keep = np.repeat(unchanged, LENGTH // 4)
                    self.assert_bytes(twin[keep], original[keep])
                    self.assertTrue(np.all(np.any(twin[~keep] != original[~keep], axis=1)))
                    self.assertTrue(np.all(twin[:, :8][inputs[0][:, :-1, -1] == 0] == 0))

    def test_single_fixed_source_and_goal_across_entire_visit_and_every_branch(self):
        # Match the entire measured sequence to every possible ordered pair.
        # This checks the assignment without reconstructing the sampling code.
        seed, n = 341, 32
        for layout, (sensors, motors) in enumerate(SHAPES):
            path, _, _ = streams.trajectories(seed, layout, n, LENGTH)
            goals, reached = _draws(seed, n, sensors, motors)
            with patch.object(scale_data, "EPISODES", n):
                opposite = twin_data.dataset(seed, layout, 1, "opposite")[-1].reshape(n, -1, 12)
                source = twin_data.dataset(seed, layout, 1, "source")[-1].reshape(n, -1, 12)
            for i in np.setdiff1d(np.arange(n), reached):
                x = path[i, 1:]
                d2 = ((x[:, :2] + goals[i]) ** 2).sum(axis=1)
                expected = _rows(2 / (1 + d2 / 0.6**2) - 1)
                np.testing.assert_allclose(opposite[i], expected, atol=1e-14, rtol=0)
                if sensors < 4:
                    continue
                matches = []
                for a in range(sensors):
                    for b in range(sensors):
                        d2 = (x[:, a] - goals[i, 0]) ** 2 + (x[:, b] - goals[i, 1]) ** 2
                        expected = _rows(2 / (1 + d2 / 0.6**2) - 1)
                        if np.allclose(source[i], expected, atol=1e-14, rtol=0):
                            matches.append((a, b))
                self.assertTrue(matches)
                self.assertTrue(all(a != b and {a, b} != {0, 1} for a, b in matches))

    def test_changing_a_zero_branch_never_changes_a_history(self):
        seed, layout, n = 342, 3, 16
        raw, actions, _ = streams.trajectories(seed, layout, n, LENGTH)
        changed = raw.copy()
        changed[:, 1 + LENGTH + 2] += 10
        for variant in ("opposite", "source"):
            with (
                patch.object(scale_data, "EPISODES", n),
                patch.object(streams, "trajectories", side_effect=[(raw, actions, None), (changed, actions, None)]),
            ):
                initial = twin_data.dataset(seed, layout, 1, variant)
                revised = twin_data.dataset(seed, layout, 1, variant)
            self.assert_bytes(initial[0], revised[0])
            self.assert_bytes(initial[1], revised[1])
            expected = np.zeros_like(initial[3], dtype=bool)
            expected[:: LENGTH // 4, 10] = True
            np.testing.assert_array_equal(initial[3] != revised[3], expected)

    def test_recorded_reward_enters_only_after_the_command(self):
        seed, layout, n = 343, 3, 16
        raw, actions, _ = streams.trajectories(seed, layout, n, LENGTH)
        _, reached = _draws(seed, n, *SHAPES[layout])
        # A reached goal can legitimately depend on a later recorded endpoint.
        # Change only a visit whose target was sampled independently.
        i = np.setdiff1d(np.arange(n), reached)[0]
        changed = raw.copy()
        changed[i, [4, LENGTH + 1]] += 10  # Step four is also the first held endpoint.
        for variant in ("opposite", "source"):
            with (
                patch.object(scale_data, "EPISODES", n),
                patch.object(streams, "trajectories", side_effect=[(raw, actions, None), (changed, actions, None)]),
            ):
                initial = twin_data.dataset(seed, layout, 1, variant)[-1]
                revised = twin_data.dataset(seed, layout, 1, variant)[-1]
            row = i * (LENGTH // 4)
            # The recorded fourth reward belongs to the first fork's target,
            # then to the second and third histories. It has expired by fork four.
            np.testing.assert_array_equal(np.argwhere(initial != revised), [[row, 8], [row + 1, 4], [row + 2, 0]])

    def test_distinct_blocks_resume_deterministically_and_invalid_input_fails(self):
        with patch.object(scale_data, "EPISODES", 16):
            for variant in ("source", "opposite"):
                whole = twin_data.dataset(340, 3, 2, variant)
                for block in (0, 1):
                    part = twin_data.dataset(scale_data.block_seed(340, block), 3, 1, variant)
                    for a, b in zip(whole, part, strict=True):
                        self.assert_bytes(a[block * len(b) : (block + 1) * len(b)], b)
        for args in ((1, 4, 1, "source"), (0, 2, 0, "source"), (0, 2, True, "opposite"), (0, 2, 1, "other")):
            with self.assertRaises(ValueError):
                twin_data.dataset(*args)
