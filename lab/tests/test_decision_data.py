"""Independent checks for alternative futures, allocation of simulator steps and label isolation."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from lab.continual import latency_training, proposal_sampling
from lab.continual.attention import scale_data, streams
from lab.continual.data import LENGTH, SHAPES
from lab.continual.decisions import data
from lab.continual.worlds import FAMILIES, HOLDOUT, Batch


class BranchTests(unittest.TestCase):
    def test_subsets_are_independent_copies_even_with_memory_and_multiple_links(self):
        for family in (*FAMILIES, HOLDOUT):
            rng = np.random.default_rng(8155)
            full = Batch(rng, 6, family=family, sensors=14, motors=3, ticks=4, delay_ticks=np.arange(6) % 4)
            for _ in range(13):
                full.step(rng.uniform(-1, 1, (6, 3)))
            parent = deepcopy(full)
            rows = np.array([4, 2, 1, 4], dtype=np.uint32)
            selected = full.fork(rows)
            self.assertFalse(selected.observation.flags.writeable)
            np.testing.assert_array_equal(selected.observation, full.observation[rows])
            actions = rng.uniform(-1, 1, (3, len(rows), 3))
            references = [deepcopy(parent) for _ in rows]
            for command in actions:
                scores = selected.step(command)
                for j, (row, world) in enumerate(zip(rows, references, strict=True)):
                    expected = world.step(np.broadcast_to(command[j], (6, 3)))
                    self.assertEqual(scores[j], expected[row])
                    np.testing.assert_array_equal(selected.observation[j], world.observation[row])
            for key in ("_x", "_v", "_drive", "_pending", "_observation"):
                np.testing.assert_array_equal(getattr(full, key), getattr(parent, key))
            for bad in ([], 1, [1.0], [False], [[1]], [-1], [6]):
                with self.assertRaises(ValueError):
                    full.fork(bad)

    def test_balance_prefixes_and_recover_all_kept_training_examples(self):
        n = scale_data.EPISODES
        for layout, (_, motors) in enumerate(SHAPES):
            chosen = data.positions(341, layout, n)
            self.assertTrue(np.all(np.count_nonzero(chosen, axis=1) == 3))
            self.assertTrue(np.all((chosen == 2).sum(1) <= 1))
            delays = latency_training.delays(341, layout, n, "ends")
            for ids in np.split(np.arange(n), 4):
                for d in (0, 2):
                    group = chosen[ids[delays[ids] == d]]
                    np.testing.assert_array_equal((group > 0).sum(0), np.full(8, 48))
                    np.testing.assert_array_equal((group == 2).sum(0), np.full(8, 6))
            pair_x, pair_u, pair_y, x, u, y = data.block(341, layout)
            original = scale_data.dataset(341, layout, 1)
            for value, reference in zip((pair_x, pair_u, pair_y), original, strict=True):
                np.testing.assert_array_equal(value, reference[np.flatnonzero(chosen)])
            rows = np.flatnonzero(chosen == 2)
            np.testing.assert_array_equal(x, original[0][rows])
            np.testing.assert_array_equal(y[:, 0], original[2][rows, 1])
            self.assertEqual(u.shape, (384, 21, motors))
            self.assertEqual(y.shape, (384, 21, 2, SHAPES[layout][0] + 1))
            draws = np.random.default_rng([341, 8102, layout]).uniform(-1, 1, (n, 10, motors))
            for j in (0, 10, 383):
                m = draws[rows[j] // 8]
                expected = proposal_sampling.transform(np.vstack((np.zeros((1, motors)), m, -m)), "radius-square")
                np.testing.assert_array_equal(u[j], expected)

    def test_meter_the_true_branch_budget_and_keep_alternatives_out_of_goal_selection(self):
        counted = 0
        advance = Batch.step

        def meter(world, actions):
            nonlocal counted
            counted += world.count
            return advance(world, actions)

        with patch.object(Batch, "step", meter):
            baseline = data.block(342, 2)
        self.assertEqual(counted, 1024 * 56)
        self.assertEqual(data.COMMANDS, 56)
        with patch.object(data, "proposals", return_value=np.zeros((1024, 21, 3))):
            changed = data.block(342, 2)
        for a, b in zip(baseline[:4], changed[:4], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(changed[-1], np.broadcast_to(changed[-1][:, :1], changed[-1].shape))
        self.assertGreater(np.max(np.abs(baseline[-1] - changed[-1])), 0.1)

    def test_all_menu_actions_match_a_manual_20ms_queue_in_every_family(self):
        # Reconstruct the unbranched path, hidden goals and unshifted observations
        # independently. Compare all 21 actions on the final fork within each stratum.
        seed, layout, n = 342, 3, 512
        sensors, motors = SHAPES[layout]
        *_, menus, targets = data.block(seed, layout, n)
        ids, times = np.where(data.positions(seed, layout, n) == 2)
        raw, commands, _ = streams.trajectories(seed, layout, n, LENGTH)
        rng = np.random.default_rng([seed, 611, sensors, motors])
        goals = rng.uniform(-0.55, 0.55, (n, 2))
        goals[rng.permutation(n)[: round(n / 3)]] = 0
        rng = np.random.default_rng([seed, 940, sensors, motors])
        reached = rng.permutation(n)[: n // 2]
        goals[reached] = raw[reached, rng.integers(1, LENGTH + 1, len(reached)), :2]
        delays = latency_training.delays(seed, layout, n, "ends")
        for slot, group in enumerate(np.split(np.arange(n), 4)):
            rng = np.random.default_rng([seed, 30, layout, slot])
            world = Batch(rng, len(group), family=FAMILIES[slot], sensors=sensors, motors=motors, ticks=1)
            pending = np.zeros((len(group), motors))
            for t in range(31):
                for tick in range(4):
                    world.step(np.where(tick < delays[group, None], pending, commands[group, t]))
                pending = commands[group, t]
            check = np.flatnonzero((times == 7) & np.isin(ids, group))
            self.assertEqual(set(delays[ids[check]]), {0, 2})
            local = ids[check] - group[0]
            for j in range(21):
                branch = deepcopy(world)
                action = np.zeros_like(pending)
                action[local] = menus[check, j]
                previous = branch.observation[local]
                for tick in range(8):
                    branch.step(np.where(tick < delays[group, None], pending, action))
                    if tick in (3, 7):
                        label = targets[check, j, tick // 4]
                        actual = branch.observation[local]
                        np.testing.assert_allclose(label[:, :-1], actual - previous, rtol=0, atol=5e-16)
                        previous = actual
                        d = actual[:, :2] - goals[ids[check]]
                        np.testing.assert_allclose(
                            label[:, -1], 2 / (1 + (d**2).sum(1) / 0.6**2) - 1, rtol=0, atol=1e-15
                        )

    def test_unchanged_optimizer_exposure_and_exact_reshuffling(self):
        order, pairs, menus = data.schedule(346)
        self.assertEqual(order, [i for i, _ in scale_data.schedule(346, 8, 8, 256)])
        self.assertEqual(2 * pairs.size + 21 * menus.size, 8192 * 512)
        self.assertEqual(data.BRANCHES, 512)
        for layout in range(4):
            for batch, total in ((pairs, 24576), (menus, 3072)):
                indices = batch[np.asarray(order) == layout].ravel()
                for start in range(0, len(indices), total):
                    block = indices[start : start + total]
                    self.assertEqual(np.unique(block).size, len(block))
                    self.assertTrue(np.all((block >= 0) & (block < total)))
                if batch is menus:
                    np.testing.assert_array_equal(np.bincount(indices), np.full(total, 8))
        with self.assertRaises(ValueError):
            data.positions(341, 0, 128)


class CoverageTests(unittest.TestCase):
    def test_exact_cost_and_shared_states_directions_and_consequences(self):
        n = 512
        seed = 919
        original_step = Batch.step

        def meter(world, actions):
            nonlocal measured
            measured += world.count
            return original_step(world, actions)

        for layout in range(len(SHAPES)):
            small = data.positions(seed, layout, n)
            full = data.positions(seed, layout, n, expanded=True)
            np.testing.assert_array_equal(small > 0, full > 0)
            self.assertTrue((full[small == 2] == 2).all())
            np.testing.assert_array_equal((full == 2).sum(1), np.ones(n))
            self.assertTrue(((full == 3).sum(1) <= 1).all())
            delays = latency_training.delays(seed, layout, n, "ends")
            for ids in np.split(np.arange(n), 4):
                for delay in (0, 2):
                    group = full[ids[delays[ids] == delay]]
                    np.testing.assert_array_equal((group == 2).sum(0), np.full(8, 8))
                    np.testing.assert_array_equal((group == 3).sum(0), np.full(8, 2))
            with patch.object(Batch, "step", meter):
                measured = 0
                expanded = data.block(seed, layout, n, allocation="expanded")
                self.assertEqual(measured, n * 91)
                measured = 0
                seven = data.block(seed, layout, n, allocation="seven")
                self.assertEqual(measured, n * 56)
            base = data.block(seed, layout, n)
            self.assertEqual(len(seven[3]), n * 10 // 8)
            old = small[full >= 2] == 2
            for i, (before, large, short) in enumerate(zip(base, expanded, seven, strict=True)):
                np.testing.assert_array_equal(before, large if i < 3 else large[old])
                np.testing.assert_array_equal(short, large if i < 4 else large[:, [0, 1, 2, 3, 11, 12, 13]])
            for menu in (expanded, seven):
                which = full[full > 0] >= 2
                np.testing.assert_array_equal(menu[3], base[0][which])
                np.testing.assert_array_equal(menu[5][:, 0], base[2][which, 1])

    def test_forecast_budget_and_ordinary_pairs_are_identical(self):
        base, expanded, seven = (data.schedule(383, allocation=name) for name in ("standard", "expanded", "seven"))
        for plan, width in ((seven, 7), (expanded, 21)):
            self.assertEqual(plan[0], base[0])
            np.testing.assert_array_equal(plan[1], base[1])
            self.assertEqual(plan[2].shape[1] * width, 252)
            for layout in range(len(SHAPES)):
                rows = plan[2][np.asarray(plan[0]) == layout].ravel()
                np.testing.assert_array_equal(np.sort(rows[:10240]), np.arange(10240))
