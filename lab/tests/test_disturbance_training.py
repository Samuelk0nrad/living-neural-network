"""Reproduce the renewal clock, physical branches, matched labels and controls."""

from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import disturbance_training as d
from lab.continual import latency_training, rank_training, reached_branches, unstable_training


class DisturbanceTrainingTests(TestCase):
    def test_matched_events_move_the_field_only_and_reverse_the_force(self):
        delay = np.tile([0, 2], 16)
        worlds = [d._paired_worlds(340, k, 2, 0, delay)[0] for k in tuple(d.CASES)[1:]]
        normal, steep, well = worlds
        last = np.zeros(len(delay), dtype=int)
        offsets, times = [], []
        for world in worlds:
            for lag in (0, 2):
                self.assertEqual(world.active[delay == lag].sum(), 8)
            np.testing.assert_array_equal(world.active, steep.active)
            np.testing.assert_array_equal(world.axis, steep.axis)
            np.testing.assert_array_equal(world.slope, steep.slope)
        for tick in range(1, 129):
            requested = np.full((len(delay), 2), 0.15)
            due = steep.active & (steep.next_tick == tick)
            prior = steep.origin.copy()
            if due.any():
                unchanged = deepcopy(steep)
                unchanged.next_tick[due] += 1000
                unchanged._tick(requested)
            for world in worlds:
                world._tick(requested)
            np.testing.assert_array_equal(steep.origin[~due], prior[~due])
            for world in (normal, well):
                np.testing.assert_array_equal(world.next_tick, steep.next_tick)
                np.testing.assert_array_equal(world.renewals, steep.renewals)
            if not due.any():
                continue
            for field in ("_x", "_v", "_drive", "_pending", "_goal"):
                np.testing.assert_array_equal(getattr(steep, field), getattr(unchanged, field))
            times.append(tick)
            gaps = tick - last[due]
            self.assertTrue(((d.GAPS[0] <= gaps) & (gaps <= d.GAPS[1])).all())
            last[due] = tick
            shift = steep.origin[due] - steep._x[0, due]
            along = (shift * steep.axis[due]).sum(axis=1)
            np.testing.assert_allclose(np.abs(along), d.OFFSET)
            np.testing.assert_allclose(shift, along[:, None] * steep.axis[due], atol=1e-15)
            offsets.extend(along)
            np.testing.assert_allclose(steep.acceleration()[due], -well.acceleration()[due], atol=1e-12)
            np.testing.assert_allclose(steep.acceleration()[due], 3 * normal.acceleration()[due], atol=1e-12)
        self.assertEqual(set(np.sign(offsets)), {-1, 1})
        self.assertEqual({t % 4 for t in times}, {0, 1, 2, 3})
        self.assertTrue((steep.renewals[steep.active] >= 5).all())
        np.testing.assert_array_equal(steep.renewals[~steep.active], 0)

    def test_forks_copy_pending_commands_and_future_events(self):
        delays = latency_training.delays(340, 2, 64, "ends").reshape(4, -1)
        factory = partial(d.RenewingBatch, case="repeat-steep")
        for slot, block in enumerate(delays):
            body, original, actions = d._paired_worlds(340, "repeat-steep", 2, slot, block)
            obs, commands, ends = rank_training.collect(
                340, 2, slot, len(block), zero=True, ticks=4, delay_ticks=block, batch_factory=factory
            )
            np.testing.assert_array_equal(commands.swapaxes(0, 1), actions)
            np.testing.assert_array_equal(obs[:, 0], original.observation)
            for t, action in enumerate(actions):
                if t in rank_training.PREFIXES:
                    endpoints = []
                    held, zero = deepcopy(body), deepcopy(body)
                    for branch, cmd in ((held, action), (zero, np.zeros_like(action))):
                        np.testing.assert_array_equal(branch._pending, body._pending)
                        np.testing.assert_array_equal(branch.origin, body.origin)
                        for _ in range(2):
                            branch.step(cmd)
                            endpoints.append(branch.observation)
                    np.testing.assert_array_equal(held.next_tick, zero.next_tick)
                    np.testing.assert_array_equal(held.renewals, zero.renewals)
                    np.testing.assert_array_equal(ends[:, t // rank_training.STRIDE], np.stack(endpoints, axis=1))
                body.step(action)
                original.step(action)
                np.testing.assert_array_equal(body.observation, obs[:, t + 1])
                np.testing.assert_array_equal(body.observation[~body.active], original.observation[~body.active])

    def test_unaffected_examples_keep_reached_goals_and_rewards(self):
        active = []

        def capture(*args, **kwargs):
            batch = d.RenewingBatch(*args, **kwargs, case="repeat-hill")
            active.append(batch.active)
            return batch

        opts = dict(variant="future", ticks=4, delay_ticks=latency_training.delays(340, 1, 64, "ends"))
        base = reached_branches.labelled(340, 1, 64, 8, **opts)
        treatment = reached_branches.labelled(340, 1, 64, 8, batch_factory=capture, **opts)
        same = ~np.concatenate(active)
        self.assertEqual(same.sum(), 32)
        np.testing.assert_array_equal(base[1], treatment[1])
        for a, b in zip(base, treatment, strict=True):
            np.testing.assert_array_equal(a[same], b[same])
        self.assertFalse(np.array_equal(base[2][~same], treatment[2][~same]))

    def test_diagnostics_cover_both_futures_and_match_earlier_baseline(self):
        base, _, hill, well = [d.mechanics(340, k, episodes=64) for k in d.CASES]
        original = unstable_training.mechanics(340, "base", episodes=64)
        for key in ("inside", "fork_growth", "at_wall"):
            self.assertEqual(base[key], original[key])
        self.assertEqual(base["renewals"], 0)
        self.assertEqual(hill["changed"], 32)
        self.assertEqual(hill["renewals"], well["renewals"])
        self.assertEqual(hill["renewed"], well["renewed"])
        self.assertGreater(sum(hill["fork_growth"]), sum(base["fork_growth"]))
        self.assertGreater(sum(hill["zero_growth"]), sum(base["zero_growth"]))
        self.assertGreater(hill["two_or_more"], base["two_or_more"])
        self.assertTrue(np.all(np.array(hill["position_gap"]) > 0))

    def test_reward_contrast_averages_each_branch_before_taking_absolute_values(self):
        examples = []
        for layout in range(4):
            delays = latency_training.delays(340, layout, 16, "ends")
            rewards = reached_branches.labelled(
                340, layout, 16, 8, variant="future", ticks=4, delay_ticks=delays
            )[-1]
            a, b, c, e = rewards[:, 32:].reshape(16, 8, 4).transpose(2, 0, 1)
            examples.append(abs((a + b) - (c + e)) / 2)
        expected = np.concatenate(examples).mean(axis=0)
        np.testing.assert_allclose(d.reward_gap(340, "base", episodes=64), expected)

    def test_reference_weights_and_archive_guard(self):
        opts = dict(episodes=64, epochs=1)
        actual, steps = d.fit(340, "base", **opts)
        reference, expected = latency_training.fit(340, "ends", ticks=4, **opts)
        self.assertEqual(steps, expected)
        for a, b in zip(actual.weights, reference.weights, strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())
        with self.assertRaises(ValueError):
            d.fit(340, "unknown", **opts)
        with TemporaryDirectory() as directory, patch.object(d.control_selection, "assess") as assess:
            path = Path(directory)
            (path / "base-340.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                d.score({"init": 340, "case": "base", "sha256": "bad"}, path)
            assess.assert_not_called()
