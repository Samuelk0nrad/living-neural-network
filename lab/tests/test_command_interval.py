"""Reproduce the original planner and check timing without reading any trial archives."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from lab.continual import (
    balanced,
    interval_training,
    planning_schedule,
    rank_training,
    reached_branches,
    screen,
    selection,
)
from lab.continual import command_interval as interval
from lab.continual.crane import Crane
from lab.continual.lifetime import STEPS, schedule
from lab.continual.tray import TiltTray
from lab.continual.worlds import FAMILIES, Batch
from lab.transfer import TICKS
from lab.worlds.base import DT


class CommandIntervalTests(unittest.TestCase):
    def test_published_menus_identical_in_both_modes(self):
        published = [menu for _, _, menu in schedule(43000, 0, 3, STEPS, grid=False)]
        for mode in ("fixed", "budget"):
            np.testing.assert_array_equal(list(interval.proposals(43000, 3, TICKS, mode)), published)

    def test_proposal_counts_symmetry_and_common_directions_at_shared_times(self):
        self.assertEqual(interval.DURATION * DT, 20)
        bank = {}
        for ticks in interval.INTERVALS:
            for mode in ("fixed", "budget"):
                with self.subTest(ticks=ticks, mode=mode):
                    menus = list(interval.proposals(43000, 2, ticks, mode))
                    self.assertEqual(len(menus) * ticks, interval.DURATION)
                    # 125 odd menus at 160 ms cannot add to an even total.
                    budget = 4999 if ticks == 8 else 5000
                    self.assertEqual(sum(map(len, menus)), budget if mode == "budget" else 25 * len(menus))
                    for i, menu in enumerate(menus):
                        n = len(menu) // 2
                        self.assertEqual(len(menu), 2 * n + 1)
                        self.assertLessEqual(abs(len(menu) - (5 * ticks if mode == "budget" else 25)), 1)
                        self.assertFalse(menu[0].any())
                        self.assertTrue((abs(menu) <= 1).all())
                        directions = menu[1 : n + 1]
                        self.assertTrue(np.array_equal(directions, -menu[n + 1 :]))
                        previous = bank.setdefault(i * ticks, directions)
                        size = min(n, len(previous))
                        self.assertTrue(np.array_equal(previous[:size], directions[:size]))
                        if n > size:
                            bank[i * ticks] = directions

    def test_five_ticks_replays_every_immediate_action_with_frozen_weights(self):
        model = selection.configure(balanced.BalancedProbe(330, "motion", True, width=8, features=7), "p0.001")
        weights = [w.copy() for w in model.weights]

        def replay(visit, *options):
            body = screen.body("cartpole", 43000)
            body._world.falls = 3  # Count only falls during the visit.
            with patch.object(body, "step", wraps=body.step) as step:
                scores = visit(model, body, 43000, *options)
            return scores, np.stack([call.args[0] for call in step.call_args_list])

        published, commands = replay(planning_schedule.visit, "immediate")
        actual, sent = replay(interval.visit, TICKS, "fixed")
        np.testing.assert_array_equal(sent, commands)
        self.assertEqual((actual["decisions"], actual["proposals"]), (200, 5000))
        for key in ("mean", "crashes"):
            self.assertEqual(actual[key], published[key])
        for key in ("early", "late"):
            self.assertAlmostEqual(actual[key], published[key], places=14)
        for before, after in zip(weights, model.weights, strict=True):
            np.testing.assert_array_equal(after, before)

    def test_eighty_ms_weights_whole_and_partial_intervals_by_elapsed_time(self):
        # Decision 63 spans physical ticks 248–251. Exactly half its interval
        # contributes to the early window. Decision 126 starts the late window.
        rewards = np.zeros(250)
        rewards[62], rewards[125] = 0.75, -0.5
        body = SimpleNamespace(observation=np.zeros(1), motors=1, crashes=0, step=Mock(side_effect=rewards))
        model = balanced.BalancedProbe(330, "motion", True, width=8, features=7)
        result = interval.visit(model, body, 43000, 4, "budget")
        self.assertEqual((result["decisions"], result["proposals"]), (250, 5000))
        self.assertTrue(all(call.kwargs["ticks"] == 4 for call in body.step.call_args_list))
        self.assertAlmostEqual(result["mean"], 0.25 / 250)
        self.assertAlmostEqual(result["early"], 0.75 * 2 / 250)
        self.assertAlmostEqual(result["late"], -0.5 / 125)

    def test_splitting_a_hold_preserves_physics_reward_and_callback_count(self):
        rng = np.random.default_rng(42)
        factories = {name: (lambda name=name: screen.body(name, 43000)) for name in screen.BODIES}
        factories.update(tray=lambda: TiltTray(2), crane=lambda: Crane(2))
        for name, create in factories.items():
            with self.subTest(body=name):
                whole, split = create(), create()
                for action in rng.uniform(-1, 1, (20, whole.motors)):
                    reward = whole.step(action)
                    ticks = []
                    a = split.step(action, ticks=2, on_tick=lambda ticks=ticks: ticks.append(2))
                    b = split.step(action, ticks=3, on_tick=lambda ticks=ticks: ticks.append(3))
                    self.assertEqual(ticks, [2, 2, 3, 3, 3])
                    self.assertAlmostEqual(reward, (2 * a + 3 * b) / 5, places=14)
                    np.testing.assert_array_equal(split.observation, whole.observation)
                    self.assertEqual(split.crashes, whole.crashes)
                for invalid in (0, -1, True, 4.0):
                    with self.assertRaises(ValueError):
                        split.step(action, ticks=invalid)
                    np.testing.assert_array_equal(split.observation, whole.observation)

    def test_unsupported_menu_settings(self):
        for ticks, mode in ((3, "budget"), (True, "budget"), (4.0, "fixed"), (5, "invalid")):
            with self.assertRaises(ValueError):
                next(interval.proposals(43000, 2, ticks, mode))


class IntervalTrainingTests(unittest.TestCase):
    def test_five_tick_training_exactly_reproduces_reach_zero(self):
        expected, updates = reached_branches.fit(330, episodes=16, epochs=1)
        actual, steps = interval_training.fit(330, (5,), episodes=16, epochs=1)
        self.assertEqual(updates, 4)
        self.assertEqual(steps, updates)
        for source, target in zip(expected.weights, actual.weights, strict=True):
            np.testing.assert_array_equal(target, source)

    def test_generated_physics_uses_requested_ticks_and_same_initial_draws(self):
        commands = np.random.default_rng(12).uniform(-1, 1, (3, 5, 2))
        for family in FAMILIES:
            with self.subTest(family=family):
                a, b = [Batch(np.random.default_rng(13), 5, family=family, ticks=t) for t in (1, 4)]
                np.testing.assert_array_equal(a.observation, b.observation)
                for command in commands:
                    for _ in range(4):
                        endpoint = a.step(command)
                    np.testing.assert_array_equal(b.step(command), endpoint)
                    np.testing.assert_array_equal(a.observation, b.observation)

    def test_whole_episodes_and_all_branches_are_stratified_within_each_family(self):
        times = (2, 4, 5, 8)
        n = len(FAMILIES) * len(times) * 2
        mixed = interval_training.data(330, 1, n, 8, times)
        counts = []
        for ticks in times:
            pure = interval_training.data(330, 1, n, 8, (ticks,))
            matches = np.ones(n, dtype=bool)
            for actual, expected in zip(mixed, pure, strict=True):
                self.assertEqual(len(actual), n * len(rank_training.PREFIXES))
                matches &= (actual == expected).reshape(n, -1).all(axis=1)
            self.assertTrue((matches.reshape(len(FAMILIES), -1).sum(axis=1) == 2).all())
            counts.append(matches)
        np.testing.assert_array_equal(np.sum(counts, axis=0), np.ones(n))

    def test_reject_incomplete_layout_family_and_interval_blocks(self):
        for times, episodes in (((5,), 17), ((2, 5), 16), ((), 16)):
            with self.assertRaises(ValueError):
                interval_training.fit(330, times, episodes=episodes, epochs=1)
