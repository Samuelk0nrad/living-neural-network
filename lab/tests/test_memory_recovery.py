"""Audit event timing, actuator queues, branch isolation and feedback-free controls."""

import json
import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval, proposal_sampling
from lab.continual.attention import recovery as study
from lab.continual.context import ContextAgent
from lab.continual.worlds import FAMILIES, Batch


class RecoveryTests(unittest.TestCase):
    def test_world_matches_independent_single_ticks_without_revealing_hidden_changes(self):
        actions = np.random.default_rng(42).uniform(-1, 1, (5, 3))
        original = actions.copy()
        for slot, change in product(range(len(FAMILIES)), study.CHANGES):
            world = study._World(19, slot)
            native = Batch(
                np.random.default_rng([19, 7051, slot]), 1, family=FAMILIES[slot], sensors=5, motors=3, ticks=1
            )
            np.testing.assert_array_equal(world.reading, np.append(native.observation[0, world.order], 0))
            for t, action in enumerate(actions):
                switched = t >= 2
                for tick in range(4):
                    cmd = action.copy()
                    if switched and change == "motor":
                        cmd[world.motor] *= -1
                    if switched and change == "delay" and tick < 2:
                        cmd = actions[t - 1]
                    native.step(cmd[None])
                x = native.observation[0]
                target = -world.target if switched and change == "goal" else world.target
                expected = 2 / (1 + np.sum((x[:2] - target) ** 2) / 0.6**2) - 1
                self.assertEqual(world.step(action, change if switched else None), expected)
                np.testing.assert_array_equal(world.reading, np.append(x[world.order], expected))
        np.testing.assert_array_equal(actions, original)

    def test_unchanged_twin_replay_removes_spurious_recovery_for_open_loop_commands(self):
        zero = study.suite(None, 1)
        random = study.suite(None, 1, control="random")
        self.assertEqual([(r["family"], r["change"]) for r in zero], list(product(FAMILIES, study.CHANGES)))
        self.assertEqual([r["onset"] for r in zero], [r["onset"] for r in random])
        self.assertGreater(len({r["onset"] for r in zero}), 3)
        json.dumps(random, allow_nan=False)
        for row in zero + random:
            self.assertTrue(128 <= row["onset"] < 192)
            self.assertTrue(row["prefix_equal"])
            self.assertIsNone(row["first_response"])
            self.assertEqual(row["motor"] is None, row["change"] != "motor")
            for scores in row["windows"].values():
                self.assertEqual(scores["changed"], scores["replay"])
                self.assertEqual(scores["gain"], 0)
        for row in zero:
            scores = row["windows"]["all"]
            if row["change"] != "goal":
                self.assertEqual(scores["changed"], scores["unchanged"])
        for change in study.CHANGES:
            effects = [r["windows"]["all"] for r in random if r["change"] == change]
            self.assertTrue(any(v["changed"] != v["unchanged"] for v in effects))

    def test_every_prefix_is_identical_and_the_agent_only_remembers_requested_commands(self):
        # Exercise the actual frozen context and observe path with a deterministic
        # test chooser. No model or trained checkpoint is scored.
        calls = []

        def choose(agent, before, menu, *, horizon, reward):
            self.assertEqual((horizon, reward, agent.learning.method), (2, True, "frozen"))
            self.assertEqual(before.shape, (6,))
            step = agent.learning.seen
            self.assertEqual(menu.shape, (19 + 2 * (step % 2), 3))
            self.assertEqual(agent.memory[:, -1].sum(), min(128, step))
            index = int((before[-1] + 1) * 1000) % len(menu)
            calls.append((step, before.copy(), agent.past.copy(), agent.memory.copy(), menu[index].copy()))
            return menu[index].copy()

        with patch.object(ContextAgent, "choose", choose):
            model = SimpleNamespace(history=128, reward_window=128)
            rows = list(study._family(model, 1, 0, None))
        self.assertEqual(len(calls), 352 + 3 * 160)
        for i, row in enumerate(rows):
            start = row["onset"]
            branch = calls[352 + i * 160 : 352 + (i + 1) * 160]
            twin = calls[start : start + 160]
            self.assertEqual([item[0] for item in branch], list(range(start, start + 160)))
            for snapshot, copied in zip(twin[0], branch[0], strict=True):
                np.testing.assert_array_equal(copied, snapshot)
            if row["change"] == "goal":
                np.testing.assert_array_equal(branch[1][1][:-1], twin[1][1][:-1])
                self.assertNotEqual(branch[1][1][-1], twin[1][1][-1])
            response = next((t for t in range(160) if not np.array_equal(branch[t][4], twin[t][4])), None)
            self.assertEqual(row["first_response"], response)
            self.assertGreaterEqual(response, 1)
            # At offset 128 the oldest measured outcome is the first affected one.
            np.testing.assert_allclose(branch[128][3][0, :-1], branch[1][1], atol=1e-14, rtol=0)
            np.testing.assert_array_equal(branch[128][2][:, :3], [item[4] for item in branch[:128]])

            world = study._World(1, 0)
            pre = [world.step(c[4], None) for c in calls[:start]]
            self.assertEqual(row["pre"], np.mean(pre[-16:]))
            changed, replay = deepcopy(world), deepcopy(world)
            traces = {
                "unchanged": [world.step(c[4], None) for c in twin],
                "changed": [changed.step(c[4], row["change"]) for c in branch],
                "replay": [replay.step(c[4], row["change"]) for c in twin],
            }
            intervals = {
                "impact": (0, 1),
                "early": (1, 5),
                "next": (5, 21),
                "late": (21, 128),
                "fresh": (128, 160),
                "all": (0, 160),
            }
            self.assertEqual(study.WINDOWS, intervals)
            for name, (left, right) in intervals.items():
                scores = row["windows"][name]
                for key, trace in traces.items():
                    self.assertEqual(scores[key], np.mean(trace[left:right]))
                self.assertEqual(scores["gain"], scores["changed"] - scores["replay"])
            self.assertEqual(row["windows"]["impact"]["gain"], 0)

    def test_extended_menus_and_invalid_configuration(self):
        menus = study._menus(25)
        self.assertEqual(len(menus), 352)
        for t, menu in enumerate(menus):
            self.assertEqual(menu.shape, (19 + 2 * (t % 2), 3))
        for visit, segment in enumerate((menus[:250], menus[250:])):
            raw = command_interval.proposals(25, 3, 4, "budget", visit=visit)
            for menu in segment:
                np.testing.assert_array_equal(menu, proposal_sampling.transform(next(raw), "radius-square"))
        with self.assertRaises(ValueError):
            study.suite(None, 1, control="adaptive")
        with self.assertRaises(ValueError):
            study.suite(object(), 1, control="zero")
        for seed in (-2, 1.5, True):
            with self.assertRaises(ValueError):
                study.suite(None, seed)
