"""Verify matched physical forks, causal history reconstruction and audit scoring."""

import json
import unittest
from copy import deepcopy
from itertools import product
from unittest.mock import patch

import numpy as np

from lab.continual import balanced, command_interval, goals
from lab.continual.attention import command_audit as audit
from lab.continual.attention import trust
from lab.continual.context import ContextAgent
from lab.continual.worlds import Batch


class CommandAuditTests(unittest.TestCase):
    def test_command_streams_goals_and_menus_are_matched(self):
        seed, layout, slot = 44, 2, 1
        uniform = list(audit.states(seed, layout, slot, "uniform", 0))
        delayed = list(audit.states(seed, layout, slot, "uniform", 40))
        held = list(audit.states(seed, layout, slot, "held4", 40))
        self.assertEqual(len(uniform), 2 * audit.WORLDS)
        for i, (a, b, c) in enumerate(zip(uniform, delayed, held, strict=True)):
            path, actions, menu, outcomes, targets, order = a
            prefix = 32 if i < audit.WORLDS else 128
            self.assertEqual(len(actions), prefix)
            self.assertEqual(len(menu), 19 + 2 * (i % 2))
            self.assertEqual(outcomes.shape, (len(menu), 2, 4))
            np.testing.assert_array_equal(np.sort(order), np.arange(4))
            self.assertTrue(np.any(np.all(path[1:32, :2] == targets["reached"], axis=1)))
            for other in (b, c):
                np.testing.assert_array_equal(path[0], other[0][0])
                np.testing.assert_array_equal(order, other[-1])
                np.testing.assert_array_equal(menu, other[2])
                np.testing.assert_array_equal(targets["independent"], other[4]["independent"])
            np.testing.assert_array_equal(actions, b[1])
            np.testing.assert_array_equal(actions[::4].repeat(4, axis=0), c[1])
            if prefix == 128:
                short = uniform[i - audit.WORLDS]
                np.testing.assert_array_equal(short[0], path[:33])
                np.testing.assert_array_equal(short[4]["reached"], targets["reached"])
            # Independently apply the live radius-square mapping, including zero.
            rng = np.random.default_rng([seed, 7061, layout, slot, prefix])
            stream = command_interval.proposals(int(rng.integers(2**31)), 3, 4, "budget")
            for _ in range(i % audit.WORLDS + 1):
                draw = next(stream)
            np.testing.assert_array_equal(menu, draw * np.abs(draw).max(axis=1, keepdims=True))

    def test_branch_endpoints_against_independent_single_tick_replay(self):
        # A separate 20 ms plant implements the queue by sending the last
        # request for two ticks. It never uses the batched delay mechanism.
        for slot, delay in product(range(4), (0, 40)):
            sensors, motors = audit.SHAPES[slot]
            rng = np.random.default_rng([18, 7062, slot, slot])
            body = Batch(rng, audit.WORLDS, family=audit.FAMILIES[slot], sensors=sensors, motors=motors, ticks=1)
            rows = list(audit.states(18, slot, slot, "held4" if slot % 2 else "uniform", delay))
            prior = np.zeros((audit.WORLDS, motors))
            time = 0
            for k, prefix in enumerate((32, 128)):
                batch = rows[k * audit.WORLDS : (k + 1) * audit.WORLDS]
                for t in range(time, prefix):
                    command = np.stack([r[1][t] for r in batch])
                    for j in range(4):
                        body.step(prior if j < delay // 20 else command)
                    prior = command
                time = prefix
                np.testing.assert_array_equal(body.observation, np.stack([r[0][-1] for r in batch]))
                for index in (0, 1, -1):
                    clone = deepcopy(body)
                    command = np.stack([r[2][index] for r in batch])
                    for j in range(8):
                        clone.step(prior if j < delay // 20 else command)
                        if j in (3, 7):
                            expected = np.stack([r[3][index, j // 4] for r in batch])
                            np.testing.assert_array_equal(clone.observation, expected)

    def test_restored_context_matches_observing_the_whole_visit(self):
        ordinary = balanced.BalancedProbe(12, "motion", True)
        learned = trust.configure(ordinary, "attention", trust.initialize(12, "attention"))
        padded = balanced.BalancedProbe(15, "motion", True, history=48)
        rows = list(audit.states(16, 2, 3, "held4", 40))
        for net, example in product((ordinary, learned, padded), (rows[0], rows[-1])):
            path, actions, menu, _, targets, order = example
            readings = path[:, order]
            rewards = goals._score(path[1:], targets["independent"])
            live = ContextAgent(net, "frozen", 27)
            live.connect(5, 3)
            before = np.append(readings[0], 0)
            for action, reading, reward in zip(actions, readings[1:], rewards, strict=True):
                after = np.append(reading, reward)
                live.observe(action, after - before, before=before)
                before = after
            expected = live.forecasts(before, menu, horizon=2)
            motion, scores = audit.predict(net, readings, actions, rewards, menu)
            np.testing.assert_array_equal(scores, expected)
            np.testing.assert_array_equal(menu[scores.mean(axis=1).argmax()], live.choose(before, menu, horizon=2))
            steps = net.dynamics.rollout(live.past, menu[:, None].repeat(2, axis=1))
            np.testing.assert_array_equal(motion, steps.cumsum(axis=1))

    def test_rank_regret_and_common_bias(self):
        motion = np.arange(12.0).reshape(3, 2, 2)
        values = np.array([[0, 0], [1, 0], [1, 1]])
        exact = audit.metrics(motion + 2, values - 3, motion, values)
        self.assertEqual(exact["motion_mse"], 0)
        self.assertEqual(exact["reward_mse"], 0)
        self.assertEqual(exact["rank"], 1)
        self.assertEqual(exact["menu_regret"], 0)
        self.assertEqual(exact["zero_regret"], 1)
        self.assertEqual(exact["random_regret"], 0.5)
        wrong = audit.metrics(motion, -values, motion, values)
        self.assertEqual(wrong["rank"], 0)
        self.assertEqual(wrong["pair_zero_regret"], 0.75)
        self.assertEqual(wrong["pair_regret"], 0.5)
        tied = audit.metrics(0 * motion, 0 * values, motion, values)
        self.assertEqual(tied["motion_mse"], tied["motion_null_mse"])
        self.assertEqual(tied["reward_mse"], tied["reward_null_mse"])
        self.assertEqual(tied["menu_regret"], 1)
        self.assertEqual(tied["rank_zero"], 0.5)
        self.assertEqual(tied["rank_nonzero"], 0.5)
        self.assertEqual(tied["pair_zero_regret"], 0.375)
        with self.assertRaisesRegex(ValueError, "finite"):
            audit.metrics(motion, values, motion * np.nan, values)

    def test_relabeling_cannot_change_existing_motion_or_physical_controls(self):
        net = balanced.BalancedProbe(27, "motion", True)
        original = [w.copy() for w in net.weights]
        with (
            patch.object(audit, "SHAPES", ((4, 3),)),
            patch.object(audit, "FAMILIES", ("lattice",)),
            patch.object(audit, "WORLDS", 2),
        ):
            result = audit.measure(net, 57)
            self.assertEqual(result, audit.measure(net, 57))
            other = audit.measure(balanced.BalancedProbe(98, "motion", True), 57)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["summary"]["menus"], 64)
        self.assertEqual(len(result["cells"]), 32)
        for row, alternative in zip(result["cells"], other["cells"], strict=True):
            self.assertEqual(row["menus"], 2)
            for key in ("motion_null_rmse", "reward_null_rmse", "zero_regret", "random_regret"):
                self.assertEqual(row[key], alternative[key])
        for i in range(0, 32, 4):
            scores = result["cells"][i : i + 4]
            np.testing.assert_allclose([r["motion_rmse"] for r in scores], scores[0]["motion_rmse"], atol=1e-14)
            for first, second in ((0, 1), (2, 3)):
                self.assertEqual(scores[first]["zero_regret"], scores[second]["zero_regret"])
        for before, after in zip(original, net.weights, strict=True):
            np.testing.assert_array_equal(before, after)
        with self.assertRaisesRegex(ValueError, "seed"):
            audit.measure(net, True)


if __name__ == "__main__":
    unittest.main()
