"""The post hoc schedules preserve draws and change only who chooses each action."""

import unittest
from itertools import product

import numpy as np

from lab.continual import balanced, selection
from lab.continual import exploration_cost as cost
from lab.continual import transfer_check as locked
from lab.continual.lifetime import STEPS, schedule


class Recorder:
    motors = 2
    observation = np.zeros(2)
    crashes = 0

    def __init__(self):
        self.actions = []

    def step(self, action):
        self.actions.append(action.copy())
        self.crashes += int(len(self.actions) == 10)
        return float(action[0])


class ExplorationCostTests(unittest.TestCase):
    def test_only_exploration_mask_changes(self):
        initial = schedule(83, 0, 3, STEPS, grid=False)
        self.assertGreater(sum(flag for flag, _, _ in initial), 8)
        for mode in ("scheduled", "eight", "none"):
            altered = cost.commands(initial, mode)
            for i, ((flag, draw, choices), (actual, command, proposals)) in enumerate(
                zip(initial, altered, strict=True)
            ):
                self.assertEqual(actual, flag if mode == "scheduled" else mode == "eight" and i < 8)
                self.assertIs(draw, command)
                self.assertIs(choices, proposals)
        with self.assertRaises(ValueError):
            cost.commands(initial, "other")

    def test_control_sends_every_forced_action_and_zero_everywhere_else(self):
        initial = schedule(13, 0, 2, STEPS, grid=False)
        for mode in ("scheduled", "eight", "none"):
            body = Recorder()
            draws = cost.commands(initial, mode)
            row = cost.visit(None, body, 13, draws, False)
            expected = np.array([cmd if flag else np.zeros(2) for flag, cmd, _ in draws])
            np.testing.assert_array_equal(body.actions, expected)
            self.assertEqual(row["nonzero_plans"], 0)
            self.assertEqual(row["crashes"], 1)
            self.assertEqual(row["first_eight"], np.mean(expected[:8, 0]))
            self.assertEqual(row["after_eight"], np.mean(expected[8:, 0]))
            self.assertAlmostEqual(row["mean"], (row["first_eight"] * 8 + row["after_eight"] * 192) / 200)

    def test_frozen_plan_reproduces_standard_visit_and_keeps_context_private(self):
        seed = 41
        net = selection.configure(balanced.BalancedProbe(42, "motion", True), locked.CALIBRATION)
        saved = [w.copy() for w in net.weights]
        body = locked.body("arm", seed)
        draws = schedule(seed, 0, body.motors, STEPS, grid=False)
        expected = balanced.visit(net, body, seed)
        standard = cost.visit(net, locked.body("arm", seed), seed, draws, True)
        for field in ("mean", "early", "late", "crashes"):
            self.assertEqual(standard[field], expected[field])
        prefix = cost.commands(draws, "eight")
        for use_model in (True, False):
            row = cost.visit(net, locked.body("arm", seed), seed, prefix, use_model)
            self.assertEqual(row["first_eight"], standard["first_eight"])
        self.assertEqual(cost.visit(net, locked.body("arm", seed), seed, draws, True), standard)
        for before, after in zip(saved, net.weights, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_summary_retains_pairing_and_keeps_tray_out_of_seven_body_average(self):
        raw = {"runs": [], "steps": STEPS, "prefix": 8}
        for init in locked.INITS:
            trials = []
            for name, seed in product(locked.BODIES, locked.seeds(init)):
                row = {"body": name, "seed": seed}
                for case in cost.CASES:
                    value = float(case == "transfer") * (-1 if name == "tray" else 1)
                    row[case] = {"mean": value, "after_eight": value, "crashes": 0, "nonzero_plans": 0}
                trials.append(row)
            raw["runs"].append({"init": init, "trials": trials})
        report = cost.summarize(raw)
        main = report["main"]["paired"]["transfer-neutral"]
        self.assertEqual((main["gain"], main["wins"], main["positive"]), (1, 672, 12))
        tray = report["tray"]["paired"]["transfer-neutral"]
        self.assertEqual((tray["gain"], tray["n"], tray["negative"]), (-1, 96, 12))
        raw["runs"][0]["trials"].reverse()
        with self.assertRaises(ValueError):
            cost.summarize(raw)
