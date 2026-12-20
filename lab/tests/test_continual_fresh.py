"""Audit the new family protocol without trying controllers on the held-out physics."""

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import fresh
from lab.continual.gated import GatedModel
from lab.continual.lifetime import ROUTE
from lab.continual.ports import PortPredictor
from lab.continual.recurrent import RecurrentAgent
from lab.continual.value import ValueAgent, ValuePredictor
from lab.continual.wire_memory import WireAgent, WireMemory


class Counter:
    motors = 2
    crashes = 0

    def __init__(self, seed, delayed=False):
        self.seed, self.delayed = seed, delayed
        self.count = 0
        self.observation = np.array([0.3, -0.5])

    def step(self, action):
        self.count += 1
        self.observation = self.observation + 0.1 * action
        return float(self.count) / 100


@patch.object(fresh, "Rover", Counter)
class TransferTests(unittest.TestCase):
    def test_returning_preserves_the_rover_and_matches_every_control(self):
        bodies = fresh.instances(3)
        self.assertEqual([(b.seed, b.delayed) for b in bodies], [(3, False), (100003, True), (200003, False)])
        for program, models in (
            ("memory", [("single", RecurrentAgent, GatedModel(3), 7)]),
            ("joint", [("fixed", ValueAgent, ValuePredictor(3), 7), ("learned", WireAgent, WireMemory(3), 7)]),
        ):
            initial = [[w.copy() for w in m.weights] for _, _, m, _ in models]
            results = fresh.measure_returns(3, program, models, (2, 5), steps=11)["cases"]
            self.assertEqual(
                set(results), {*fresh.CONTROLS, *(m + "_" + t for m, *_ in models for t in ("slow", "frozen"))}
            )
            for case in results.values():
                self.assertEqual([x["seed"] for x in case["trials"]], [2, 5])
                for trial in case["trials"]:
                    self.assertEqual(tuple(v["body"] for v in trial["visits"]), ROUTE)
                    self.assertEqual(
                        [v["no_gap"] is None for v in trial["visits"]], [True, True, False, True, False, False]
                    )
                    for j, v in enumerate(trial["visits"]):
                        self.assertAlmostEqual(v["early"], (6 + ROUTE[:j].count(v["body"]) * 11) / 100)
                        if v["no_gap"] is not None:
                            self.assertEqual(v["early"], v["no_gap"])
            for weights, (_, _, model, _) in zip(initial, models, strict=True):
                for before, after in zip(weights, model.weights, strict=True):
                    np.testing.assert_array_equal(before, after)

    def test_frozen_models_share_seeds_and_charge_for_teacher(self):
        model = PortPredictor(3, width=48)
        initial = [w.copy() for w in model.weights]
        cases = {"learned_1": (model, 10), "repeat": (model, 10)}
        results = fresh.measure_starts(3, "data", cases, (2, 5), steps=11, teacher_updates=13)["cases"]
        self.assertEqual(results["learned_1"]["teacher_updates"], 13)
        self.assertEqual(results["repeat"]["teacher_updates"], 0)
        self.assertEqual(results["learned_1"]["trials"], results["repeat"]["trials"])
        for case in results.values():
            self.assertEqual(
                [(t["seed"], t["delayed"]) for t in case["trials"]], [(2, False), (2, True), (5, False), (5, True)]
            )
        for before, after in zip(initial, model.weights, strict=True):
            np.testing.assert_array_equal(before, after)
