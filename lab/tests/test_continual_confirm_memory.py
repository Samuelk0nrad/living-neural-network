"""Cheap protocol checks for the frozen body-memory confirmation."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from lab.continual import confirm_memory as study
from lab.continual.lifetime import ROUTE, GeneratedBody
from lab.transfer.heldout import Trial


class FakeModel:
    history = 8

    def __init__(self, *args):
        self.weights = [np.zeros((2, 3))]


class FakeAgent:
    def __init__(self, model, method, seed, **kwargs):
        self.model, self.method, self.seed = model, method, seed


class ConfirmMemoryTests(unittest.TestCase):
    def test_routes_use_expected_body_families_and_offsets(self):
        original = study.bodies(8000, "original")
        cable = study.bodies(8100, "cable")
        self.assertEqual(ROUTE, (0, 1, 0, 2, 1, 0))
        self.assertIsInstance(original[0], Trial)
        self.assertIsInstance(original[1], Trial)
        self.assertIsInstance(original[2], Trial)
        self.assertIsInstance(cable[0], GeneratedBody)
        self.assertEqual(cable[0].world.family, "cable")
        self.assertEqual(cable[1]._world.__class__, original[1]._world.__class__)
        self.assertEqual(cable[2]._world.__class__, original[2]._world.__class__)
        self.assertIsNotNone(original[1]._pending)
        self.assertIsNone(cable[1]._pending)
        self.assertEqual(cable[1]._wiring.seed, 108100)
        self.assertEqual(cable[2]._wiring.seed, 208100)

    def test_method_assignment(self):
        self.assertEqual(study.METHODS["base"], ("frozen", "online", "slow", "fast_only"))
        self.assertEqual(study.METHODS["scratch"], ("online",))
        self.assertEqual(study.METHODS["gated"], ("slow",))
        self.assertEqual(study.METHODS["switch_gru"], ("slow",))

    @patch.object(study, "lifetime", return_value=[{"body": 0}])
    @patch.object(study, "prediction_error", return_value=0.25)
    @patch.object(study, "train")
    @patch.object(study, "transitions", return_value=(np.zeros((1, 8, 4)), np.zeros((1, 2)), np.zeros((1, 2))))
    @patch.object(study, "samples", return_value=(np.zeros((1, 2, 2)), np.zeros((1, 1, 2))))
    @patch.object(study, "Temporal", FakeModel)
    def test_base_output_shape_seeds_and_routes(self, *_mocks):
        result = study.confirm(20, "base")
        self.assertEqual(set(result), {"model", "init", "parameters", "before", "lives"})
        self.assertEqual(result["model"], "base")
        self.assertEqual(result["init"], 20)
        self.assertEqual(len(result["lives"]), 64)
        self.assertEqual([row["route"] for row in result["lives"][:32]], ["original"] * 32)
        self.assertEqual([row["route"] for row in result["lives"][32:]], ["cable"] * 32)
        self.assertEqual({row["seed"] for row in result["lives"][:32]}, set(range(8000, 8008)))
        self.assertEqual({row["seed"] for row in result["lives"][32:]}, set(range(8100, 8108)))
        self.assertEqual({row["method"] for row in result["lives"]}, set(study.METHODS["base"]))
        self.assertTrue(all(len(row["visits"]) == 1 for row in result["lives"]))

    @patch.object(study, "run")
    def test_main_sends_frozen_jobs_to_shared_runner(self, runner):
        study.main(["--jobs", "3", "--output", "confirm.json"])
        args, kwargs = runner.call_args
        self.assertEqual(args[1], [(init, model) for init in range(20, 26) for model in study.MODELS])
        self.assertIs(args[2], study.confirm)
        self.assertEqual(kwargs["episodes"], 4096)
        self.assertEqual(kwargs["lives"], 8)


if __name__ == "__main__":
    unittest.main()
