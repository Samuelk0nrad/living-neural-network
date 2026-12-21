"""Verify the frozen Large 341 viewer against the nominated NumPy model on unrelated starts."""

import json
import unittest
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval, control_selection, motion_check
from lab.continual.attention import gpu_file_confirm, gpu_files
from lab.continual.context import ContextAgent
from lab.continual.timing_check import Delay
from lab.watch.experiment import ATTENTION, MODELS, Experiment, menu


class LargeViewerTests(unittest.TestCase):
    def test_only_the_nominated_file_and_matched_frozen_comparisons(self):
        nominated = gpu_file_confirm.selected()["gpu"]
        checkpoint = MODELS["gpu"]
        self.assertEqual(checkpoint.gpu_spec, nominated)
        with patch("pathlib.Path.read_text", side_effect=AssertionError("No experiment archives at runtime")):
            options = menu()
            net = checkpoint.load("frozen", 94970).model
            wrong = replace(checkpoint, gpu_spec={**nominated, "sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "Different weights"):
                wrong.load("frozen", 94970)
        self.assertTrue(all(not w.flags.writeable for w in net.weights))
        self.assertEqual((options["defaultModel"], options["defaultSeed"]), ("candidate", 56000))
        models = options["models"]
        gpu = models["gpu"]
        self.assertEqual((gpu["label"], gpu["file"], gpu["study"]), ("Large 341", "large-original-341.npz", "round-7"))
        self.assertEqual((gpu["ticks"], gpu["steps"], gpu["sampling"]), (4, 250, "radius-square"))
        self.assertEqual(gpu["rewardHistory"], "last16-check2")
        self.assertEqual(gpu["bodies"], gpu_file_confirm.BODIES)
        self.assertEqual(gpu["frozen"], ["adaptive", "candidate"])
        for key, model in models.items():
            self.assertEqual("gpu" in model["frozen"], key in gpu["frozen"] or model.get("research", False))
            self.assertNotIn("gpu", model["slow"])
        for primary, other, method in (
            ("gpu", "adaptive", "slow"),
            ("candidate", "gpu", "slow"),
            ("gpu", "selected", "frozen"),
            ("gpu", "neutral", "frozen"),
        ):
            with self.assertRaises(ValueError):
                Experiment(model=primary, reference=other, method=method)

    def test_real_decisions_motion_gains_and_feedback_on_all_eleven_bodies(self):
        net = gpu_files.load(gpu_file_confirm.selected()["gpu"], ATTENTION)
        for i, name in enumerate(gpu_file_confirm.BODIES):
            seed, delay = 94970 + i, 40 * (i % 2)
            self.assertNotIn(seed, gpu_file_confirm.SEEDS)
            with self.subTest(body=name, delay=delay):
                reference = "candidate" if delay else "adaptive"
                live = Experiment(model="gpu", body=name, seed=seed, reference=reference, delay=delay)
                self.assertEqual(live.start()["parameters"], 277818)
                json.dumps(live.start(), allow_nan=False)
                body = motion_check.body(name, seed)
                if delay:
                    body = Delay(body, 2)
                agent = ContextAgent(net, "frozen", seed)
                before = np.append(body.observation, 0.0)
                agent.connect(len(before), body.motors)
                menus = command_interval.proposals(seed, body.motors, 4, "budget")
                # Exercise a cold start, both menu sizes and a full 16+2 history.
                for proposals in islice(menus, 20):
                    options = control_selection.transform(proposals, "radius-square")
                    net.gains = []
                    action = agent.choose(before, options, horizon=2, reward=True)
                    reward = body.step(action, ticks=4)
                    after = np.append(body.observation, reward)
                    agent.observe(action, after - before, before=before)
                    before = after
                    frame = live.step()
                    json.dumps(frame, allow_nan=False)
                    result = frame["model"]
                    self.assertEqual(result["count"], len(options))
                    self.assertEqual(result["action"], action.tolist())
                    self.assertEqual(result["reward"], reward)
                    self.assertEqual(result["longFraction"], net.last_mix)
                    self.assertEqual(result["gains"], net.gains[-1].tolist())
                    self.assertEqual(len(result["poses"]), 4)
                self.assertIsNotNone(net.last_mix)
                audit = live.inspect(20)
                self.assertEqual(audit["outcomes"][result["chosen"]][0], reward)
