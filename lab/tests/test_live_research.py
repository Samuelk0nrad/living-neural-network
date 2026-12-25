"""Round 7 files must use their own memory and the usual live 80 ms planner."""

import json
import unittest
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import command_interval, control_selection, motion_check
from lab.continual.adaptation import live_files as adaptation_files
from lab.continual.attention import live_files, trust
from lab.continual.context import ContextAgent
from lab.continual.decisions import live_files as decision_files
from lab.continual.loop import live_files as loop_files
from lab.continual.proposals import live_files as proposal_files
from lab.continual.timing_check import Delay
from lab.continual.trust import live_files as trust_files
from lab.watch.experiment import ATTENTION, MODELS, Experiment, menu

PAIRS = {
    "r7-wide": "r7-wide-base",
    "r7-practice": "r7-large-attention",
    "r7-direction": "r7-attention",
    "r7-signed": "adaptive",
    "r7-small": "adaptive",
    "r7-medium": "r7-small",
    "r7-attention": "r7-small",
    "r7-large-attention": "r7-attention",
    "r7-wide-base": "r7-signed",
    "r7-sensors": "r7-signed",
    "r7-goals": "r7-signed",
    "r7-mirror": "r7-signed",
    "r7-history8": "r7-history32",
    "r7-history32": "r7-history8",
    "r7-history128": "r7-history8",
    "r7-transformer": "selected",
}


class ResearchViewerTests(unittest.TestCase):
    def test_installed_menu_and_frozen_pairing(self):
        routes = menu()
        json.dumps(routes, allow_nan=False)
        models = routes["models"]
        self.assertEqual(routes["defaultModel"], "candidate")
        self.assertEqual(models["gpu"]["frozen"], ["adaptive", "candidate"])
        start = list(models).index("gpu") + 1
        studies = [
            *loop_files.SPECS,
            *proposal_files.SPECS,
            *trust_files.SPECS,
            *adaptation_files.SPECS,
            *live_files.SPECS,
            *decision_files.SPECS,
        ]
        self.assertEqual(list(models)[start : start + len(studies)], studies)
        other_studies = (
            loop_files.SPECS.keys()
            | proposal_files.SPECS.keys()
            | trust_files.SPECS.keys()
            | adaptation_files.SPECS.keys()
            | decision_files.SPECS.keys()
        )
        self.assertEqual(set(live_files.SPECS), set(PAIRS))
        self.assertEqual(len({models[key]["group"] for key in PAIRS}), 4)
        previous = {"adaptive", "candidate", "selected"}
        for key, row in models.items():
            self.assertTrue(set(PAIRS).isdisjoint(row["slow"]))
            if key in other_studies:
                continue
            if key not in PAIRS:
                self.assertTrue({"group", "report", "parameters", "research"}.isdisjoint(row))
                self.assertEqual(set(row["frozen"]) & PAIRS.keys(), set(PAIRS) if key in previous else set())
                continue
            with self.subTest(key=key):
                spec = live_files.SPECS[key]
                self.assertIs(row["research"], True)
                self.assertTrue(row["group"].startswith("Round 7 · "))
                for field in ("file", "group", "report", "parameters", "label"):
                    self.assertEqual(row[field], spec[field])
                self.assertTrue((ATTENTION / row["report"]).is_file())
                self.assertEqual(MODELS[key].path, ATTENTION / spec["file"])
                self.assertEqual(row["bodies"], motion_check.BODIES)
                self.assertEqual((row["ticks"], row["steps"], row["sampling"]), (4, 250, "radius-square"))
                self.assertEqual(row["slow"], [])
                self.assertEqual(row["frozen"][0], PAIRS[key])
                self.assertCountEqual(row["frozen"], (set(PAIRS) - {key}) | previous | {"gpu"} | other_studies)
                with self.assertRaises(ValueError):
                    Experiment(model=key, reference=PAIRS[key], method="slow")
                with self.assertRaises(ValueError):
                    Experiment(model="candidate", reference=key, method="slow")

    def test_missing_control_and_transformer_dependencies(self):
        original = Path.is_file
        missing = {MODELS["r7-wide-base"].path.resolve()}
        with patch.object(Path, "is_file", lambda p: p.resolve() not in missing and original(p)):
            models = menu()["models"]
            self.assertNotIn("r7-wide-base", models)
            self.assertEqual(models["r7-wide"]["frozen"][0], "adaptive")
            with self.assertRaisesRegex(ValueError, "installed"):
                Experiment(model="r7-wide", reference="r7-wide-base")
            for key in ("r7-transformer", "adaptive"):
                hidden = MODELS[key].path.resolve()
                missing.add(hidden)
                available = menu()["models"]
                self.assertNotIn("r7-transformer", available)
                for entry in available.values():
                    self.assertNotIn("r7-transformer", entry["frozen"])
                missing.remove(hidden)
            self.assertIn("r7-transformer", menu()["models"])
        with patch.object(Path, "is_file", lambda p: p == MODELS["r7-wide"].path):
            self.assertEqual(menu()["models"], {})

    def test_live_forecasts_match_direct_inference_through_full_history(self):
        histories = {"r7-history8": 8, "r7-history32": 32, "r7-history128": 128}
        for i, (key, reference) in enumerate(PAIRS.items()):
            seed = 94940 + i
            with self.subTest(key=key):
                with patch.object(Path, "read_text", side_effect=AssertionError("Archive read")):
                    live = Experiment(model=key, reference=reference, seed=seed, body="rover", delay=40)
                self.assertEqual(live.start()["parameters"], live_files.SPECS[key]["parameters"])
                net = live_files.load(key, ATTENTION)
                self.assertTrue(all(not w.flags.writeable for w in net.weights))
                self.assertEqual(net.history, histories.get(key, 8))
                self.assertEqual(net.reward_window, 8 if key in histories else 18)
                if key == "r7-transformer":
                    self.assertIsInstance(net, trust.WeightedProbe)
                    self.assertEqual(net.mode_name, "attention")
                body = Delay(motion_check.body("rover", seed), 2)
                agent = ContextAgent(net, "frozen", seed)
                before = np.append(body.observation, 0.0)
                agent.connect(len(before), body.motors)
                proposals = command_interval.proposals(seed, body.motors, 4, "budget")
                # Exercise a full motion window and its rollover, or both
                # reward histories for the adaptive and transformer files.
                for raw in islice(proposals, max(net.history, net.reward_window) + 2):
                    choices = control_selection.transform(raw, "radius-square")
                    forecast = agent.forecasts(before, choices, horizon=2)
                    scores = forecast.sum(axis=1)
                    action = choices[scores.argmax()]
                    reward = body.step(action, ticks=4)
                    after = np.append(body.observation, reward)
                    agent.observe(action, after - before, before=before)
                    before = after
                    frame = live.step()
                    json.dumps(frame, allow_nan=False)
                    row = frame["model"]
                    self.assertEqual(row["scores"], scores.tolist())
                    self.assertEqual(row["action"], action.tolist())
                    self.assertEqual(row["reward"], reward)
                    self.assertEqual(len(row["poses"]), 4)
                    self.assertEqual(len(row["gains"]), len(body.observation))
                    if live_files.SPECS[key]["adaptive"]:
                        self.assertEqual(row["longFraction"], net.last_mix)
                    else:
                        self.assertNotIn("longFraction", row)
                np.testing.assert_array_equal(live.primary.agent.past, agent.past)
                np.testing.assert_array_equal(live.primary.agent.memory, agent.memory)
