"""The inspection uses the exact frozen prediction and simulator data of the live viewer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.attention.live_check import trials
from lab.continual.decisions import example, live_files, study
from lab.watch.experiment import DECISIONS, MODELS, Experiment, menu


class ViewerTests(TestCase):
    def test_six_matched_files_and_three_phase_checkpoints(self):
        live_files.check()
        demos = live_files.SPECS
        self.assertEqual(
            list(live_files.RECIPES),
            ["r8-" + key for key in ("pairs", "soft", "regret", "effects", "zero", "original")],
        )
        self.assertEqual(DECISIONS, study.FOLDER)
        self.assertEqual(live_files.INIT, 341)
        self.assertEqual(len(set(live_files.HASHES.values())), 6)
        self.assertEqual(len({s["parameters"] for s in demos.values()}), 1)
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        self.assertEqual({plan["model"] for plan in trials(DECISIONS, demos, "r8-")}, set(demos))
        phases = {"r8-physics": "r8-world", "r8-world": "r8-physics", "r8-restart": "r8-physics"}
        self.assertEqual(live_files.PHASES.keys(), phases.keys())
        self.assertEqual(live_files.STAGE_INIT, 800)
        for key, spec in demos.items():
            ref = phases.get(key, "r8-original" if key == "r8-zero" else "r8-zero")
            with self.subTest(key=key):
                row = options["models"][key]
                self.assertEqual(
                    (row["study"], row["report"]), ("round-8", "stages.md" if key in phases else "live.md")
                )
                self.assertEqual(
                    (row["research"], row["ticks"], row["steps"], row["sampling"]), (True, 4, 250, "radius-square")
                )
                self.assertEqual(row["bodies"], motion_check.BODIES)
                self.assertEqual(row["slow"], [])
                self.assertEqual(row["frozen"][0], ref)
                self.assertTrue(set(demos) - {key} <= set(row["frozen"]))
                self.assertNotIn(key, row["frozen"])
                self.assertEqual(MODELS[key].path, DECISIONS / spec["file"])
                self.assertTrue(all(key not in model["slow"] for model in options["models"].values()))
                with self.assertRaises(ValueError):
                    Experiment(model=key, reference=ref, method="slow")
                with patch.object(Path, "read_text", side_effect=AssertionError("Viewer used a study archive")):
                    net = live_files.load(key)
                    self.assertTrue(all(not w.flags.writeable for w in net.weights))
                    trial = Experiment(model=key, reference=ref, body="rover", delay=40, seed=104747)
                    self.assertEqual(trial.start()["parameters"], row["parameters"])
                    for _ in range(20):
                        result = trial.step()
                    self.assertEqual(result["model"]["count"], 21)
                    self.assertEqual(result["reference"]["count"], 21)
                    outcome = trial.inspect(20)
                    self.assertEqual(outcome["outcomes"][result["model"]["chosen"]][0], result["model"]["reward"])
                    json.dumps(outcome, allow_nan=False)

    def test_missing_and_changed_weights_are_never_silently_substituted(self):
        original = Path.is_file
        with patch.object(Path, "is_file", lambda p: p != MODELS["r8-zero"].path and original(p)):
            visible = menu()["models"]
            self.assertNotIn("r8-zero", visible)
            self.assertNotIn("r8-zero", visible["r8-pairs"]["frozen"])
            with self.assertRaisesRegex(ValueError, "installed"):
                Experiment(model="r8-pairs", reference="r8-zero")
        with TemporaryDirectory() as d:
            folder = Path(d)
            swapped = folder / live_files.SPECS["r8-pairs"]["file"]
            swapped.parent.mkdir()
            swapped.write_bytes(MODELS["r8-zero"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different weights"):
                live_files.load("r8-pairs", folder)

    def test_one_shared_decision_matches_all_real_viewer_branches(self):
        data = example.current()
        self.assertEqual((data["step"], data["seed"], data["body"], data["init"]), (32, 44004, "rover", 341))
        for delay, field in ((0, "trials"), (40, "delayed")):
            sample = data[field]
            live = Experiment(
                model=data["driver"], reference="r8-zero", body=data["body"], seed=data["seed"], delay=delay
            )
            for _ in range(data["step"]):
                frame = live.step()
            results = live.inspect(data["step"])
            self.assertEqual(results["proposals"], sample["actions"])
            self.assertEqual(results["outcomes"], sample["rewards"])
            self.assertEqual(len(sample["actions"]), 21)
            self.assertEqual(sample["best"], int(np.mean(sample["rewards"], axis=1).argmax()))
            self.assertEqual(sample["observers"].keys(), live_files.RECIPES.keys())
            for key, observer in sample["observers"].items():
                scores = np.asarray(observer["rewards"]).sum(1)
                self.assertEqual(int(scores.argmax()), observer["chosen"])
                self.assertEqual(np.shape(observer["movement"]), np.shape(sample["movement"]))
                if key == data["driver"]:
                    np.testing.assert_array_equal(frame["model"]["scores"], scores)
                    self.assertEqual(frame["model"]["chosen"], observer["chosen"])
            self.assertEqual(live.number, data["step"])
            json.dumps(sample, allow_nan=False)
