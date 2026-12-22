"""The inspection files use the exact controller and history settings of the paired study."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lab.continual.adaptation import evaluate, live_files, model, study
from lab.continual.attention.live_check import trials
from lab.watch.experiment import ADAPTATION, MODELS, Experiment, menu


class ViewerTests(TestCase):
    def test_scheduled_fits_are_read_only(self):
        self.assertEqual(ADAPTATION, study.FOLDER)
        self.assertEqual(live_files.INIT, 900)
        plans = {p["model"]: p for p in trials(ADAPTATION, live_files.SPECS, "r9-")}
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        self.assertEqual(set(plans), {"r9-" + k for k in model.CASES})
        for key, plan in plans.items():
            settings = options["models"][key]
            recipe = model.CASES[key.removeprefix("r9-")]
            self.assertEqual(settings["parameters"], recipe.parameters)
            self.assertEqual(settings["frozen"][0], plan["reference"])
            self.assertEqual(settings["slow"], [])
            self.assertEqual((settings["ticks"], settings["steps"], settings["sampling"]), (4, 250, "radius-square"))
            self.assertEqual((settings["study"], settings["report"]), ("round-9", "live.md"))
            self.assertEqual(plan["seed"], evaluate.PROTOCOL.seeds(900).start)
            with self.assertRaises(ValueError):
                Experiment(**plan, method="slow")
            with patch.object(Path, "read_text", side_effect=AssertionError("Viewer used a study archive")):
                net = live_files.load(key)
                self.assertEqual((net.window, net.held, net.variant, net.penalty), (16, 2, "full-slope", 0.001))
                self.assertTrue(all(not w.flags.writeable for w in net.weights))
                trial = Experiment(**plan)
                self.assertEqual(trial.start()["parameters"], recipe.parameters)
                for _ in range(20):
                    step = trial.step()
                observation = trial.inspect(20)
                self.assertEqual(observation["outcomes"][step["model"]["chosen"]][0], step["model"]["reward"])

    def test_swapped_files_rejected_even_with_matching_shapes(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / live_files.SPECS["r9-local"]["file"]
            file.parent.mkdir()
            file.write_bytes(MODELS["r9-cross"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different weights"):
                live_files.load("r9-local", Path(tmp))
