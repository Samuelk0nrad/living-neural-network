"""The inspection files use the exact controller and history settings of the paired study."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.adaptation import (
    dashboard,
    evaluate,
    live_files,
    model,
    study,
    validate,
)
from lab.continual.attention.live_check import trials
from lab.watch.experiment import ADAPTATION, MODELS, Experiment, menu


class ViewerTests(TestCase):
    def test_scheduled_fits_are_read_only(self):
        self.assertEqual(ADAPTATION, study.FOLDER)
        self.assertEqual(live_files.INIT, 900)
        plans = {p["model"]: p for p in trials(ADAPTATION, live_files.SPECS, "r9-")}
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        self.assertEqual(len(plans), 19)
        self.assertEqual(plans.keys(), live_files.SPECS.keys())
        for key, plan in plans.items():
            settings = options["models"][key]
            spec = live_files.SPECS[key]
            p = evaluate.Protocol(spec["cohort"], "original")
            self.assertEqual(spec["init"], p.INITS[0])
            self.assertEqual(spec["cohort"], live_files.SPECS[plan["reference"]]["cohort"])
            recipe = model.RECIPES[spec["case"]]
            self.assertEqual(settings["parameters"], recipe.parameters)
            self.assertEqual(settings["frozen"][0], plan["reference"])
            self.assertEqual(settings["slow"], [])
            self.assertEqual((settings["ticks"], settings["steps"], settings["sampling"]), (4, 250, "radius-square"))
            self.assertEqual((settings["study"], settings["report"]), ("round-9", "live.md"))
            self.assertEqual(plan["seed"], p.seeds(spec["init"]).start)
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

    def test_install_checks_the_whole_set_before_copying_its_first_network(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            target = Path(tmp) / "target"
            specs = live_files.specs("replication")
            for key, spec in specs.items():
                source = model.path(cache, spec["case"], spec["init"])
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(MODELS[key].path.read_bytes())
            corrupt = model.path(cache, "fit-cross", 980)
            corrupt.write_bytes(MODELS["r9-980-fit-local"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different source"):
                live_files.install(cache, target, cohort="replication")
            self.assertFalse(target.exists())
            corrupt.write_bytes(MODELS["r9-980-fit-cross"].path.read_bytes())
            live_files.install(cache, target, cohort="replication")
            for key in specs:
                live_files.load(key, target)

    def test_renaming_wires_and_reordering_commands_preserves_frozen_choices(self):
        for key in live_files.SPECS:
            net = live_files.load(key)
            for sensors, motors in ((1, 1), (8, 2), (38, 4)):
                with self.subTest(key=key, sensors=sensors):
                    error, changed = validate.renamed_predictions(net, live_files.INIT, sensors, motors)
                    self.assertLess(error, 1e-8)
                    self.assertEqual(changed, 0)

        # A score biased toward one wire should be caught even if all dimensions still match.
        with (
            patch.object(net, "score", side_effect=lambda values, _: values[:, 0]),
            self.assertRaisesRegex(ValueError, "Renaming"),
        ):
            validate.renamed_predictions(net, live_files.INIT, 8, 2)

    def test_examples_replay_all_21_command_forks_and_each_real_outcome(self):
        samples = dashboard.examples()
        self.assertEqual(len(samples), 16)
        for body in ("rover", "tracker", "arm", "tanks"):
            name = "replication" if body in ("arm", "tanks") else "adaptation"
            p = evaluate.Protocol(name, "original")
            init = p.INITS[0]
            seed = p.seeds(init).start
            driver = live_files.key_for(name, "original")
            group, role, _ = dashboard.EXAMPLES[name]
            reference = live_files.key_for(name, role)
            for delay, field in ((0, "trials"), (40, "delayed")):
                live = Experiment(model=driver, reference=reference, body=body, seed=seed, delay=delay)
                for step in (32, 64, 128, 224):
                    data = samples[f"{body}-{step}"]
                    self.assertEqual((data["body"], data["step"], data["init"], data["seed"]), (body, step, init, seed))
                    self.assertEqual((data["driver"], data["selected"], data["group"]), (driver, reference, group))
                    while live.number < step:
                        actual = live.step()
                    measured = live.inspect(step)
                    self.assertEqual(live.number, step)
                    sample = data[field]
                    self.assertEqual(measured["proposals"], sample["actions"])
                    self.assertEqual(measured["outcomes"], sample["rewards"])
                    self.assertEqual(int(np.mean(sample["rewards"], axis=1).argmax()), sample["best"])
                    self.assertEqual(sample["observers"].keys(), live_files.specs(name).keys())
                    for key, obs in sample["observers"].items():
                        predictions = np.array(obs["rewards"])
                        self.assertEqual(predictions.shape, (21, 2))
                        self.assertEqual(obs["chosen"], int(predictions.sum(1).argmax()))
                        info = obs["adaptation"]
                        self.assertTrue(all(0 <= v <= 1 for v in (info["long"], *info["factors"])))
                        self.assertEqual(np.shape(info["prior"]), predictions.shape)
                        self.assertTrue(np.all(np.isfinite(info["prior"])))
                        if key == data["driver"]:
                            np.testing.assert_array_equal(actual["model"]["scores"], predictions.sum(1))
                            self.assertEqual(actual["model"]["chosen"], obs["chosen"])
