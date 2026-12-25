"""The viewer must display the commands actually proposed by the model on the screen."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.proposals import live_check, live_files, policy, spec
from lab.watch.experiment import MODELS, Experiment, menu


class LiveProposals(TestCase):
    def test_numeric_weights_in_isolation_and_unchanged_default(self):
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        self.assertEqual(len(live_files.SPECS), 8)
        for key, row in live_files.SPECS.items():
            entry = options["models"][key]
            self.assertEqual(entry["study"], "round-11")
            self.assertEqual(entry["group"], row["group"])
            self.assertEqual(entry["slow"], [])
            self.assertEqual(entry["frozen"][0], row["reference"])
            self.assertEqual(entry["parameters"], row["parameters"])
            self.assertEqual(entry["ticks"], 4)
            self.assertEqual(entry["steps"], 250)
            with self.assertRaises(ValueError):
                Experiment(model=key, method="slow", reference="r10-rank")
            with patch.object(Path, "read_text", side_effect=AssertionError("Viewer used a study archive")):
                net = live_files.load(key)
                self.assertTrue(all(not w.flags.writeable for w in net.weights.values()))
                self.assertTrue(all(not w.flags.writeable for w in net.rank.rule.weights.values()))
                self.assertTrue(all(not w.flags.writeable for w in net.rank.net.weights))

    def test_missing_and_incorrect_live_files(self):
        original = Path.is_file
        for field in ("rank_file", "base_file"):
            hidden = spec.ROOT / live_files.SPECS["r11-hybrid-utility"][field]
            with patch.object(Path, "is_file", lambda p, hidden=hidden: p != hidden and original(p)):
                options = menu()
                self.assertTrue(live_files.SPECS.keys().isdisjoint(options["models"]))
                self.assertIn("r10-rank", options["models"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            live_files.install(root)
            self.assertEqual(list(root.iterdir()), [root / "live"])
            for key, row in live_files.SPECS.items():
                live_files.load(key, root)
                self.assertEqual((root / row["file"]).read_bytes(), MODELS[key].path.read_bytes())
            path = root / live_files.SPECS["r11-direct-select"]["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(MODELS["r11-hybrid-utility"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different Round 11"):
                live_files.load("r11-direct-select", root)
            (root / live_files.RANK["file"]).write_bytes(MODELS["r10-noisy"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different Round 10"):
                live_files.load("r11-refine-slope", root)

    def test_history_inspection_uses_generated_commands_and_does_not_change_the_future(self):
        for plan in live_check.plans():
            with self.subTest(model=plan["model"]):
                key = plan["model"]
                config = live_files.SPECS[key]
                actual = Experiment(**plan)
                untouched = Experiment(**plan)
                reference = live_check.drive(plan["reference"], plan)
                driver = live_check.drive(plan["model"], plan)
                self.assertEqual(actual.start()["parameters"], config["parameters"])
                menus = []
                frames = []
                for _ in range(18):
                    frame = actual.step()
                    self.assertEqual(frame, untouched.step())
                    for side, trace in (("model", driver), ("reference", reference)):
                        cmd, r, poses, menu_ = next(trace)
                        row = frame[side]
                        self.assertEqual((row["action"], row["reward"], row["poses"]), (cmd, r, poses))
                        if side == "model":
                            menus.append(menu_.copy())
                            self.assertEqual(row["retained"], config["kept"])
                            self.assertEqual(row["proposalSource"], config["source"])
                            self.assertEqual(row["scoreKind"], "rank")
                            self.assertEqual(int(np.argmax(row["scores"])), row["chosen"])
                        elif plan["reference"] in live_files.SPECS:
                            np.testing.assert_array_equal(menu_, actual.reference.agent.last_options)
                        else:
                            np.testing.assert_array_equal(menu_, actual.draws[len(frames)][2])
                    frames.append(frame)
                for i in (0, 1, 7, 17):
                    inspection = actual.inspect(i + 1)
                    self.assertEqual(inspection["proposals"], menus[i].tolist())
                    f = frames[i]["model"]
                    self.assertEqual(f["action"], inspection["proposals"][f["chosen"]])
                    self.assertEqual(f["reward"], inspection["outcomes"][f["chosen"]][0])
                    base = actual.draws[i][2]
                    prefix = [0] if config["kept"] == 1 else policy.probe_indices(len(base))
                    np.testing.assert_array_equal(menus[i][: len(prefix)], base[prefix])
                    self.assertFalse(np.array_equal(menus[i], base))
                self.assertEqual(actual.step(True), untouched.step(True))
                self.assertEqual(actual.inspect(19)["proposals"], actual.primary.agent.last_options.tolist())
                self.assertEqual(actual.step(), untouched.step())

    def test_generated_ghost_and_round_reset_cannot_change_primary_menu(self):
        plan = {"model": "r10-rank", "body": "arm", "seed": 210000, "delay": 40}
        a = Experiment(reference="r11-solo", **plan)
        b = Experiment(reference="r11-hybrid-utility", **plan)
        for _ in range(4):
            self.assertEqual(a.step()["model"], b.step()["model"])
        self.assertEqual(a.inspect(1), b.inspect(1))
        live = Experiment(**next(iter(live_check.plans())))
        live.step()
        live.enter(1)
        self.assertEqual(live.offered, [])
        self.assertEqual(live.commands, [])
        with self.assertRaises(ValueError):
            live.inspect(1)
