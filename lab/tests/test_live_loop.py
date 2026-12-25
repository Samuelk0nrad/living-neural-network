"""Exercise the actual 3D socket driver with the new NumPy-only networks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import drive, streaming, verify_live
from lab.continual.loop import live_files as files
from lab.watch.experiment import LOOP, MODELS, Experiment, menu


class LiveLoop(TestCase):
    def test_metered_presets_share_weights_and_match_their_private_update_limits(self):
        on, off = "r12-private", "r12-skip"
        self.assertEqual(MODELS[on].path, MODELS[off].path)
        net = files.load(on, LOOP)
        for body, delay in (("cartpole", 0), ("arm", 40)):
            seed = 720000
            run = Experiment(model=on, reference=off, body=body, seed=seed, delay=delay)
            run.start()
            frames = [run.step() for _ in range(250)]
            self.assertEqual(frames[0]["model"]["firstAction"], frames[0]["reference"]["firstAction"])
            for role, key, cap in (("model", on, 2), ("reference", off, 0)):
                rows = [f[role] for f in frames]
                self.assertTrue(all(f["privateLimit"] == cap for f in rows))
                self.assertEqual(any(f["calls"] > 2 for f in rows), bool(cap))
                verify_live.check_private((net, body, [seed], delay), files.SPECS[key], rows)

    def test_private_writes_charge_work_without_changing_the_previous_command(self):
        key = "r12-joint"
        seed = 732673
        net = files.load(key, LOOP)
        for delay in (0, 40):
            first = []
            for cap in (0, 2):
                with patch.dict(files.SPECS[key], private=cap):
                    run = Experiment(model=key, reference="r12-stream", body="arm", seed=seed, delay=delay)
                    run.start()
                    frames = [run.step()["model"] for _ in range(80)]
                    self.assertTrue(
                        all(f["privateLimit"] == cap and "prediction" not in f and "winChance" not in f for f in frames)
                    )
                    values = verify_live.check_private((net, "arm", [seed], delay), files.SPECS[key], frames)
                    self.assertAlmostEqual(values[0, 0], frames[-1]["mean"])
                    self.assertEqual(any(f["calls"] > 2 for f in frames), bool(cap))
                    first.append(frames[0]["firstAction"])
            self.assertEqual(*first)

    def test_fixed_files_and_no_external_choices(self):
        models = menu()["models"]
        self.assertEqual(menu()["defaultModel"], "candidate")
        self.assertTrue((LOOP / "live.md").is_file())
        for key, spec in files.SPECS.items():
            row = models[key]
            self.assertEqual(row["calibration"], "none")
            self.assertEqual(
                (row["kind"], row["sampling"], row["slow"], row["parameters"]),
                ("loop", "continuous", [], spec["parameters"]),
            )
            self.assertEqual(row["frozen"][0], spec["reference"])
            self.assertEqual(row["bodies"], motion_check.BODIES)
            self.assertEqual(MODELS[key].path, LOOP / spec["file"])
            with self.assertRaises(ValueError):
                Experiment(model=key, method="slow", reference=spec["reference"])
            with TemporaryDirectory() as temp:
                dst = Path(temp) / spec["file"]
                dst.parent.mkdir(parents=True)
                dst.write_bytes(MODELS[key].path.read_bytes() + b"changed")
                with self.assertRaisesRegex(ValueError, "Different Round 12"):
                    files.load(key, Path(temp))
        run = Experiment(model="r12-full", reference="r12-stream", body="tracker")
        self.assertTrue(all(x is None for x in run.draws + run.ref_draws))
        frame = run.step()
        for row in (frame["model"], frame["reference"]):
            self.assertTrue(row["direct"])
            self.assertIsNone(row["chosen"])
            self.assertEqual(row["count"], 0)
            self.assertNotIn("scores", row)
            self.assertEqual(len(row["poses"]), 4)
        with self.assertRaisesRegex(ValueError, "continuous actions"):
            run.inspect(1)

    def test_live_and_independent_native_clocks_agree(self):
        for key, b, d in (
            ("r12-stream", "polar", 0),
            ("r12-full", "cartpole", 40),
            ("r12-single", "tracker", 40),
            ("r12-base", "arm", 0),
            ("r12-physics", "tracker", 0),
            ("r12-joint", "cartpole", 0),
            ("r12-budget", "polar", 40),
            ("r12-practiced", "rover", 0),
            ("r12-value", "arm", 40),
            ("r12-parent", "polar", 0),
            ("r12-visible", "tracker", 40),
            ("r12-fixed", "rover", 0),
            ("r12-changing", "cartpole", 0),
            ("r12-mixed", "arm", 40),
        ):
            spec = files.SPECS[key]
            seed = (
                460000
                if spec["seed"] == 201260
                else 450000
                if key == "r12-value"
                else 420000
                if spec["case"].startswith("post-")
                else 410000
                if key == "r12-physics"
                else 400000
            )
            other = "r12-full" if key == "r12-stream" else "r12-stream"
            run = Experiment(model=key, reference=other, body=b, seed=seed, delay=d)
            start = run.start()
            self.assertEqual(start["parameters"], 101640)
            with patch("lab.continual.command_interval.proposals", side_effect=AssertionError("menu leaked")):
                frames = [run.step()["model"] for _ in range(250)]
            net = files.load(key, LOOP)
            if spec["online"]:
                schedule = np.full((250, 1), 2) if spec["full"] else None
                scores, calls = streaming.rollout(net, b, [seed], d, schedule=schedule)
                np.testing.assert_array_equal([r["calls"] for r in frames], calls[:, 0])
                for row in frames:
                    self.assertTrue(0 <= row["winChance"] <= 1 and 0 <= row["requestChance"] <= 1)
                    if row["calls"] == 1:
                        self.assertEqual(row["firstAction"], row["action"])
            else:
                scores = drive.group(net, b, [seed], d)
                self.assertTrue(all(row["calls"] == 1 and "prediction" not in row for row in frames))
            last = frames[-1]
            np.testing.assert_allclose(
                [last[k] for k in ("mean", "early", "late", "crashes")], scores[0, :4], atol=1e-12
            )
            self.assertEqual(json.loads(json.dumps(last, allow_nan=False)), last)
            history = run.primary.agent.agent.h.copy()
            run.step()
            self.assertGreater(float(abs(run.primary.agent.agent.h - history).mean()), 0.0)
            self.assertEqual(run.primary.agent.agent.h.shape, history.shape)
            self.assertEqual(len(run.primary.scores), 1)

    def test_scaled_action_controllers_use_the_registered_full_rate_trajectory(self):
        from lab.continual.loop import consequence

        for key in ("r12-changes-short", "r12-changes-long", "r12-action-long"):
            spec = files.SPECS[key]
            case = spec["consequence"]
            net = consequence.model(consequence.SERIES["scaled"], case, 1240)
            for a, b in zip(net.arrays, files.load(key, LOOP).arrays, strict=True):
                np.testing.assert_array_equal(a, b)
            run = Experiment(model=key, reference=spec["reference"], body="arm", seed=570000, delay=40)
            run.start()
            frames = [run.step()["model"] for _ in range(250)]
            expected, _ = streaming.rollout(net, "arm", [570000], 40, schedule=np.full((250, 1), 2))
            self.assertAlmostEqual(frames[-1]["mean"], expected[0, 0], places=12)
            for row in frames:
                self.assertEqual(row["calls"], 2)
                self.assertNotIn("prediction", row)
                self.assertNotIn("winChance", row)
                difference = np.abs(np.subtract(row["action"], row["firstAction"])).mean()
                self.assertAlmostEqual(row["commandChange"], difference, delta=2e-7)

    def test_pilots_send_real_commands_and_report_each_window(self):
        examples = list(verify_live.presets())
        self.assertEqual({row["model"] for row in examples}, files.SPECS.keys())
        self.assertEqual(len(examples), len({tuple(sorted(row.items())) for row in examples}))
        self.assertIn(
            ("r12-long-changing", "raw_drone", 1260000), [(v["model"], v["body"], v["seed"]) for v in examples]
        )
        for row in examples:
            key = row["model"]
            spec = files.SPECS[key]
            if spec["seed"] != 1200:
                continue
            run = Experiment(**row)
            self.assertEqual(run.start()["parameters"], spec["parameters"])
            frames = [run.step()["model"] for _ in range(24)]
            self.assertTrue(all(f["direct"] and len(f["poses"]) == 4 and f["chosen"] is None for f in frames))
            if spec["paths"]:
                args = files.load(key, LOOP), row["body"], [row["seed"]], row["delay"]
                scores = verify_live.check_paths(args, spec, frames)
                self.assertAlmostEqual(frames[-1]["mean"], scores[0, 0])
                self.assertTrue(all("requestChance" not in f and f["calls"] >= 2 for f in frames))
                self.assertEqual(any(f["calls"] > 2 for f in frames), spec["extra"] > 0)
            else:
                self.assertTrue(all("requestChance" in f and "pathBefore" not in f for f in frames))

    def test_signed_commands_survive_the_unannounced_three_tick_queue(self):
        for onset in (0, 10):
            seed = 400005
            run = Experiment(model="r12-full", reference="r12-stream", body="rover", seed=seed, delay=60, onset=onset)
            check = motion_check.body("rover", seed)
            queue = [np.zeros(check.motors)] * 3
            for t in range(135):
                reverse = 120 <= t < 129
                row = run.step(reverse)["model"]
                rewards = []
                for name in ("firstAction", "action"):
                    sent = np.array(row[name], np.float32) * (-1 if reverse else 1)
                    for _ in range(2):
                        queue.append(sent)
                        u = queue.pop(0)
                        rewards.append(check.step(sent if t * 4 < onset * 50 else u, ticks=1))
                self.assertAlmostEqual(row["firstReward"], sum(rewards[:2]) * 0.5)
                self.assertAlmostEqual(row["reward"], sum(rewards) * 0.25)
                np.testing.assert_allclose(run.primary.body.observation, check.observation, atol=1e-12)
                np.testing.assert_allclose(run.primary.agent.agent.u[0], row["action"])
            self.assertEqual(run.primary.body.crashes, check.crashes)
