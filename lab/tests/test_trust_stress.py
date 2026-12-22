"""Causality, matched controls, metric horizons and cache integrity for cable stress visits."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.adaptation import deployment, model
from lab.continual.attention import scale
from lab.continual.trust import scenes, scoring, stress


def fixture(layout):
    """Uninformative observations, with the real smoke schedule and no measured differences."""
    digest, names, delays, events = stress._schedule(1000, layout, True)
    n = len(events)
    data = {
        "kind": np.array([scenes.NAMES.index(k) for k in names]),
        "delay": delays.copy(),
        "event": events.copy(),
        "signal": np.full(n, stress.STEPS),
        "evidence": np.full(n, stress.STEPS),
        "layout": np.full(n, layout),
    }
    for k in stress.TRACKS:
        data[k] = np.zeros((n, stress.STEPS), dtype=int if k.endswith("action") else float)
    return data, digest


def no_signal():
    a, b = [fixture(i)[0] for i in range(2)]
    return {k: np.concatenate((a[k], b[k])) for k in a}


class StressTest(unittest.TestCase):
    def test_matched_world_copies_before_any_observable_difference(self):
        for layout, (sensors, motors) in enumerate(scenes.STRESS):
            scene, rng = stress.paired(1000, layout, smoke=True)
            n = stress.SMOKE_COUNT
            self.assertEqual((scene.body.sensors, scene.body.motors), (sensors, motors))
            self.assertEqual(scene.body.family, "cable")
            self.assertTrue(np.all(scene.event[n:] > stress.STEPS))
            self.assertTrue(np.isin(scene.body._delay, (1, 3)).all())
            expected = np.arange(n)
            pair = expected[np.isin(scene.kind[:n], stress.TWINS)]
            for t in range(48):
                options = scenes.proposals(rng, n, motors, t)
                self.assertEqual(options.shape[1], 19 + 2 * (t % 2))
                np.testing.assert_array_equal(options[::2], options[1::2])
                obs, report, true = scene.step(np.tile(options[:, 1], (2, 1)))
                same = expected[t < scene.event[:n]]
                stress._witness(same, same + n, obs, report, true)
                i = pair[t <= scene.event[pair]]
                stress._witness(i, i + 1, obs, report)
                np.testing.assert_array_equal(report[n:], true[n:])
                outlier = (scene.kind[:n] == "outlier") & (t == scene.event[:n])
                self.assertTrue(np.all(true[:n][outlier] != report[:n][outlier]))
            # With the same actions, false feedback cannot change the physical reward.
            unaffected = np.isin(scene.kind[:n], ("noise", "outlier", "sensor-blip", "sensor-shift"))
            np.testing.assert_array_equal(true[:n][unaffected], true[n:][unaffected])

    def test_early_starts_after_evidence_cost_uses_true_outcomes(self):
        data = no_signal()
        i = np.flatnonzero(data["kind"] == stress.NAMES.index("reversal"))[0]
        data = {k: v[i : i + 1] for k, v in data.items()}
        e = data["event"][0]
        data["signal"][0] = e + 1
        data["evidence"][0] = e + 3
        data["true"][0, e + 1] = -1
        data["true"][0, e + 3 : e + 11] = -0.5
        data["true"][0, e + 32 : e + 64] = 0.75
        data["clean"][0, e + 32 : e + 64] = 0.25
        data["action"][0, e + 1 : e + 3] = 2
        row = stress.summarize(data, kind="reversal")
        self.assertEqual(row["informative"], 1)
        self.assertEqual(row["early_n"], 1)
        self.assertEqual(row["early"], -0.5)
        self.assertEqual(row["late"], 0.75)
        self.assertEqual(row["recovery"], 1.25)
        self.assertEqual(row["recovery_clean"], 0.25)
        self.assertEqual(row["post"], (-1 - 4 + 24) / 64)
        self.assertEqual(row["post_reported"], 0)
        self.assertEqual(row["cost1"], 1)
        self.assertEqual(row["harmed1"], 1)
        self.assertEqual(row["change8"], 2 / 8)
        self.assertEqual(row["cost8"], 4 / 8)
        self.assertEqual(row["harmed8"], 1)
        # A different command can help. Record it as a reaction, not as damage.
        data["true"] *= -1
        row = stress.summarize(data)
        self.assertEqual(row["change1"], 1)
        self.assertEqual(row["harmed1"], 0)
        self.assertEqual(row["harmed8"], 0)
        self.assertEqual(row["cost8"], -4 / 8)

    def test_no_evidence_and_late_evidence_are_counted(self):
        data = no_signal()
        stress.validate(data, smoke=True)
        row = stress.summarize(data)
        self.assertEqual((row["n"], row["informative"], row["early_n"]), (32, 0, 0))
        self.assertIsNone(row["early"])
        self.assertIsNone(row["recovery"])
        coverage = stress.coverage(data)
        self.assertEqual(coverage["twins"], 6)
        self.assertEqual(coverage["uninformative_twins"], 6)
        self.assertEqual(coverage["twin_checks"], 6 * stress.STEPS)
        self.assertEqual(coverage["proposals"], 32 * 128 * 20)
        data["evidence"][0] = data["event"][0] + 25
        row = stress.summarize(data)
        self.assertEqual((row["informative"], row["early_n"]), (1, 0))
        with self.assertRaises(ValueError):
            stress.summarize(data, delay=40)

    def test_rejects_leaks_false_reports_and_padded_actions(self):
        with self.assertRaises(ValueError):
            stress._witness([0], [1], np.ones(2), np.arange(2))
        d = no_signal()
        i = np.flatnonzero(d["kind"] == stress.NAMES.index("outlier"))[0]
        e = d["event"][i]
        for key, t, value in (
            ("action", 0, 19),
            ("reported", e + 3, 0.1),
            ("true", 0, -0.1),
            ("action", e, 3),
            ("action", e + 1, 4),
        ):
            data = no_signal()
            data["signal"][i : i + 2] = e + 1
            data["evidence"][i : i + 2] = e + 2
            data[key][i, t] = value
            with self.assertRaises(ValueError):
                stress.validate(data, smoke=True)

    def test_resume_verifies_record_summary_and_draws_without_torch(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(stress, "FOLDER", Path(folder)),
            patch.object(stress, "_controller", return_value=(None, None, "base", "key")),
            patch.object(stress, "rollout", side_effect=[fixture(0), fixture(1)]) as run,
        ):
            kwargs = {"device": "cpu", "smoke": True}
            meta = stress.run(1000, "original", **kwargs)
            self.assertEqual(stress.run(1000, "original", **kwargs, resume=True), meta)
            self.assertEqual(run.call_count, 2)
            file = stress.path(1000, "original", **kwargs)
            self.assertNotEqual(file, stress.path(1000, "original"))
            self.assertNotEqual(stress.STREAM, stress.SMOKE_STREAM)
            for k, value in (
                ("draws", ["a", "b"]),
                ("sha256", "0"),
                ("coverage", {}),
                ("summary", {}),
                ("settings", {}),
            ):
                file.with_suffix(".json").write_text(json.dumps({**meta, k: value}))
                with self.assertRaises(ValueError):
                    stress.run(1000, "original", **kwargs, resume=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment")
    def test_vectorized_controller_replays_in_an_independent_numpy_agent(self):
        import torch

        torch.set_num_threads(1)
        net = deployment.configure(scale.model(83, model.BASE), "original")
        rule = scoring.Rule("original", {})
        data, _ = stress.rollout(net, rule, 1000, 0, device="cpu", smoke=True)
        scene, rng = stress.paired(1000, 0, smoke=True)
        i = np.flatnonzero(scene.kind == "outlier")[0]
        world = scene.fork(np.array([i]))
        before = np.append(world.body.observation[0], 0)
        agent = scoring.Agent(net, rule, 91)
        agent.connect(len(before), world.body.motors)
        for t in range(stress.STEPS):
            options = scenes.proposals(rng, stress.SMOKE_COUNT, world.body.motors, t)[i]
            command = agent.choose(before, options, horizon=2)
            np.testing.assert_array_equal(command, options[data["action"][i, t]])
            obs, report, true = world.step(command[None])
            self.assertAlmostEqual(true[0], data["true"][i, t], places=13)
            self.assertAlmostEqual(report[0], data["reported"][i, t], places=13)
            after = np.append(obs[0], report[0])
            agent.observe(command, after - before, before=before)
            before = after
