import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual import demo, joint
from lab.continual.gated import RecurrentAgent
from lab.continual.lifetime import lifetime, standard_bodies
from lab.continual.results import read
from lab.continual.value import ValuePredictor


class DemoTests(unittest.TestCase):
    def test_motion_checkpoint_reproduces_recorded_choice(self):
        record = demo.trace(demo.load(), "arm", 6000)
        expected = read("decision")
        self.assertEqual(record["step"], 9)
        self.assertEqual(record["chosen"], np.argmax(np.sum(record["forecasts"], axis=1)))
        self.assertEqual(record.keys(), expected.keys())
        self.assertEqual(record["body"], expected["body"])
        for key in record.keys() - {"body"}:
            np.testing.assert_allclose(record[key], expected[key], rtol=0, atol=1e-12)

    def test_recurrent_life_matches_original_measurement(self):
        model = demo.load(demo.RECURRENT, recurrent=True)
        measured = lifetime(RecurrentAgent(model, "slow", 3000), 3000, standard_bodies(3000))
        original = next(
            t for t in read("switch-returns")["runs"][0]["lives"] if t["seed"] == 3000 and t["method"] == "slow"
        )
        for actual, expected in zip(measured, original["visits"], strict=True):
            for k, v in expected.items():
                if v is None:
                    self.assertIsNone(actual[k])
                else:
                    self.assertAlmostEqual(actual[k], v, places=10)

    def test_wire_model_observes_the_same_arm_and_stores_a_real_change(self):
        fixed = read("decision")
        trace = read("wire-decision")
        for key in ("seed", "step", "readings", "previous", "proposals"):
            self.assertEqual(fixed[key], trace[key])
        net = demo.load(wire=True)
        actual = demo.trace(net, "arm", 6000)
        for key in actual.keys() - {"body"}:
            np.testing.assert_allclose(actual[key], trace[key], rtol=0, atol=1e-12)
        self.assertEqual(np.shape(trace["state"]), (10, 8))
        self.assertFalse(np.array_equal(trace["state"], trace["next_state"]))
        self.assertEqual(trace["chosen"], np.argmax(np.sum(trace["forecasts"], axis=1)))
        with self.assertRaises(ValueError):
            demo.load(demo.JOINT)
        with self.assertRaises(ValueError):
            demo.load(wire=True, recurrent=True)

    def test_joint_lifetime_replays_the_first_recorded_lab_route(self):
        original = next(
            life
            for run in read("joint")["runs"]
            if run["learned"] and run["switched"] and run["init"] == 70
            for life in run["lives"]
            if life["seed"] == 14000 and life["method"] == "slow"
        )
        replay = joint.evaluate(demo.load(wire=True), "slow", "lab", 14000)
        self.assertEqual(len(replay["visits"]), 6)
        for actual, expected in zip(replay["visits"], original["visits"], strict=True):
            for key, value in expected.items():
                if value is None:
                    self.assertIsNone(actual[key])
                else:
                    self.assertAlmostEqual(actual[key], value, places=10)

    def test_timeline_contains_only_the_actual_lifetime_before_learning_each_outcome(self):
        stored = read("wire-life")
        trace = demo.record_lifetime(demo.load(wire=True), 14000)
        self.assertEqual(stored["step_ms"], 100)
        self.assertEqual([v["sensors"] for v in stored["visits"]], [8, 8, 8, 4, 8, 8])
        self.assertEqual([v["updates"] for v in stored["visits"]], list(range(0, 1200, 200)))
        self.assertEqual(
            [v["summary"] for v in stored["visits"]],
            next(
                life["visits"]
                for run in read("joint")["runs"]
                if run["learned"] and run["switched"]
                for life in run["lives"]
                if life["method"] == "slow" and life["seed"] == 14000
            ),
        )
        for i, (actual, expected) in enumerate(zip(trace["visits"], stored["visits"], strict=True)):
            self.assertEqual(expected["name"], actual["name"])
            for key in ("commands", "rewards", "predictions", "exploration", "crash_count"):
                self.assertEqual(len(expected[key]), 200)
                np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-10)
            self.assertEqual(expected["crash_count"][-1], expected["summary"]["crashes"])
            self.assertTrue(np.all(np.diff(expected["crash_count"]) >= 0))
            self.assertAlmostEqual(np.mean(expected["rewards"]), expected["summary"]["mean"])
            draws = demo.schedule(14000, i, 2, 200, grid=False)
            self.assertEqual([bool(t[0]) for t in draws], expected["exploration"])
            for k, (explore, random, proposals) in enumerate(draws):
                if explore:
                    np.testing.assert_array_equal(expected["commands"][k], random)
                else:
                    self.assertTrue(any(np.array_equal(a, expected["commands"][k]) for a in proposals))
        # An action queried before any command or reward has entered the state.
        first = stored["visits"][0]
        arm = demo.make_body("arm", stored["seed"])
        net = demo.load(wire=True)
        _, predicted = net.forecast(np.zeros((8, 10)), arm.observation, np.array(first["commands"][:1]))
        self.assertAlmostEqual(predicted[0], first["predictions"][0])

    def test_checkpoint_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "copy.npz"
            model = demo.load()
            demo.save(model, path)
            for original, copy in zip(model.weights, demo.load(path).weights, strict=True):
                np.testing.assert_array_equal(original, copy)
            with self.assertRaises(ValueError):
                demo.save(ValuePredictor(3, motion=False), path)
            with self.assertRaises(ValueError):
                demo.load(path, recurrent=True)
            with np.load(path, allow_pickle=False) as arrays:
                data = dict(arrays)
            for bad in (np.ones(1), data["w0"].astype("float32"), np.full_like(data["w0"], np.inf)):
                np.savez(path, **{**data, "w0": bad})
                with self.assertRaises(ValueError):
                    demo.load(path)
            np.savez(path, **data, unknown=np.ones(1))
            with self.assertRaises(ValueError):
                demo.load(path)
