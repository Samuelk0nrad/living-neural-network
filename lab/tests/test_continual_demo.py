import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual import demo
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
