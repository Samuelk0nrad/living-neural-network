"""Protect the selection and archive checks used to compare temporal retrieval."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.continual.attention import choice, motion, motion_choice, trust


class MotionChoiceTests(unittest.TestCase):
    @staticmethod
    def contrasts(**changes):
        metrics = {
            "ordinary": 0.1,
            "delayed": 0.2,
            "first": 4,
            "second": 4,
            "minimum": 0.02,
            "losses": [],
            "failures": [0, 0, 0],
        }
        return {"fixed8": metrics, "adaptive": {**metrics, **changes}}

    def test_selection_checks_both_timings_and_references(self):
        positive = self.contrasts()
        self.assertEqual(choice.choose({"pass": positive}), "pass")
        with self.assertRaises(ValueError):
            choice.choose({"incomplete": {"fixed8": positive["fixed8"]}})
        for ref in trust.REFERENCE:
            for field, cut in {"first": 3, "second": 3, "ordinary": 0, "delayed": -0.001, "minimum": 0}.items():
                row = self.contrasts()
                row[ref][field] = cut
                self.assertIsNone(choice.choose({"miss": row}), (ref, field))

    def test_order_of_decision(self):
        alt = {
            "loss": self.contrasts(losses=["moving"]),
            "failure": self.contrasts(failures=[1, -80, -30]),
            "smaller": self.contrasts(ordinary=0.099),
            "tie-b": self.contrasts(),
            "tie-a": self.contrasts(),
        }
        for expected in ("tie-a", "tie-b", "smaller", "failure", "loss"):
            self.assertEqual(choice.choose(alt), expected)
            del alt[expected]

    def test_roundtrip_all_architectures_and_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "file.npz"
            for k in motion.CASES:
                net = motion.model(340, k)
                motion.save(net, path, k)
                frozen = motion.load(path, k)
                self.assertEqual(frozen.penalty, 0.001)
                for w, v in zip(net.weights, frozen.weights, strict=True):
                    np.testing.assert_array_equal(w, v)
                with self.assertRaises(ValueError):
                    motion.load(path, "original" if k != "original" else "wide")
            net.weights[0].flat[0] = np.inf
            motion.save(net, path, k)
            with self.assertRaises(ValueError):
                motion.load(path, k)

    def test_archive_includes_paired_references_and_reproducible_tables(self):
        raw = json.loads(motion.SOURCE.read_text())
        times = json.loads(motion_choice.TIMES.read_text())
        self.assertEqual(len(times), 66)
        self.assertEqual(motion_choice.OUTPUT.read_text(), motion_choice.report(raw, times))
        values, rows, candidate = motion_choice.summarize(raw)
        self.assertEqual(set(rows), set(motion.CASES) - {"original"})
        self.assertEqual(candidate, choice.choose(rows))
        for metric in values["fixed8"]:
            np.testing.assert_array_equal(values["fixed8"][metric], values["original"][metric])
        with self.assertRaises(ValueError):
            motion_choice.costs(raw, times[::-1])
        with self.assertRaises(ValueError):
            motion_choice.validate({**raw, "runs": raw["runs"][:-1]})
        for field, bad in {"parameters": 99, "updates": 0, "sha256": raw["runs"][1]["sha256"], "trials": []}.items():
            first = {**raw["runs"][0], field: bad}
            with self.assertRaises(ValueError):
                motion_choice.validate({**raw, "runs": [first, *raw["runs"][1:]]})
