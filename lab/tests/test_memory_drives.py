"""Verify benchmark timing and forecast isolation without driving hardware."""

import json
import unittest

import numpy as np

from lab.continual import core, demo, drives, file_trials, recorded_motion
from lab.continual.attention import drives as study
from lab.continual.ports import PortPredictor


class DriveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(413)
        self.inputs = rng.uniform(-1, 1, 500)
        self.speed = rng.normal(size=500)

    def test_interleaving_and_each_shuffled_plan(self):
        calls = []

        class Integrator:
            def rollout(self, past, plans):
                calls.append((past, plans[:, :, 0]))
                return plans

        for start in (404, 410):
            for stride in (4, 5):
                calls.clear()
                paths, last, recent, mixed, clipped = study.forecast(
                    Integrator(), self.inputs, self.speed[:start], stride
                )
                self.assertEqual(len(calls), stride)
                self.assertEqual(paths.shape, (66, 500 - start))
                self.assertEqual(mixed, 500 - start)
                expected_clips = 0
                for offset, (past, plans) in enumerate(calls):
                    origin = start - stride + offset
                    history = self.speed[origin - 8 * stride : origin + 1 : stride]
                    expected_clips += int((abs(np.diff(history)) > 0.4).sum())
                    np.testing.assert_allclose(past[:, 1], np.clip(np.diff(history) * 10, -4, 4))
                    reverse = history[-1] + np.r_[0, np.cumsum(np.clip(np.diff(history[::-1]), -0.4, 0.4))]
                    np.testing.assert_allclose(recent[offset::stride], reverse.mean())
                    np.testing.assert_array_equal(last[offset::stride], history[-1])
                    self.assertTrue(np.all(plans[1] == self.inputs[origin - stride : origin].mean()))
                    np.testing.assert_array_equal(
                        np.sort(plans[2:]), np.broadcast_to(np.sort(plans[0]), plans[2:].shape)
                    )
                    self.assertGreater(len(np.unique(plans[2:], axis=0)), 1)
                    for j, t in enumerate(range(start + offset, 500, stride)):
                        self.assertAlmostEqual(plans[0, j], self.inputs[t - stride : t].mean())
                        expected = self.speed[origin] + self.inputs[origin:t].sum() / stride
                        self.assertAlmostEqual(paths[0, t - start], expected)
                self.assertEqual(clipped, expected_clips)

    def test_prefix_only_and_no_unissued_command_in_ordered_forecast(self):
        model = PortPredictor(3, width=8)
        for start in study.STARTS:
            for stride in (4, 5):

                def run(inputs, speed, start=start, stride=stride):
                    return study.forecast(model, inputs, speed[:start], stride)[0]

                paths = run(self.inputs, self.speed)
                inputs = self.inputs.copy()
                inputs[-1] = -100
                speed = self.speed.copy()
                speed[start:] = np.nan
                np.testing.assert_array_equal(run(inputs, speed), paths)
                # Shuffling uses the full known plan. Only the ordered and
                # constant plans must be unaffected through the changed tick.
                inputs[437:] *= -1
                changed = run(inputs, speed)
                np.testing.assert_array_equal(paths[:2, : 438 - start], changed[:2, : 438 - start])
                self.assertFalse(np.array_equal(paths[0], changed[0]))
                np.testing.assert_array_equal(paths[1], changed[1])
                speed = self.speed.copy()
                speed[: start - stride * 9] += 100
                np.testing.assert_array_equal(run(self.inputs, speed), paths)

    def test_direct_single_origin_rollout_matches_every_shared_endpoint(self):
        for init in recorded_motion.FILES.values():
            path, (_, stride, _, _) = file_trials.FILES[init]
            model = demo.load(file_trials.FOLDER / path, centered=True).dynamics
            for start in (404, 410):
                result = study.evaluate(model, self.inputs, self.speed, stride, start)["matched"]
                origin = start - 1
                np.testing.assert_array_equal(result["target"], self.speed[origin + np.arange(20, 81, 20)])
                past = np.zeros((8, 2))
                for t in range(origin - 8 * stride, origin, stride):
                    action = np.array([self.inputs[t : t + stride].mean()])
                    change = np.array([self.speed[t + stride] - self.speed[t]])
                    past = core.advance(past, action, change)
                last = action
                for case in ("plan", "hold"):
                    history, reading = past, self.speed[origin]
                    for t in range(origin, origin + 80, stride):
                        action = last if case == "hold" else np.array([self.inputs[t : t + stride].mean()])
                        change = model.predict(history, action[None])[0]
                        history = core.advance(history, action, change)
                        reading += change[0]
                        if (t + stride - origin) % 20 == 0:
                            self.assertAlmostEqual(result[case][(t + stride - origin) // 20 - 1], reading)

    def test_recorded_results_and_invalid_inputs(self):
        archive = study.SOURCE
        raw = json.loads(archive.read_text())
        text = (archive.parent.parent / "drives.md").read_text()
        for table in study.report(raw):
            self.assertIn(table, text)
        raw["runs"][1]["trials"][1]["matched"]["target"][1] += 0.05
        with self.assertRaisesRegex(ValueError, "Mismatched targets"):
            study.report(raw)
        with self.assertRaisesRegex(ValueError, "original coupled"):
            study.records(archive)
        with self.assertRaisesRegex(ValueError, "supported"):
            study.forecast(None, self.inputs, self.speed, 4)
        with self.assertRaisesRegex(ValueError, "supported"):
            study.forecast(None, self.inputs, self.speed[:410], 1)

    @unittest.skipUnless(drives.ARCHIVE.is_file(), "Optional external drive recordings missing")
    def test_full_precision_source_and_reproducibility(self):
        full = study.records(drives.ARCHIVE)
        rounded = drives.read_records(drives.ARCHIVE)
        self.assertEqual(list(full), ["11", "12"])
        for key in full:
            for actual, approx in zip(full[key], rounded[key], strict=True):
                np.testing.assert_allclose(actual, approx, rtol=5e-5)
                self.assertFalse(np.array_equal(actual, approx))
        raw = json.loads(study.SOURCE.read_text())
        replay = [study.measure(row["fit"], drives.ARCHIVE) for row in raw["runs"]]
        self.assertEqual(study.report({**raw, "runs": replay}), study.report(raw))


if __name__ == "__main__":
    unittest.main()
