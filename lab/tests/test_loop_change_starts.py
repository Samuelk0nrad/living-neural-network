"""Independent development starts and synthetic archives for the expanded adaptation panel."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motor_switch, practice_check, timed_goals
from lab.continual.loop import (
    archive,
    cohort,
    coverage,
    coverage_eval,
    guards,
    policy,
    preference,
)
from lab.continual.loop import change_starts as study
from lab.continual.loop.rhythm import Rhythm

START = 63900131


def example():
    rng = np.random.default_rng(9522)
    width = 6

    def draw(*shape):
        return rng.uniform(-0.45, 0.45, shape).astype(np.float32)

    return policy.Weights(
        draw(2 * width, 3 * width + 8), draw(2 * width), draw(8, width), draw(8), attention=True, change=40.0
    )


def manual_reversal(net, seed, index):
    """Apply signs after computing the motor command without using the study cable or live driver."""
    body = practice_check.body("tracker", seed)
    driver = Rhythm(net, len(body.observation), body.motors, [seed])
    feedback = np.zeros(1)
    scores = []
    signs = np.ones(2)
    for t in range(250):
        if t == 125:
            signs[index] = -1
        first = driver.start(body.observation[None], feedback, requests=[True])
        early = body.step(signs * first[0], ticks=2)
        second = driver.middle(body.observation[None], [early])
        late = body.step(signs * second[0], ticks=2)
        reward, feedback = driver.complete(np.array([late]))
        scores.append(reward[0])
    x = np.asarray(scores)
    return np.array([x[125:150].mean(), x[125:].mean()])


class Adaptation(TestCase):
    def test_registered_axes_and_disjoint_starts(self):
        self.assertEqual(study.CASES, coverage_eval.CHANGING.learned)
        self.assertNotIn("rank", study.CASES)
        self.assertEqual(study.MODES, ("switched", "steady", "motor_0", "motor_1"))
        self.assertEqual(study.TRACKER_WINDOWS, ("first_two", "last_ten"))
        self.assertEqual(study.WINDOWS, preference.WINDOWS)
        self.assertEqual(study.shapes()["tracker"], (8, 32, 4, 2))
        self.assertEqual(study.shapes()["goals"], (8, 32, 4, 3))
        # Verify the allocation arithmetically only. No official start enters any simulator.
        originals, extra = [], []
        for i in study.FITS:
            starts = study.starts(i)
            originals.extend(starts[:8])
            extra.extend(starts[8:])
        self.assertEqual(originals, list(range(1450000, 1450096)))
        self.assertEqual(extra, list(range(1460000, 1460288)))
        self.assertEqual(len(set(originals + extra)), 384)
        with self.assertRaises(ValueError):
            study.path(0)

    def test_tracker_external_signs_shared_prefix_and_independent_replay(self):
        net = example()
        values, traces = study.tracker(net, START)
        fresh, checks = study.tracker(net, START, independent=True)
        self.assertTrue(study._same(values, fresh))
        self.assertTrue(study._same(traces, checks))
        self.assertTrue(study._same(values[:2].ravel(), np.array(guards.switched(net, "full", START, "tracker"))))
        for index in (0, 1):
            self.assertTrue(study._same(values[2 + index], manual_reversal(net, START, index)))
        for j in (0, 2):
            self.assertEqual(len({x.tobytes() for x in traces[:, j]}), 1)
        self.assertEqual(len({x.tobytes() for x in traces[:, 1]}), 4)

    def test_goal_histories_are_truthful_and_use_all_physical_ticks(self):
        net = example()
        generate = guards.generated
        scores = []

        def observe(weights, case, seed, body):
            self.assertIs(type(body), timed_goals._Reversal)
            self.assertIs(weights, net)
            self.assertEqual(case, "full")
            self.assertEqual(seed, START)
            generate(weights, case, seed, body)
            self.assertEqual(len(body.body.scores), 1000)
            scores.append(np.asarray(body.body.scores))

        with patch.object(guards, "generated", observe):
            values, traces = study.goals(net, START)
        self.assertEqual(len(scores), 4)
        self.assertEqual(traces.shape, (4, 32))
        expected = np.array([[s[:500].mean(), s[500:600].mean(), s[500:].mean()] for s in scores])
        self.assertTrue(study._same(values, expected))
        first = preference.reversed_feedback(net, "full", START, study.FAMILIES[0])
        self.assertTrue(study._same(values[0], first[0]))

    def test_single_motor_interface_preserves_controller_command(self):
        body = practice_check.body("tracker", START)
        original = np.array([0.75, -0.5], dtype=np.float32)
        with patch.object(body, "step", return_value=0.25) as step:
            for index in (0, 1):
                cable = study._OneMotor(body, index)
                self.assertEqual(cable.step(original, ticks=2, on_tick=None), 0.25)
                applied = step.call_args.args[0]
                self.assertFalse(np.shares_memory(applied, original))
                np.testing.assert_array_equal(original, [0.75, -0.5])
                np.testing.assert_array_equal(applied, [-0.75, -0.5] if not index else [0.75, 0.5])


class Archive(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        self.pool = stack.enter_context(ThreadPoolExecutor(1))
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.i = study.FITS[0]
        self.native_file = root / "native"
        stack.enter_context(patch.object(cohort, "FOLDER", root))
        stack.enter_context(patch.multiple(study, ROOT=root / "adaptation", FIRST=START + 100, FITS=(self.i,)))
        stack.enter_context(patch.object(coverage_eval, "starts", lambda i, plan: tuple(range(START, START + 8))))
        stack.enter_context(patch.object(coverage_eval, "path", lambda i, plan: self.native_file))
        stack.enter_context(patch.object(coverage_eval, "read", self.native))
        stack.enter_context(patch.object(coverage, "model", lambda case, i: example()))
        stack.enter_context(patch.object(coverage, "path", lambda case, i: root / case))
        for case in (*study.CASES, "gpu_lag"):
            (root / case).write_text(case)
        self.visits = []
        stack.enter_context(patch.object(study, "_visit", self.visit))
        self.collect()
        self.file = study.path(self.i)
        self.data = study.read(self.i)
        self.panel = {"switch": np.zeros((9, 8, 3, 4)), "reversal": np.zeros((9, 8, 4, 2, 3))}
        self.panel["switch"][1:, :, motor_switch.BODIES.index("tracker")] = self.data["tracker"][:, :8, :2].reshape(
            8, 8, 4
        )
        self.panel["reversal"][1:, :, :, 0] = self.data["goals"][:, :8]

    def native(self, i, plan):
        self.assertEqual(plan, coverage_eval.CHANGING)
        self.assertEqual(i, self.i)
        if not self.native_file.is_file():
            raise FileNotFoundError(self.native_file)
        return self.panel

    def visit(self, job):
        case, i, seed, _replay = job
        self.visits.append(job)
        j = study.CASES.index(case)
        s = study.starts(i).index(seed)
        base = (32 * j + s) / 1024
        tracker = base + np.arange(8).reshape(4, 2) / 32
        goals = base + np.arange(12).reshape(4, 3) / 32
        return tracker, goals, np.full((4, 3, 32), s + 1, np.uint8), np.full((4, 32), j + 1, np.uint8)

    def collect(self, *, resume=False, replay=False):
        study.collect(self.pool, self.i, resume=resume, replay=replay)

    def test_staged_collection_exact_inventory_order_and_independent_replay(self):
        self.assertEqual(len(self.visits), 256)
        self.assertEqual(self.data["tracker"][7, 31, 0, 0], 255 / 1024)
        self.assertEqual(self.data["goals"][3, 1, 0, 0], 97 / 1024)
        with self.assertRaises(FileExistsError):
            self.collect()
        self.collect(resume=True)
        self.assertEqual(len(self.visits), 256)
        with self.assertRaises(ValueError):
            self.collect(resume=True, replay=True)
        with self.assertRaises(FileNotFoundError):
            study.validate()
        self.native_file.touch()
        manifest = {"adaptation/" + self.file.name: archive.digest(self.file)}
        self.assertEqual(study.validate(), manifest)
        self.collect(replay=True)
        self.assertEqual(len(self.visits), 512)
        self.assertTrue(all(v[-1] for v in self.visits[256:]))
        self.assertEqual(study.validate(), manifest)
        (study.ROOT / "extra.npz").touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_only_overlapping_native_endpoints_must_match_bitwise(self):
        self.native_file.touch()
        self.panel["switch"][0] += 1
        self.panel["reversal"][..., 1, :] += 1
        study.read(self.i)
        tracker = self.panel["switch"][1:, :, motor_switch.BODIES.index("tracker")]
        tracker[0, 0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "Tracker"):
            study.read(self.i)
        tracker[0, 0, 0] = 0.0
        tracker[-1, -1, -1] += 0.125
        with self.assertRaisesRegex(ValueError, "Tracker"):
            study.read(self.i)
        tracker[-1, -1, -1] -= 0.125
        self.panel["reversal"][-1, -1, -1, 0, -1] += 0.125
        with self.assertRaisesRegex(ValueError, "goal"):
            study.read(self.i)

    def test_corrupt_extra_start_trace_replay_and_weight_changes(self):
        for key in ("modes", "starts", "cases", "sources", "tracker_windows", "feedback"):
            with self.assertRaisesRegex(ValueError, "fields"):
                study.check(self.i, {**self.data, key: "changed"})
        for key, value in (("tracker", np.nan), ("goals", 1.1)):
            data = study.read(self.i)
            data[key][0, 31, 2, 1] = value
            with self.assertRaisesRegex(ValueError, "rewards"):
                study.check(self.i, data)
        for t in (0, 2):
            data = study.read(self.i)
            data["tracker_digests"][1, 12, 3, t, 0] ^= 1
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                study.check(self.i, data)
        self.data["goal_digests"][-1, -1, -1, 0] ^= 1
        archive.output(self.file, **self.data)
        with self.assertRaisesRegex(ValueError, "replay"):
            self.collect(replay=True)
        coverage.path("gpu_lag", self.i).write_text("different weights")
        with self.assertRaisesRegex(ValueError, "fields"):
            study.read(self.i)
