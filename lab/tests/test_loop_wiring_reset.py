"""Recurrent-state interventions on independent development starts and synthetic weights."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import practice_check
from lab.continual.loop import archive, cohort, coverage, coverage_eval, guards, policy
from lab.continual.loop import wiring_reset as study

SEED = 63895121


def example():
    rng = np.random.default_rng(9521)
    width = 6

    def draw(*shape):
        return rng.uniform(-0.45, 0.45, shape).astype(np.float32)

    return policy.Weights(
        draw(2 * width, 3 * width + 8), draw(2 * width), draw(8, width), draw(8), attention=True, change=40.0
    )


def shortened():
    return patch.multiple(study, CUT=5, LATER=7, END=10, RESET_AT=(-1, 5, 7), BOUNDS=((5, 6), (5, 10), (7, 10)))


class Visits(TestCase):
    def test_exact_native_scores_all_resets_and_independent_replay(self):
        net = example()
        values, digests = study.measure(net, "rover", SEED)
        fresh, checks = study.measure(net, "rover", SEED, independent=True)
        np.testing.assert_array_equal(values, fresh)
        np.testing.assert_array_equal(digests, checks)
        self.assertEqual(study.WIRING, ("switched", "steady"))
        self.assertEqual(study.RESET_AT, (-1, 125, 138))
        self.assertEqual(study.BOUNDS, ((125, 150), (125, 250), (175, 250)))
        np.testing.assert_array_equal(values[:, 0, :2].ravel(), guards.switched(net, "full", SEED, "rover"))
        for j, flipped in enumerate((True, False)):
            scores = guards.visit(net, "full", SEED, practice_check.body("rover", SEED), flip=flipped)
            self.assertEqual(scores[175:].mean(), values[j, 0, 2])
            self.assertFalse(np.array_equal(digests[j, 0, 2], digests[j, 1, 2]))
            self.assertFalse(np.array_equal(digests[j, 0, 2], digests[j, 2, 2]))
        self.assertFalse(np.array_equal(digests[0, 0, 1], digests[1, 0, 1]))

    def test_reset_changes_only_h_before_the_pair(self):
        net = example()
        with shortened():
            for cut in (study.CUT, study.LATER):
                original = study._Visit(net, "tracker", SEED).run(cut, True)
                branch = original.fork()
                agent = original.live.agent
                self.assertTrue(agent.h.any())
                self.assertIs(branch.live.model, net)
                self.assertFalse(np.shares_memory(agent.h, branch.live.agent.h))
                self.assertIsNot(original.body, branch.body)
                self.assertEqual(original.boundary(), branch.boundary())
                advance = branch.live.advance
                seen = []

                def inspect(
                    body,
                    before,
                    reverse,
                    on_tick,
                    *,
                    agent=agent,
                    branch=branch,
                    original=original,
                    seen=seen,
                    advance=advance,
                ):
                    self.assertTrue(reverse)
                    np.testing.assert_array_equal(before, np.append(original.body.observation, original.feedback))
                    other = branch.live.agent
                    self.assertFalse(other.h.any())
                    self.assertTrue(agent.h.any())
                    for attr in ("x", "u", "r", "noise", "calls", "out", "proposal"):
                        np.testing.assert_array_equal(getattr(agent, attr), getattr(other, attr))
                    np.testing.assert_array_equal(original.live.driver.elapsed, branch.live.driver.elapsed)
                    for a, b in zip(agent.rng + agent.clock, other.rng + other.clock, strict=True):
                        self.assertEqual(a.bit_generator.state, b.bit_generator.state)
                    seen.append(True)
                    return advance(body, before, reverse, on_tick)

                with patch.object(branch.live, "advance", inspect):
                    branch.run(cut + 1, True, cut)
                self.assertEqual(seen, [True])
                self.assertTrue(branch.live.agent.h.any())
                self.assertEqual(original.boundaries[-1], original.boundary())
                original.run(cut + 1, True)
                np.testing.assert_array_equal(agent.noise, branch.live.agent.noise)
                self.assertFalse(np.array_equal(agent.h, branch.live.agent.h))

    def test_arm_and_tracker_preserve_world_randomness(self):
        with shortened():
            for name in ("arm", "tracker"):
                result = study.measure(example(), name, SEED)
                replay = study.measure(example(), name, SEED, independent=True)
                for a, b in zip(result, replay, strict=True):
                    np.testing.assert_array_equal(a, b)
            invalid = study._Visit(example(), "tracker", SEED).run(study.CUT, False)
            invalid.feedback += 0.25
            with self.assertRaisesRegex(ValueError, "Fork"):
                invalid.fork()


class Archive(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(shortened())
        stack.enter_context(redirect_stdout(StringIO()))
        self.pool = stack.enter_context(ThreadPoolExecutor(1))
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.fit = study.FITS[0]
        self.net = example()
        self.case = "lag"
        stack.enter_context(patch.multiple(study, ROOT=root / "wiring-reset", FITS=(self.fit,), CASES=(self.case,)))
        stack.enter_context(patch.multiple(cohort, FOLDER=root, LIVES=2))
        for filename in ("weights", "native"):
            (root / filename).write_text(filename)
        stack.enter_context(patch.object(coverage, "model", lambda case, i: self.net))
        stack.enter_context(patch.object(coverage, "path", lambda case, i: root / "weights"))
        stack.enter_context(patch.object(coverage_eval, "starts", lambda i: (SEED + 2, SEED + 3)))
        stack.enter_context(patch.object(coverage_eval, "path", lambda i: root / "native"))
        self.native = np.zeros((len(coverage_eval.PLAN.cases), cohort.LIVES, len(study.BODIES), 4))
        stack.enter_context(patch.object(coverage_eval, "read", lambda i: {"switch": self.native}))
        self.collect()
        self.file = study.path(self.case, self.fit)
        self.row = study.read(self.case, self.fit)
        self.native[coverage_eval.PLAN.cases.index(self.case)] = self.row["values"][..., 0, :2].reshape(2, 3, 4)

    def collect(self, *, resume=False, replay=False):
        study.collect(self.pool, study.CASES, study.FITS, resume=resume, replay=replay)

    def test_resume_replay_schema_and_original_comparison(self):
        expected = {"wiring-reset/" + self.file.name: archive.digest(self.file)}
        self.assertEqual(study.validate(), expected)
        with self.assertRaises(FileExistsError):
            self.collect()
        with self.assertRaises(ValueError):
            self.collect(resume=True, replay=True)
        self.collect(resume=True)
        self.collect(replay=True)
        self.assertEqual(study.validate(), expected)
        for k in range(4):
            column = self.native[coverage_eval.PLAN.cases.index(self.case), :, 1, k]
            saved = column.copy()
            column[:] += 0.125
            with self.assertRaisesRegex(ValueError, "original guard"):
                study.validate()
            column[:] = saved
        (study.ROOT / "extra.npz").touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_reject_invalid_trajectory_checksums_or_values(self):
        for trace, message in ((0, "before the switch"), (1, "later reset"), (3, "noise")):
            data = study.read(self.case, self.fit)
            data["digests"][0, 1, 1, 2, trace, 0] ^= 1
            with self.assertRaisesRegex(ValueError, message):
                study.check(self.case, self.fit, data)
        for key, value in (("bounds", ()), ("source", "other"), ("values", self.row["values"].astype(np.float32))):
            with self.assertRaises(ValueError):
                study.check(self.case, self.fit, {**self.row, key: value})
        for invalid in (np.nan, 1.1, [1.0, -0.75, 0.9]):
            data = study.read(self.case, self.fit)
            data["values"][0, 1, 1, 1] = invalid
            with self.assertRaises(ValueError):
                study.check(self.case, self.fit, data)
        self.row["digests"][0, 1, 1, 1, 2, 0] ^= 1
        archive.output(self.file, **self.row)
        with self.assertRaisesRegex(AssertionError, "replay"):
            self.collect(replay=True)
        coverage.path(self.case, self.fit).write_text("different")
        with self.assertRaisesRegex(ValueError, "sources"):
            study.read(self.case, self.fit)


class Summary(TestCase):
    def test_pairing_order_and_steady_correction(self):
        shape = (len(study.FITS), cohort.LIVES, len(study.BODIES), 2, 3, 3)
        rows = {k: np.zeros(shape) for k in study.CASES}
        rover = rows["lag"][:, :, study.BODIES.index("rover")]
        rover[..., 0, 0, 1] = 0.25
        rover[..., 0, 1, 1] = 0.125
        rover[..., 1, 0, 1] = 0.5
        rover[..., 1, 1, 1] = 0.25
        rover[0, :, 1, 1, 1] = 0.5
        rover[1, 0, 1, 1, 1] = -0.25
        outcome = study.summarize(rows)
        report = outcome["records"]["lag"]["rover"]
        effect = report["at_switch"]["10-20"]
        self.assertEqual(effect["switched_effect"]["gain"], -0.125)
        self.assertEqual(effect["corrected"]["blocks"], [-0.125, 0.1875, *([0.125] * 10)])
        self.assertEqual(effect["corrected"]["positive"], 11)
        self.assertAlmostEqual(
            effect["corrected"]["gain"], effect["switched_effect"]["gain"] - effect["steady_effect"]["gain"]
        )
        self.assertNotIn("p", effect["corrected"])
        self.assertEqual(report["intact"]["10-20"]["switched"], 0.25)
        self.assertEqual(report["intact"]["10-20"]["steady"], 0.5)
        self.assertEqual(effect["by_fit"]["steady"], [0.5, 0.1875, *([0.25] * 10)])
        self.assertEqual(report["later"]["14-20"]["corrected"]["gain"], 0)
        self.assertIn("11.04", study.results(outcome))
        with self.assertRaisesRegex(ValueError, "matched"):
            study.summarize({"lag": rows["lag"]})
