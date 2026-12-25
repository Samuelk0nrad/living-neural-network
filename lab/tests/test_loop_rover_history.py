"""Public development fixtures only. No official rover starts, trained files or sealed scores."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import (
    archive,
    cohort,
    coverage,
    coverage_eval,
    policy,
    streaming,
)
from lab.continual.loop import rover_history as study
from lab.continual.loop.compute import move
from lab.continual.loop.rhythm import Rhythm

STARTS = tuple(range(63896041, 63896049))


def example(seed, width=8):
    rng = np.random.default_rng(seed)

    def draw(*shape):
        return rng.uniform(-0.65, 0.65, shape).astype(np.float32)

    read = draw(8, width)
    read[0] *= 3
    return policy.Weights(draw(2 * width, 3 * width + 8), draw(2 * width), read, draw(8), attention=True, change=40.0)


def independent_replay(parent, candidate, seeds, delay):
    """Run a second Stream on live receipts and overwrite its motor record after every call."""
    bodies = [motion_check.body("rover", s) for s in seeds]
    driver = Rhythm(parent, 2, 2, seeds)
    shadow = policy.Stream(candidate, 2, 2, seeds)
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(seeds))
    rows = np.arange(len(seeds))
    truth, proposals = [], []
    for _ in range(study.PAIRS):
        obs = np.stack([body.observation for body in bodies])
        first = driver.start(obs, feedback, requests=np.ones(len(seeds), bool))
        proposals.append(
            shadow.receive(obs, feedback, elapsed=driver.elapsed, price=driver.price, noise=driver.agent.noise)
        )
        shadow.issue(first)
        early = move(bodies, pending if delay else first, 2)
        obs = np.stack([body.observation for body in bodies])
        second = driver.middle(obs, early)
        proposals.append(shadow.update(obs, early, rows, elapsed=0.5))
        shadow.issue(second)
        last = move(bodies, first if delay else second, 2)
        _, feedback = driver.complete(last)
        pending = second
        truth.extend((first, second))
    return np.stack(truth), np.stack(proposals)


class History(TestCase):
    def test_scored_visits_and_all_replayed_commands_match_independent_stream(self):
        net, parent = example(74), example(29, 6)
        seeds = STARTS[:2]
        for delay in archive.DELAYS:
            values, digests = study.measure(net, parent, seeds, delay)
            scores, _ = streaming.rollout(net, "rover", seeds, delay, schedule=np.full((250, 2), 2))
            np.testing.assert_array_equal(values[:, [0, 2]], scores[:, [0, 4]])
            actual, forced = independent_replay(parent, net, seeds, delay)
            np.testing.assert_array_equal(study._digest(actual), digests[3])
            np.testing.assert_array_equal(study._digest(forced), digests[4])
            np.testing.assert_array_equal(values[:, 4], (abs(forced) > 0.95).mean((0, 2)))
            np.testing.assert_array_equal(values[:, 5], abs(forced.astype(float) - actual).mean((0, 2)))
            self.assertTrue(np.all(values[:, 5] > 0))
            self.assertFalse(np.array_equal(digests[0], digests[2]))
            self.assertFalse(np.array_equal(digests[1], digests[4]))

    @patch.object(study, "PAIRS", 8)
    def test_replay_checks_first_packet_and_every_later_draw_and_elapsed(self):
        net = example(41)
        a = study._drive(net, STARTS[:2], 40)[1]
        b = study._drive(net, STARTS[:2], 40)[1]
        np.testing.assert_array_equal(study._forced(net, a, b), a.commands)
        self.assertTrue(np.all(a.packets[0].elapsed == 1.0))
        self.assertTrue(np.all(a.packets[2].elapsed == 0.5))
        for t, field, reason in ((0, "x", "initial"), (-1, "noise", "noise"), (-2, "elapsed", "timing")):
            original = b.packets[t]
            b.packets[t] = original._replace(**{field: getattr(original, field) + 1})
            with self.assertRaisesRegex(ValueError, reason):
                study._forced(net, a, b)
            b.packets[t] = original

    @patch.object(study, "PAIRS", 2)
    def test_scalar_threshold_and_final_pending_command(self):
        class LastCommand:
            """Replay four fixed proposals to test the measurement boundary."""

            width = 1

            def __init__(self, last):
                self.values = np.array([[0.95, -0.95], [0, 0], [0, 0], [last, 0]], dtype=np.float32)

            def advance(self, h, *packet):
                out = np.zeros((*h.shape[:-1], 8), np.float32)
                out[..., 0] = self.values[int(h[0, 0, 0, 0])]
                return h + 1, out

            def motor(self, out):
                return out[:, 0, :, 0]

        net, other = LastCommand(1), LastCommand(0)
        delayed, checks = study.measure(net, net, STARTS[:1], 40)
        quiet = study.measure(other, other, STARTS[:1], 40)[0]
        self.assertEqual(delayed[0, 1], 1 / 8)
        self.assertEqual(delayed[0, 4], 1 / 8)
        self.assertEqual(delayed[0, 5], 0)
        self.assertEqual(quiet[0, 1], 0)
        self.assertEqual(delayed[0, 2] - quiet[0, 2], 1 / 8)
        np.testing.assert_array_equal(delayed[:, [0, 3]], quiet[:, [0, 3]])
        np.testing.assert_array_equal(checks[:2], checks[2:4])
        np.testing.assert_array_equal(checks[1], checks[4])
        ordinary = study.measure(net, net, STARTS[:1], 0)[0]
        self.assertNotEqual(ordinary[0, 3], delayed[0, 3])

    def test_turns_wrap_and_reversal_count_every_tick(self):
        seed = STARTS[0]
        rover = motion_check.body("rover", seed)
        wheels = np.array([0.75, -0.75]) / (rover._polarity * rover._gain)
        command = wheels[np.argsort(rover._order)]
        u = np.repeat([command, -command], 200, axis=0)
        headings, rewards = [rover.view()["heading"]], []
        for value in u:
            for _ in range(2):
                rewards.append(rover.step(value, ticks=1))
                headings.append(rover.view()["heading"])
        travel = abs(np.diff(np.unwrap(headings))).sum() / (2 * np.pi)
        self.assertGreater(travel, 8)
        self.assertGreater(np.max(abs(np.diff(headings))), np.pi)
        r = np.asarray(rewards).reshape(-1, 2).mean(1)
        reward = np.repeat(0.5 * (r[::2] + r[1::2]), 4).mean()
        tape = SimpleNamespace(commands=u[:, None])
        turns = study._turns(tape, (seed,), 0, [reward])
        self.assertAlmostEqual(turns[0], travel)
        with self.assertRaisesRegex(ValueError, "reward"):
            study._turns(tape, (seed,), 0, [reward + 0.1])


class Archive(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(redirect_stdout(StringIO()))
        fit = study.FITS[0]
        self.fit = fit
        cases = ("parent", "familiar", "lag", "focus")
        nets = {k: example(j + 901) for j, k in enumerate(cases)}
        for name in (*cases, "native"):
            (root / name).write_text(name)
        stack.enter_context(patch.multiple(study, ROOT=root / "rover-history", PAIRS=8, CASES=cases, FITS=(fit,)))
        stack.enter_context(patch.object(cohort, "FOLDER", root))
        stack.enter_context(patch.object(coverage, "model", lambda case, i: nets[case]))
        stack.enter_context(patch.object(coverage, "path", lambda case, i: root / case))
        stack.enter_context(patch.object(coverage_eval, "starts", lambda i: STARTS))
        stack.enter_context(patch.object(coverage_eval, "path", lambda i: root / "native"))
        self.native = np.zeros((len(coverage_eval.PLAN.cases), len(archive.BODIES), 2, len(STARTS), 5))
        stack.enter_context(patch.object(coverage_eval, "read", lambda i: {"values": self.native}))
        for case in cases:
            study._collect((case, fit, False, False))
            for j, delay in enumerate(archive.DELAYS):
                scores, _ = streaming.rollout(
                    nets[case], "rover", STARTS, delay, schedule=np.full((8, len(STARTS)), 2), length=8
                )
                self.native[coverage_eval.PLAN.cases.index(case), archive.BODIES.index("rover"), j] = scores[:, :5]

    def test_lifecycle_and_native_scores(self):
        manifest = study.validate()
        self.assertEqual(len(manifest), len(study.CASES))
        for case in study.CASES:
            with self.assertRaises(FileExistsError):
                study._collect((case, self.fit, False, False))
            study._collect((case, self.fit, True, False))
            study._collect((case, self.fit, False, True))
        self.assertEqual(study.validate(), manifest)
        self.native[coverage_eval.PLAN.cases.index("focus"), archive.BODIES.index("rover"), 1, 3, 4] += 0.1
        with self.assertRaisesRegex(ValueError, "original coverage"):
            study.validate()
        (study.ROOT / "extra.npz").touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.validate()

    def test_reject_mismatched_metadata_impossible_values_and_trace_changes(self):
        for key in ("source", "starts", "fields"):
            data = study.read("parent", self.fit)
            data[key] = "changed"
            with self.assertRaisesRegex(ValueError, "sources"):
                study.check("parent", self.fit, data)
        for column, value in enumerate((np.nan, 0.001, -1.0, -0.2, 1.1, 0.01)):
            data = study.read("parent", self.fit)
            data["values"][0, 0, column] = value
            with self.assertRaises(ValueError):
                study.check("parent", self.fit, data)
        data = study.read("lag", self.fit)
        data["digests"][0, 2, 3] ^= 1
        archive.output(study.path("lag", self.fit), **data)
        with self.assertRaisesRegex(ValueError, "parent trace"):
            study.validate()
        with self.assertRaisesRegex(AssertionError, "replay"):
            study._collect(("lag", self.fit, False, True))
        coverage.path("parent", self.fit).write_text("different weights")
        with self.assertRaisesRegex(ValueError, "sources"):
            study.read("lag", self.fit)


class Summary(TestCase):
    def test_equal_fit_weight_and_history_decomposition(self):
        shape = (len(study.FITS), 2, len(STARTS), len(study.FIELDS))
        rows = {k: np.zeros(shape) for k in study.CASES}
        for v in rows.values():
            v[..., [1, 4]] = 0.1
        rows["lag"][..., 4] = 0.2
        rows["lag"][..., 1] = 0.4
        rows["lag"][:2, ..., 1] = 0.1
        rows["lag"][0, 1, :, 0] = 0.6
        outcome = study.summarize(rows)
        contrast = outcome["contrasts"]["lag"]
        self.assertAlmostEqual(contrast["reward"]["gain"], 0.6 / 24)
        self.assertAlmostEqual(contrast["history"]["gain"], 0.15)
        self.assertEqual(contrast["history"]["positive"], 10)
        self.assertEqual(contrast["history"]["negative"], 2)
        self.assertNotIn("p", contrast["history"])
        np.testing.assert_allclose(
            np.asarray(contrast["forced_saturation"]["blocks"]) + contrast["history"]["blocks"],
            contrast["saturation"]["blocks"],
        )
        self.assertIn("identical inputs", study.results(outcome))
        with self.assertRaisesRegex(ValueError, "matched"):
            study.summarize({"lag": rows["lag"]})
