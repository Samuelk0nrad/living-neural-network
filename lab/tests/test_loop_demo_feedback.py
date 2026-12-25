"""Replay the first two published Long Changing slider starts without selecting a new one."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from lab.continual import ring
from lab.continual.loop import (
    demo_feedback,
    duration,
    frequency_fixed,
    guards,
    preference,
)
from lab.watch.experiment import Experiment


class PairedFeedback(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = duration.model("long_changing", 1240)
        cls.seed = 1120000
        cls.trace = demo_feedback.audit(cls.net, cls.seed)

    def test_exact_offline_ticks_and_fixed_file_endpoint(self):
        study = frequency_fixed.STUDY
        target = study.cases.index("long_changing")
        with np.load(study.file, allow_pickle=False) as data:
            late = data["goals"][target, 0, :2, ring.FAMILIES.index("slide"), guards.GOALS.index("reversal")]
        for offset, trace in enumerate((self.trace, demo_feedback.audit(self.net, self.seed + 1))):
            with self.subTest(offset=offset):
                seed = self.seed + offset
                self.assertEqual(study.starts[0, offset], seed)
                expected = preference.reversal_traces(self.net, "long_changing", seed, "slide")
                np.testing.assert_array_equal(trace.scores, expected)
                np.testing.assert_array_equal(trace.late, preference.windows(expected)[:, -1])
                self.assertEqual(trace.late[0], late[offset])
                self.assertEqual(
                    trace.first_ms,
                    {"feedback": 10040, "memory": 10040, "command": 10040, "observation": 10080},
                )
                np.testing.assert_array_equal(*trace.scores[:, :502])
                np.testing.assert_array_equal(*trace.observations[:, :252])
                np.testing.assert_array_equal(*trace.commands[:, :251])
                self.assertTrue((trace.memory_rms[:251] == 0).all())

    def test_live_actions_inputs_and_displayed_scores(self):
        run = Experiment(model="r12-long-changing", body="hidden-slide", seed=self.seed, reference="previous")
        run.start()
        frames = [run.step() for _ in range(run.steps)]
        for i, key in enumerate(("model", "reference")):
            steps = [frame[key] for frame in frames]
            commands = [s[k] for s in steps for k in ("firstAction", "action")]
            rewards = [s[k] for s in steps for k in ("firstReward", "feedback")]
            np.testing.assert_array_equal(self.trace.commands[i], commands)
            np.testing.assert_array_equal(self.trace.observations[i, ::2], [s["readings"] for s in steps])
            np.testing.assert_array_equal(self.trace.feedback[i, 1:], np.asarray(rewards[:-1], np.float32))
            np.testing.assert_array_equal(self.trace.scores[i].reshape(-1, 4).mean(1), [s["reward"] for s in steps])
            self.assertEqual(self.trace.mean[i], steps[-1]["mean"])
            self.assertEqual(self.trace.late[i], steps[-1]["late"])

    def test_restart_and_truthful_control(self):
        replay = demo_feedback.audit(self.net, self.seed)
        for key, data in vars(self.trace).items():
            np.testing.assert_array_equal(data, getattr(replay, key))
        control = demo_feedback.audit(self.net, self.seed, previous=False)
        self.assertTrue(all(v is None for v in control.first_ms.values()))
        for key in ("scores", "feedback", "observations", "commands"):
            for row in getattr(control, key):
                np.testing.assert_array_equal(row, getattr(self.trace, key)[0])

    def test_audit_does_not_assume_a_successful_response(self):
        fields = ("mix", "mix_bias", "read", "read_bias")
        zero = replace(self.net, **{k: np.zeros_like(getattr(self.net, k)) for k in fields})
        trace = demo_feedback.audit(zero, self.seed)
        self.assertEqual(trace.first_ms, {"feedback": 10040, "memory": None, "command": None, "observation": None})
        np.testing.assert_array_equal(*trace.scores)

    def test_reject_early_leaks_and_mismatched_true_rewards(self):
        for key, index in (
            ("feedback", (1, 250)),
            ("memory_rms", 250),
            ("commands", (1, 250, 0)),
            ("observations", (1, 251, 0)),
            ("scores", (1, 501)),
            ("feedback", (0, 490)),
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                changed = getattr(self.trace, key).copy()
                changed[index] += 0.25
                replace(self.trace, **{key: changed}).check(previous=True)
