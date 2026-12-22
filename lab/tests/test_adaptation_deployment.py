"""The deployment diagnostic changes only feedback handling, sharing every trained parameter."""

import json
from itertools import product
from unittest import TestCase

import numpy as np

from lab.continual.adaptation import deployment as frozen
from lab.continual.adaptation import live_files, model, study
from lab.continual.decisions import audit


class DeploymentTests(TestCase):
    def test_reverse_factorial_and_fresh_starts(self):
        p = frozen.P
        self.assertEqual(p.INITS, frozen.TRAIN.INITS)
        cases = {frozen.setting(k) for k in frozen.RULES if k != "prior"}
        self.assertEqual(
            cases,
            {
                (variant, penalty, width, held)
                for variant, penalty, (width, held) in product(
                    ("ridge", "full-slope"), (0.001, 0.01), ((8, 0), (16, 2))
                )
            },
        )
        self.assertEqual(frozen.setting("original"), ("full-slope", 0.001, 16, 2))
        self.assertEqual(frozen.setting("trained"), ("ridge", 0.01, 8, 0))
        cfg = frozen.settings()
        self.assertEqual(list(np.ravel(cfg["seeds"])), list(range(160000, 160096)))
        self.assertEqual(cfg["bodies"], p.BODIES)
        for _, (_, start, _), _ in study.COHORTS.values():
            self.assertFalse(set(range(start, start + 96)) & set(np.ravel(cfg["seeds"])))

    def test_same_network_and_ignoring_reward_is_independent_of_feedback(self):
        net = live_files.load("r9-original")
        rng = np.random.default_rng(92)
        past = rng.standard_normal((8, 7))
        memory = rng.standard_normal((18, 7))
        memory[:, -1] = 1
        query = rng.standard_normal((19, 5))
        baseline = net.score(query, net.adjust(memory, past))
        for key, source in frozen.RULES.items():
            copy = frozen.configure(net, key)
            self.assertEqual(copy.history, 8)
            self.assertEqual(copy.reward_window, copy.window + copy.held)
            self.assertTrue(
                all(x is y and not x.flags.writeable for x, y in zip(copy.weights, net.weights, strict=True))
            )
            fit = copy.adjust(memory[-copy.reward_window :], past)
            scores = copy.score(query, fit)
            if source is not None:
                training = model.CASES[source]
                self.assertEqual(
                    (copy.penalty, copy.held != 0, copy.variant == "full-slope"),
                    (training.ridge, training.window, training.slope),
                )
            if key == "original":
                np.testing.assert_array_equal(scores, baseline)
            if key == "prior":
                np.testing.assert_array_equal(scores, net._features(query, fit[-1])[0])
                other = memory.copy()
                other[:, -2] *= -1
                np.testing.assert_array_equal(copy.score(query, copy.adjust(other, past)), scores)
                self.assertFalse(np.allclose(net.score(query, net.adjust(other, past)), baseline))
        np.testing.assert_array_equal(net.score(query, net.adjust(memory, past)), baseline)

    def test_reports_require_the_original_weights_and_feedback_invariance(self):
        summary = frozen.publish(check=True)
        for part, count in (("fresh", 7), ("extra", 4)):
            self.assertEqual(len(summary[part]["scores"]["original"]["body"]), count)
        self.assertEqual(set(summary["tests"]), {"trained", "prior"})
        doc = json.loads(frozen.SOURCE.read_text())
        self.assertEqual(len(doc["runs"]), 108)
        self.assertEqual(len(doc["choices"]["runs"]), 132)
        row = next(r for r in doc["runs"] if r["case"] == "prior")
        digest = row["sha256"]
        row["sha256"] = doc["runs"][1]["sha256"]
        with self.assertRaisesRegex(ValueError, "same Original"):
            frozen.measurements(doc)
        row["sha256"] = digest
        row["goals"][0]["ring"] /= 2
        if row["goals"][0]["ring"] == 0:
            row["goals"][0]["ring"] = 0.5
        with self.assertRaisesRegex(ValueError, "Feedback changed"):
            frozen.measurements(doc)
        row["goals"][0]["ring"] = row["goals"][0]["cross"]
        doc["choices"]["runs"][0]["rows"][1][2][0][1][audit.SCORES.index("motion_mse")] += 0.01
        with self.assertRaisesRegex(ValueError, "changed a movement"):
            frozen.measurements(doc)
