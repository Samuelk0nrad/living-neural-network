"""Audit the information in paired command labels separately from the trained policy."""

import json
import unittest
from copy import deepcopy
from functools import partial

import numpy as np

from lab.continual import command_interval, control_selection
from lab.continual import pair_audit as audit
from lab.continual import pair_results as results
from lab.continual import replanning_audit as study


class PairAuditTests(unittest.TestCase):
    def test_loss_sign_and_ties(self):
        forecast = np.asarray([0, -0.5, 0.1, 0.2, 1e-12, 1.1e-12])
        outcome = np.asarray([1.0, -0.3, -0.5, 0.7, 0.9, 0.9])
        np.testing.assert_array_equal(results.regret(forecast, outcome), [1, 0, 0.5, 0, 0.9, 0])
        columns = np.asarray([[-0.1, 0.1, 0.2, 0.3], [0.2, 0, 0.05, 0.1]])
        estimates = results.predictions(columns)
        np.testing.assert_allclose(estimates["mixed"], [0.05, 0.125])
        np.testing.assert_allclose(estimates["long"], [0.2, 0.05])
        self.assertEqual(len({study.TAIL_OFFSET, *study.EXTRA_OFFSETS}), 4)

    def test_delay_is_on_motors_only_and_generated_feedback_is_at_endpoint(self):
        seed = audit.STARTS[0]
        body = audit.world("contact", seed, 2)
        original = study.world("contact", seed)
        prior = np.zeros(body.motors)
        for action in audit.commands(seed, body.motors):
            original.step(prior, ticks=2)
            expected = original.step(action, ticks=2)
            self.assertEqual(body.step(action, ticks=4), expected)
            np.testing.assert_array_equal(original.observation, body.observation)
            np.testing.assert_array_equal(body.pending, action)
            prior = action
        np.testing.assert_array_equal(audit.commands(seed, body.motors)[-1], prior)
        with self.assertRaisesRegex(ValueError, "reserved"):
            audit.trial("rover", study.STARTS[0], 0)

    def test_published_pair_replays_and_recording_matches_normal_controller(self):
        raw = json.loads(audit.SOURCE.read_text())
        record = next(r for r in raw["runs"] if r["body"] == "rover" and r["delay"] == 2)
        seed = record["seed"]
        self.assertEqual(record, audit.trial("rover", seed, 2))
        visit = command_interval.visit(
            study.load(study.PRIMARY),
            audit.world("rover", seed, 2),
            seed,
            study.TICKS,
            "budget",
            transform=partial(control_selection.transform, mode="radius-square"),
        )
        self.assertEqual(record["visit"], visit["mean"])

    def test_all_eight_reported_gains_use_only_the_four_source_columns(self):
        raw = json.loads(audit.SOURCE.read_text())
        records, passed = results.summarize(raw)
        self.assertEqual(results.report(records, passed), results.OUTPUT.read_text())
        n = 0
        for model in results.MODELS:
            for group, names in results.GROUPS.items():
                for delay in audit.DELAYS:
                    differences = []
                    for run in raw["runs"]:
                        if run["body"] not in names or run["delay"] != delay:
                            continue
                        for short, x, y, z, *checks in run["differences"]:
                            realized = checks[0] if model == "460" else checks[1]
                            mix = (short + (x + y + z) / 3) / 2
                            differences.append((int(mix > 1e-12) - int(short > 1e-12)) * realized)
                    self.assertEqual(len(differences), len(names) * 64 * 8)
                    gain = float(np.mean(differences))
                    self.assertAlmostEqual(records[model, group, delay]["gain"], gain)
                    n += int(gain > 0)
        self.assertEqual(n, passed)
        wrong = deepcopy(raw)
        wrong["columns"][3], wrong["columns"][4] = wrong["columns"][4], wrong["columns"][3]
        with self.assertRaisesRegex(ValueError, "pair design"):
            results.summarize(wrong)
        raw["runs"][-1]["differences"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "pair outcomes"):
            results.summarize(raw)
