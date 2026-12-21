"""Confirm that a change in the reward prior alone reproduces full sensor replication."""

import json
from unittest import TestCase

import numpy as np

from lab.continual.attention import redundancy as study
from lab.continual.attention import redundancy_results as results
from lab.continual.attention import scale


class CopyTests(TestCase):
    def test_isolate_prior_for_each_movement_type_and_with_partial_history(self):
        for mode in scale.MODES:
            net = scale.model(340, "small-" + mode)
            net.penalty = 0.001
            net.held, net.window, net.reward_window = 2, 16, 18
            models = study.observers(net)
            rng = np.random.default_rng(42)
            for length in (4, 27):
                seen = rng.uniform(-1, 1, (length + 1, 7))
                actions = rng.uniform(-1, 1, (length, 3))
                menu = rng.uniform(-1, 1, (19, 3))
                motion, score = study.estimate(net, seen, actions, menu)
                for k in study.COPIES:
                    expanded = np.column_stack((np.tile(seen[:, :-1], k), seen[:, -1]))
                    predicted, values = study.estimate(net, expanded, actions, menu)
                    scaled = study.estimate(models["scale", k], seen, actions, menu)[1]
                    restored = study.estimate(models["undo", k], expanded, actions, menu)[1]
                    np.testing.assert_allclose(predicted, np.tile(motion, k), atol=1e-12, rtol=0)
                    np.testing.assert_allclose(values, scaled, atol=1e-8, rtol=0)
                    np.testing.assert_allclose(score, restored, atol=1e-8, rtol=0)

    def test_all_recordings_match_and_permutation_changes_no_actions(self):
        raw = json.loads(study.SOURCE.read_text())
        controls, changes = results.arrays(raw)
        self.assertEqual(len(controls["seed"]), 1344)
        np.testing.assert_array_equal(controls["original"], controls["chosen"])
        for c in changes.values():
            self.assertLess(float(c["movement"].max()), 1e-12)
            self.assertLess(float(c["restored"].max()), 1e-8)
            self.assertLess(float(c["scaled"].max()), 1e-8)
        self.assertEqual(results.compare(controls, changes[4])["top"], 317)
        self.assertEqual(results.OUTPUT.read_text(), results.report(raw))

    def test_reject_incomplete_or_unpaired_states(self):
        raw = json.loads(study.SOURCE.read_text())
        first = raw["runs"][0]
        for field, new in (("cells", first["cells"][:-1]), ("delay_ms", 40), ("sha256", "1" * 64), ("init", 0)):
            old = first[field]
            first[field] = new
            with self.assertRaises(ValueError):
                results.arrays(raw)
            first[field] = old
        first["cells"][0][1][0][0] = 22
        with self.assertRaises(ValueError):
            results.arrays(raw)

    def test_either_near_tie_removes_the_pair(self):
        base = {
            "regret": np.zeros(4),
            "random": np.ones(4),
            "original": np.zeros(4),
            "margin": np.array([0.5, 0.5, study.TIE, 0.0]),
        }
        copies = {"regret": np.ones(4), "chosen": np.ones(4), "margin": np.array([0.7, 0.0, 0.9, 0.0])}
        stats = results.compare(base, copies)
        self.assertEqual((stats["changed"], stats["top"], stats["strict"]), (4, 1, 1))
