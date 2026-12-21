"""Verify the long-visit training controls without an optimizer run."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.attention import (
    horizon,
    horizon_results,
    motion,
    retrieval,
    streams,
    trust,
)


class HorizonTests(unittest.TestCase):
    def test_visit_budget_and_identical_examples(self):
        self.assertEqual(horizon.VISITS * horizon.LENGTH // 4, 32768)
        self.assertEqual(horizon.VISITS * horizon.LENGTH + 3 * motion.NUM_FORKS, 229376)
        self.assertEqual(8 * motion.NUM_FORKS // 32, motion.UPDATES)
        raw = streams.labelled(340, 2, 8, horizon.LENGTH)
        digest = horizon._digest(raw)
        longest, commands, labels = streams.pack(raw, 128)
        valid = longest[:, :-1, -1].sum(axis=1).reshape(8, 64)
        expected = np.minimum(128, np.arange(3, 256, 4))
        np.testing.assert_array_equal(valid, np.tile(expected, (8, 1)))
        self.assertEqual(np.mean(valid == 128), 0.5)
        for h in (8, 32):
            packed, actions, targets = streams.pack(raw, h)
            np.testing.assert_array_equal(packed, longest[:, -h - 1 :])
            np.testing.assert_array_equal(actions, commands)
            np.testing.assert_array_equal(targets, labels)
        self.assertEqual(horizon._digest(raw), digest)

    def test_equal_starts_and_forecasts_before_history_limits(self):
        rng = np.random.default_rng(340)
        past = rng.normal(size=(128, 5))
        plans = rng.normal(size=(3, 2, 2))
        for init in range(340, 346):
            net = horizon.model(init, "original")
            self.assertEqual(horizon._digest(net.weights), horizon._digest(motion.model(init, "original").weights))
            starts = set()
            for mode in horizon.MODES:
                for h in horizon.HISTORIES:
                    net = horizon.model(init, f"{mode}-{h}")
                    starts.add(horizon._digest(net.weights))
                    self.assertEqual((net.history, net.reward_window), (h, 8))
                    self.assertEqual(sum(w.size for w in net.weights), 4073)
                    mask = np.arange(h) >= h - 7
                    steps = net.dynamics.rollout(past[-h:], plans, valid=mask)
                    if h == 8:
                        reference = steps
                    else:
                        np.testing.assert_allclose(steps, reference, rtol=0, atol=1e-14)
            self.assertEqual(len(starts), 1)

    def test_oldest_motion_matters_but_older_reward_records_do_not(self):
        raw = streams.labelled(340, 2, 8, horizon.LENGTH)
        packed, actions, labels = streams.pack(raw, 128, rows=[0, 32, 63])
        motors, sensors = actions.shape[-1], labels.shape[-1] - 1
        split = motors + sensors
        altered = packed.copy()
        altered[:, :-9, split:-1] += 5  # Keep the transition validity flags.
        motion_only = packed.copy()
        motion_only[1:, 0, motors:split] += 1
        for mode in horizon.MODES:
            net = horizon.model(340, f"{mode}-128")
            objective = retrieval.Objective(net, 60)
            loss, gradients = objective.loss_and_gradients(packed, actions, labels)
            changed, grads = objective.loss_and_gradients(altered, actions, labels)
            self.assertEqual(loss, changed)
            for left, right in zip(gradients, grads, strict=True):
                np.testing.assert_array_equal(left, right)
            other, _ = objective.loss_and_gradients(motion_only, actions, labels)
            self.assertGreater(abs(loss - other), 1e-12)

    def test_runner_freezes_reloaded_parameters_and_checks_seeds(self):
        case = "attention-128"
        net = horizon.model(340, case)
        with (
            TemporaryDirectory() as directory,
            patch.object(horizon, "fit", return_value=(net, motion.UPDATES)) as fit,
            patch.object(horizon.control_selection, "assess", return_value={}) as assess,
        ):
            folder = Path(directory)
            with self.assertRaises(ValueError):
                horizon.measure(346, case, folder)
            fit.assert_not_called()
            record = horizon.measure(340, case, folder)
            loaded, ticks, mode, seeds = assess.call_args.args
            self.assertTrue(all(not w.flags.writeable for w in loaded.weights))
            self.assertEqual((loaded.history, loaded.reward_window, loaded.penalty), (128, 8, 0.001))
            self.assertEqual((ticks, mode, list(seeds)), (4, "radius-square", list(range(44000, 44004))))
            self.assertEqual((record["parameters"], record["updates"]), (4073, 8192))
            path = motion.checkpoint(folder, case, 340)
            with self.assertRaises(ValueError):
                horizon.load(path, "attention-32")

    def test_decision_requires_all_four_comparisons_and_both_timings(self):
        def good():
            return {
                "ordinary": 0.1,
                "delayed": 0.2,
                "minimum": 0.01,
                "first": 4,
                "second": 4,
                "failures": [0, 0, 0],
                "losses": [],
            }

        direct = {k: {ref: good() for ref in refs} for k, refs in horizon_results.MATCHES.items()}
        controls = {k: {ref: good() for ref in trust.REFERENCE} for k in horizon.CASES}
        choose = horizon_results.choose
        self.assertEqual(choose(controls, direct), "attention-128")
        controls["attention-128"]["fixed8"]["losses"] = ["arm"]
        self.assertEqual(choose(controls, direct), "signed-128")
        controls["attention-128"]["fixed8"]["first"] = 3
        for rows in (controls, direct):
            for entry in rows["signed-128"].values():
                for key in ("ordinary", "delayed", "minimum", "first", "second"):
                    original = entry[key]
                    entry[key] = 3 if key in ("first", "second") else 0
                    self.assertIsNone(choose(controls, direct))
                    entry[key] = original
        direct["signed-128"].pop("signed-32")
        with self.assertRaises(ValueError):
            choose(controls, direct)


class HorizonRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(horizon.SOURCE.read_text())

    def test_raw_scores_and_all_history_comparisons(self):
        values, _, direct, _ = horizon_results.summarize(self.raw)
        self.assertEqual(horizon_results.report(self.raw), horizon_results.OUTPUT.read_text())
        self.assertEqual(len(self.raw["runs"]), 42)
        for case in horizon.CASES:
            rows = [r for r in self.raw["runs"] if r["case"] == case]
            self.assertEqual([r["init"] for r in rows], list(range(340, 346)))
            for visits, key in (("trials", "main"), ("delayed", "delayed")):
                scores = np.array([[t["mean"] for t in r[visits]] for r in rows])
                self.assertEqual(scores.shape, (6, 28))
                np.testing.assert_array_equal(values[case][key], scores.mean(axis=1))
                failures = [
                    sum(t["crashes"] for r in rows for t in r[visits] if t["body"] == b)
                    for b in ("raw_drone", "cartpole", "quad")
                ]
                np.testing.assert_array_equal(values[case][visits + "_failures"], failures)
        for k, refs in direct.items():
            for ref, contrast in refs.items():
                changes = []
                for timing, wins in (("trials", "first"), ("delayed", "second")):
                    case_scores, ref_scores = [
                        np.array([[t["mean"] for t in r[timing]] for r in self.raw["runs"] if r["case"] == case])
                        for case in (k, ref)
                    ]
                    delta = (case_scores - ref_scores).reshape(6, 7, 4)
                    changes.append(delta.mean(axis=(0, 2)))
                    self.assertEqual(contrast[wins], (delta.mean(axis=(1, 2)) > 0).sum())
                combined = np.mean(changes, axis=0)
                self.assertAlmostEqual(contrast["minimum"], min(np.delete(combined, i).mean() for i in range(7)))

    def test_reject_unmatched_data_checkpoints_and_budgets(self):
        for issue in ("visit", "initial", "checksum", "params", "budget", "missing", "seed", "cost"):
            with self.subTest(issue=issue):
                raw = {**self.raw, "runs": list(self.raw["runs"])}
                row = raw["runs"][-1] = deepcopy(raw["runs"][-1])
                if issue == "visit":
                    row["layout_sha256"][0] = "0" * 64
                elif issue == "initial":
                    row["initial_sha256"] = "0" * 64
                elif issue == "checksum":
                    row["sha256"] = raw["runs"][0]["sha256"]
                elif issue == "params":
                    row["parameters"] += 1
                elif issue == "budget":
                    row["updates"] -= 1
                elif issue == "missing":
                    raw["runs"].pop()
                elif issue == "seed":
                    row["delayed"][0]["seed"] += 1
                else:
                    row["training_cpu_s"] = float("nan")
                with self.assertRaises(ValueError):
                    horizon_results.summarize(raw)
