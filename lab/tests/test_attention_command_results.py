"""Reproduce the command audit from the compact records without trained weights."""

import json
import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lab.continual.attention import command_results as results
from lab.continual.attention import command_study as study


class CommandResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(study.SOURCE.read_text())
        cls.data = results.summarize(cls.raw)

    def test_schedule_and_whole_fit_scores(self):
        self.assertEqual(self.raw["menus_per_cell"], 128)
        self.assertEqual(self.raw["inits"], list(range(340, 346)))
        self.assertEqual([study.seed(i) for i in self.raw["inits"]], list(range(84000, 84006)))
        with self.assertRaises(ValueError):
            study.seed(346)
        self.assertEqual(len(self.data), 8)
        self.assertEqual(len(self.raw["runs"]), 48)
        self.assertEqual(len(self.raw["cells"]), 32)
        for case in self.data:
            runs = [r for r in self.raw["runs"] if r["case"] == case]
            self.assertEqual([r["seed"] for r in runs], list(range(84000, 84006)))
            for j, key in enumerate(self.raw["metrics"]):
                direct = [r["summary"][j] for r in runs]
                np.testing.assert_allclose(results.scores(self.data, case, key), direct, rtol=0, atol=1e-14)
        self.assertEqual(results.report(self.raw), results.OUTPUT.read_text())

    def test_fit_pairing_and_pooling(self):
        for case in self.data:
            held = results.scores(self.data, case, "motion_rmse", history="held4", delay_ms=40)
            runs = [r for r in self.raw["runs"] if r["case"] == case]
            for score, run in zip(held, runs, strict=True):
                subset = [
                    row[self.raw["metrics"].index("motion_rmse")]
                    for cell, row in zip(self.raw["cells"], run["rows"], strict=True)
                    if cell[1:3] == ["held4", 40]
                ]
                self.assertEqual(len(subset), 8)
                self.assertAlmostEqual(score, (sum(v * v for v in subset) / len(subset)) ** 0.5)
                self.assertGreater(score, np.mean(subset))
            self.assertTrue(
                np.all(
                    results.scores(self.data, case, coordinates="centered")
                    < results.scores(self.data, case, coordinates="original")
                )
            )
        with self.assertRaises(ValueError):
            results.scores(self.data, "fixed8", prefix=16)
        with self.assertRaises(ValueError):
            results.scores(self.data, "fixed8", unknown=1)
        paired = results.scores(self.data, "attention") - results.scores(self.data, "local")
        self.assertEqual((paired < 0).sum(), 2)
        exhaustive = np.array(list(product(paired, repeat=6))).mean(1)
        lo, hi = np.percentile(exhaustive, [2.5, 97.5])
        self.assertIn(f"{paired.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]", results.OUTPUT.read_text())

    def test_runner_places_unordered_cells_in_the_declared_order_and_freezes_weights(self):
        record = self.raw["runs"][-1]
        meta = {k: v for k, v in record.items() if k not in ("seed", "summary", "rows")}
        net = SimpleNamespace(weights=[np.zeros(1)])
        cells = [
            {
                "menus": 128,
                **dict(zip(study.audit.GROUPS, cell, strict=True)),
                **dict(zip(study.METRICS, values, strict=True)),
            }
            for cell, values in zip(study.CELLS, record["rows"], strict=True)
        ]
        measured = {
            "cells": cells[::-1],
            "summary": {"menus": 4096, **dict(zip(study.METRICS, record["summary"], strict=True))},
            "seed": 84005,
        }
        with (
            patch.object(study.trust, "base_file", return_value="verified"),
            patch.object(study.screen, "estimator", return_value=(net, meta)) as load,
            patch.object(study.audit, "measure", return_value=measured) as audit,
        ):
            self.assertEqual(study.measure("stationary", 345), record)
            self.assertFalse(net.weights[0].flags.writeable)
            load.assert_called_once_with("verified", 345, "stationary", study.fit.OUTPUT)
            audit.assert_called_once_with(net, 84005)
            cells[0]["menus"] = 127
            with self.assertRaises(ValueError):
                study.measure("stationary", 345)

    def test_reject_incomplete_or_unpaired_data(self):
        for fault in ("schedule", "pair", "seed", "source", "weights", "missing", "nan", "rank", "summary", "motion"):
            with self.subTest(fault=fault):
                raw = {**self.raw, "runs": list(self.raw["runs"])}
                run = raw["runs"][-1] = deepcopy(raw["runs"][-1])
                if fault == "schedule":
                    raw["cells"] = raw["cells"][::-1]
                elif fault == "pair":
                    run["init"] -= 1
                elif fault == "seed":
                    run["seed"] -= 1
                elif fault in ("source", "weights"):
                    run[fault] = "0" * 64
                elif fault == "missing":
                    run["rows"].pop()
                elif fault == "nan":
                    run["rows"][0][0] = float("nan")
                elif fault == "rank":
                    run["rows"][0][study.METRICS.index("rank")] = 1.01
                elif fault == "summary":
                    run["summary"][0] += 0.01
                elif fault == "motion":
                    # Preserve every aggregate and break only the pairing of physical states.
                    a, b = run["rows"][0], run["rows"][-1]
                    a[0], b[0] = b[0], a[0]
                with self.assertRaises(ValueError):
                    results.summarize(raw)

    def test_reject_changed_outcomes_shared_across_estimators(self):
        raw = deepcopy(self.raw)
        j = study.METRICS.index("zero_regret")
        for run in raw["runs"]:
            a, b = run["rows"][0], run["rows"][2]
            a[j], b[j] = b[j], a[j]
        with self.assertRaisesRegex(ValueError, "Relabeling"):
            results.summarize(raw)
