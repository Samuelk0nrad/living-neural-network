"""Audit normalization and sensor expansion on synthetic measurements without running a policy."""

import json
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import latency_selection, ring, selection, transfer_check
from lab.continual.attention import (
    choice,
    dashboard,
    density,
    physics_choice,
    screen,
    trust,
)
from lab.continual.attention import density_choice as study
from lab.tests.test_attention_scale_choice import digest, synthetic


def cpu_record(case, init):
    draws = latency_selection.seeds(init)
    visits = [
        {
            "seed": i,
            "body": b,
            "mean": 0.0,
            "early": 0.0,
            "late": 0.0,
            "crashes": 0,
            "proposals": 5000,
            "decisions": 250,
        }
        for b, i in product(screen.trials.BODIES, draws)
    ]
    return {
        "case": case,
        "init": init,
        "trials": visits,
        "delayed": deepcopy(visits),
        "goals": [
            {"seed": i, "family": f, "center": 0.0, "ring": 0.0, "cross": 0.0, "reversal": 0.0}
            for f, i in product(ring.FAMILIES, draws)
        ],
        "moving": [{"seed": i, "score": 0.0, "cross": 0.0} for i in draws],
    }


def archive(full, times):
    raw = {"numpy": np.__version__, **json.loads(json.dumps(density.settings()))}
    for field, records in (("training", full["training"]), ("times", times), ("runs", full["runs"])):
        old = {(r["case"], r["init"]): r for r in records}
        raw[field] = []
        for case, init in density.KEYS:
            layout, rule, mode = density.CASES[case]
            model = f"small-{mode}" + ("/adaptive" if field == "runs" else "")
            row = {**old[model, init], "case": case}
            if not density.baseline(case):
                row["sha256"] = digest(case, init)
            if field == "training":
                row["parameters"] = density.PARAMETERS[case]
                row["powers"] = {"sqrt": [0.5], "mean": [1.0], "scalar": [0.8], "features": [0.25, 1.5] * 12}[rule]
                if layout == "expanded":
                    row["data"] = digest(layout, init)
            raw[field].append(deepcopy(row))
    return raw


class DensityChoiceTests(unittest.TestCase):
    def setUp(self):
        cpu = [cpu_record(k, i) for k, i in product(trust.REFERENCE, selection.INITS)]
        source = self.enterContext(patch.object(screen, "SOURCE"))
        source.read_text.return_value = json.dumps({"runs": cpu})
        values = choice.measurements(cpu, trust.REFERENCE, latency_selection.seeds)
        self.enterContext(patch.object(choice, "summarize", return_value=(values, {}, None)))
        full, timings = synthetic()
        self.enterContext(patch.object(physics_choice, "_scale_archive", return_value=(full, timings)))
        self.raw = archive(full, timings)

    def test_grid_dashboard_and_separate_comparisons(self):
        summary = study.summarize(self.raw)
        values, rows, winner = summary
        self.assertIsNone(winner)
        self.assertEqual(len(values), 26)
        self.assertEqual(set(values), set(study.NAMES))
        self.assertEqual(len(rows), 21)
        self.assertEqual(len(study.NORMALIZATION), 18)
        self.assertEqual(len(study.EXPANSION), 12)
        board = dashboard.development(summary, study.NAMES, study.PARAMETERS)
        for case, (layout, rule, mode) in density.CASES.items():
            baseline = f"standard-sqrt-{mode}"
            if case == baseline:
                self.assertNotIn(case, rows)
            else:
                self.assertEqual(set(rows[case]), {"fixed8", "adaptive", baseline})
            base = 4058 if mode == "original" else 4073
            self.assertEqual(board["rows"][case]["weights"], base + {"scalar": 1, "features": 24}.get(rule, 0))
            if rule != "sqrt":
                self.assertEqual(study.NORMALIZATION[case], f"{layout}-sqrt-{mode}")
            if layout == "expanded":
                self.assertEqual(study.EXPANSION[case], f"standard-{rule}-{mode}")
        report = study.report(self.raw)
        self.assertIn("No setting passed", report)
        self.assertIn("0 of 18", report)
        self.assertIn("0 of 12", report)
        self.assertIn("0.2500 to 1.5000", report)

    def test_attribution_does_not_determine_nomination(self):
        # All three improve equally. The lexical winner gains nothing over either diagnostic control.
        candidate = "expanded-mean-original"
        for row in self.raw["runs"]:
            if row["case"] in (candidate, "standard-mean-original", "expanded-sqrt-original"):
                for field in ("trials", "delayed"):
                    for t in row[field]:
                        t["mean"] = 0.25
        values, rows, winner = study.summarize(self.raw)
        self.assertEqual(winner, candidate)
        self.assertEqual(winner, study.choose(rows))
        for matches in (study.NORMALIZATION, study.EXPANSION):
            self.assertFalse(physics_choice.passed(study.diagnostics(values, matches)[candidate]))
        report = study.report(self.raw)
        self.assertIn(f"**Nominate {study.NAMES[candidate]}", report)
        for factor in ("normalization", "expansion"):
            self.assertIn(f"failed the separate {factor} check", report)
        # Lower the two controls. The direct changes now pass while the candidate ties both CPU references.
        for row in self.raw["runs"]:
            if row["case"] in (candidate, "standard-mean-original", "expanded-sqrt-original"):
                for field in ("trials", "delayed"):
                    for t in row[field]:
                        t["mean"] -= 0.25 if row["case"] == candidate else 0.5
        values, _, winner = study.summarize(self.raw)
        self.assertIsNone(winner)
        for matches in (study.NORMALIZATION, study.EXPANSION):
            self.assertTrue(physics_choice.passed(study.diagnostics(values, matches)[candidate]))

    def test_reject_tampered_controls_counts_powers_and_costs(self):
        for field in ("training", "times", "runs"):
            for bad in (self.raw[field][:-1], self.raw[field][::-1]):
                with self.assertRaises(ValueError):
                    study.validate({**self.raw, field: bad})
        for field, case, changes in (
            ("training", "standard-sqrt-original", {"losses": [0.5] * 8}),
            ("times", "standard-sqrt-attention", {"train_s": 0.6}),
            ("runs", "standard-sqrt-signed", {"goals": []}),
            ("training", "expanded-sqrt-signed", {"powers": [1.0]}),
            ("training", "expanded-mean-original", {"powers": [0.5]}),
            ("training", "standard-scalar-attention", {"powers": [np.nan]}),
            ("training", "standard-features-signed", {"powers": [1.0]}),
            ("training", "expanded-features-attention", {"parameters": 4073}),
            ("training", "standard-scalar-original", {"data": digest("wrong")}),
            ("training", "expanded-sqrt-original", {"data": digest(1, 340)}),
            ("times", "expanded-scalar-original", {"device": "another GPU"}),
            ("runs", "standard-mean-original", {"sha256": digest("wrong")}),
        ):
            records = self.raw[field].copy()
            i = density.KEYS.index((case, 340))
            records[i] = {**records[i], **changes}
            with self.subTest(field=field, case=case, changed=changes), self.assertRaises(ValueError):
                study.validate({**self.raw, field: records})
        for row in self.raw["training"]:
            if row["case"].startswith("expanded-") and row["init"] == 341:
                row["data"] = digest("expanded", 340)
        with self.assertRaisesRegex(ValueError, "Repeated inputs"):
            study.validate(self.raw)

    def test_correct_pairing_budget_and_local_verification(self):
        with patch.object(density, "verify_files") as verify:
            study.validate(self.raw, Path("new"), Path("old"))
            verify.assert_called_once_with(Path("new"), Path("old"), self.raw)
        run = self.raw["runs"][-1]
        for key in ("moving", "goals", "trials", "delayed"):
            run[key][0]["seed"] += 1
            with self.assertRaises(ValueError):
                study.summarize(self.raw)
            run[key][0]["seed"] -= 1
        run["delayed"][0]["proposals"] -= 1
        with self.assertRaisesRegex(ValueError, "budget"):
            study.summarize(self.raw)


@unittest.skipUnless(density.SOURCE.is_file(), "The sensor-count archive is still being collected")
class ArchivedDensityTests(unittest.TestCase):
    def test_report_and_independent_means_and_failures(self):
        raw = json.loads(density.SOURCE.read_text())
        self.assertEqual(study.report(raw), study.OUTPUT.read_text())
        values, rows, candidate = study.summarize(raw)
        self.assertEqual(candidate, study.choose(rows))
        for case in density.CASES:
            runs = [r for r in raw["runs"] if r["case"] == case]
            for field, score in (("trials", "main"), ("delayed", "delayed")):
                direct = [sum(t["mean"] for t in r[field]) / 28 for r in runs]
                np.testing.assert_allclose(values[case][score], direct, rtol=0, atol=1e-14)
                failures = [
                    sum(t["crashes"] for r in runs for t in r[field] if t["body"] == b) for b in transfer_check.FAILURES
                ]
                np.testing.assert_array_equal(values[case][field + "_failures"], failures)
