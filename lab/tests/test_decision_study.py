"""Guards on the four comparisons, stored examples and independent decision measurements."""

import hashlib
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.attention import physics_choice
from lab.continual.decisions import audit, audit_results, confirm, selection, study
from lab.tests.test_attention_confirmation import fake


def panel():
    """Conventional runs stand in for all the methods. Only identity and metadata differ."""
    refs = physics_choice.scale_references()
    result = {"numpy": np.__version__, **study.settings(), "training": [], "times": [], "runs": []}
    for key, i in study.KEYS:
        method, model = study.CASES[key]
        digest = hashlib.sha256(f"{key}-{i}".encode()).hexdigest()
        data = hashlib.sha256(f"actions-{i}".encode()).hexdigest()
        for field in ("runs", "times", "training"):
            source = refs[field][model + ("/adaptive" if field == "runs" else ""), i]
            row = {**source, "case": key, "sha256": digest}
            if field == "training":
                row.update(data=data, method=method)
            result[field].append(row)
    return json.loads(json.dumps(result))


def fresh(protocol):
    raw = fake(protocol)
    samples = {}
    for fit in raw["training"]:
        if fit["role"] in protocol.shared_examples:
            fit["method"] = protocol.gpu[fit["role"]][0]
            fit["data"] = samples.setdefault(fit["init"], fit["data"])
    return raw


class SelectionTests(TestCase):
    def test_archive_validates_the_serialized_design_before_writing(self):
        sample = panel()
        key = case, i = study.KEYS[0]
        model = study.CASES[case][1]
        record = {**sample["training"][0], "case": model}
        timing = {**sample["times"][0], "case": model}
        with (
            TemporaryDirectory() as root,
            patch.object(study, "KEYS", (key,)),
            patch.object(study.physics_study, "read_fit", return_value=record),
        ):
            target = study.path(Path(root), case, i)
            target.parent.mkdir()
            target.with_suffix(".times.json").write_text(json.dumps(timing))
            output = Path(root) / "development.json"
            study.archive(Path(root), output, {key: sample["runs"][0]})
            saved = json.loads(output.read_text())
            self.assertEqual(saved["cases"], sample["cases"])
            for name in ("training", "runs", "times"):
                self.assertEqual(saved[name], sample[name][:1])

    def test_ranking_treats_failed_comparisons_and_individual_failures_separately(self):
        def contrasts():
            return {
                k: {
                    "first": 4,
                    "second": 4,
                    "minimum": 0.01,
                    "ordinary": 0.03,
                    "delayed": 0.02,
                    "losses": [],
                    "failures": [-1, 0, 0],
                }
                for k in selection.REFERENCES
            }

        case = "soft-medium-signed"
        self.assertEqual(selection.priority(case, contrasts()), (0, 0, 0, -0.02, case))
        for ref in selection.REFERENCES:
            for field, value in (("first", 3), ("second", 3), ("ordinary", 0), ("delayed", -1), ("minimum", 0)):
                d = contrasts()
                d[ref][field] = value
                self.assertEqual(selection.priority(case, d)[0], 1)
            d = contrasts()
            del d[ref]
            with self.assertRaises(ValueError):
                selection.priority(case, d)
        d = contrasts()
        d["zero"].update(losses=["arm", "polar"], failures=[1, -100, 1])
        self.assertEqual(selection.priority(case, d)[:3], (0, 2, 2))
        with self.assertRaises(ValueError):
            selection.priority("zero-medium-signed", d)

    def test_development_records_have_every_fit_and_same_labels(self):
        raw = panel()
        values, rows, case, eligible = selection.summarize(raw)
        self.assertFalse(eligible)
        self.assertEqual(len(values), 56)
        self.assertEqual(len(rows), 36)
        self.assertEqual(tuple(rows[case]), selection.REFERENCES)
        for ref in ("zero", "original"):
            self.assertEqual(rows[case][ref]["ordinary"], 0)
        for field, key, value in (
            ("training", "data", "a" * 64),
            ("training", "method", "pairs"),
            ("times", "case", ""),
            ("runs", "sha256", "c" * 64),
        ):
            with (
                self.subTest(field=field, key=key),
                patch.dict(raw[field][0], {key: value}),
                self.assertRaises(ValueError),
            ):
                selection.validate(raw)
        with patch.dict(raw["runs"][0]["trials"][0], proposals=4999), self.assertRaises(ValueError):
            selection.summarize(raw)
        raw["runs"].pop()
        with self.assertRaises(ValueError):
            selection.validate(raw)


class FreshTests(TestCase):
    def test_protected_test_is_disjoint_and_no_exploratory_promotion(self):
        for eligible in (True, False):
            p = confirm.Protocol("menus", "pairs-small-original", eligible)
            self.assertEqual(p.INITS, tuple(range(800, 812)))
            self.assertEqual([j for i in p.INITS for j in p.seeds(i)], list(range(110000, 110096)))
            self.assertEqual(p.PRIMARY, ("candidate", "control", "zero", "fixed8", "adaptive"))
            raw = fresh(p)
            summary = confirm.summarize(raw, p)
            self.assertEqual(summary["decision"]["promote"], eligible)
            self.assertEqual(len(summary["checks"]), 4)
            self.assertEqual(summary["comparisons"]["zero"]["main"]["positive"], 12)
            self.assertSetEqual(set(summary["labels"]), set(p.CASES))
            row = next(r for r in raw["runs"] if r["case"] == "candidate")
            next(v for v in row["trials"] if v["body"] == "quad")["crashes"] = 1
            self.assertFalse(confirm.summarize(raw, p)["decision"]["promote"])
        with self.assertRaises(ValueError):
            confirm.Protocol("menus", "zero-medium-signed", True)

    def test_identical_menu_samples_cannot_replace_the_original_control(self):
        p = confirm.Protocol("menus", "regret-small-attention", True)
        raw = fresh(p)
        records = {r["role"]: r for r in raw["training"] if r["init"] == p.INITS[0]}
        for role, field, value in [
            ("zero", "data", "8" * 64),
            ("control", "data", records["zero"]["data"]),
            ("candidate", "method", "pairs"),
            ("control", "method", "zero"),
            ("candidate", "sha256", records["control"]["sha256"]),
        ]:
            with patch.dict(records[role], {field: value}), self.assertRaises(ValueError):
                confirm.summarize(raw, p)


class DecisionAuditTests(TestCase):
    def test_best_rate_excludes_all_tied_sets_only_when_requested(self):
        self.assertAlmostEqual(audit_results.best_when_different(0.5, 0.25), 1 / 3)
        self.assertAlmostEqual(audit_results.best_when_different(0.25, 0.25), 0)
        self.assertIsNone(audit_results.best_when_different(1, 1))

    def test_same_driver_history_and_actual_best_for_every_observer(self):
        p = confirm.Protocol("menus", "effects-small-attention", True)
        archive = fresh(p)
        files, drivers = audit_results.references(archive, p)
        cfg = audit.settings("fresh", p)
        n = len(cfg["observers"])
        records = []
        for model, i, body in audit.keys(cfg):
            rows = []
            for field in ("trials", "delayed"):
                digest = audit.fingerprint([v for v in drivers[model, i][field] if v["body"] == body])
                common = np.zeros((len(audit.CHECKS), len(audit.COMMON)))
                scores = np.zeros((len(audit.CHECKS), n, len(audit.SCORES)))
                common[:, 0] = 0.5
                scores[:, :, audit.SCORES.index("menu_regret")] = np.arange(n) * 0.01
                scores[:, :, audit.SCORES.index("realized")] = 0.5 - np.arange(n) * 0.01
                scores[:, :, audit.SCORES.index("no_failure_regret")] = np.arange(n) * 0.01
                rows.append([digest, common.tolist(), scores.tolist()])
            records.append(
                {
                    "phase": "fresh",
                    "model": model,
                    "init": i,
                    "body": body,
                    "seeds": list(p.seeds(i)),
                    "sha256": {k: files[k + "-" + model, i] for k in cfg["observers"]},
                    "rows": rows,
                }
            )
        raw = json.loads(json.dumps({**cfg, "runs": records}))
        summary = audit_results.summarize(raw, archive, p)
        self.assertIn("10,752", audit_results.report(summary))
        self.assertIn(
            "All seven | 0.020000 | 0.000000 | -0.020000 | 12/12 | 0.00% | 0.00%",
            audit_results.endpoint_test(summary)[-1],
        )
        subset = deepcopy(summary)
        subset[1]["failure"][:, :, 0] = 0.5
        subset[1]["no_failure_regret"][:, :, 0, ..., 2] *= 0.25
        lines = audit_results.endpoint_test(subset)
        self.assertIn("50.00% | 75.00%", lines[-8])
        self.assertIn("7.14% | 10.71%", lines[-1])
        for observer, width in product(cfg["observers"], (19, 21)):
            observed = audit_results.by_fit(summary, "menu_regret", observer, width=width)
            np.testing.assert_allclose(observed, np.full(12, cfg["observers"].index(observer) * 0.01))
        self.assertEqual(audit_results.interval(summary, "zero", "effects")["wins"], 12)
        for change in ("trajectory", "observations", "identity", "ranking", "ties"):
            wrong = deepcopy(raw)
            row = wrong["runs"][0]
            if change == "trajectory":
                row["rows"][0][0] = "a" * 64
            elif change == "observations":
                row["rows"][1][2][0][2][0] = 0.45
            elif change == "identity":
                row["sha256"]["zero"] = row["sha256"]["effects"]
            elif change == "ties":
                row["rows"][0][1][0][audit.COMMON.index("flat")] = 0.25
            else:
                row["rows"][0][2][1][0][2] = np.nan
            with self.assertRaises(ValueError):
                audit_results.summarize(wrong, archive, p)
