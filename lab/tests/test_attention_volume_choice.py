"""Exercise the volume decision, input hashes and matching rules on synthetic records."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import selection, transfer_check
from lab.continual.attention import dashboard, physics_choice, scale, scale_data, volume
from lab.continual.attention import volume_choice as study
from lab.tests.test_attention_scale_choice import digest, synthetic


def archive(full, times):
    """Use synthetic adaptive visits for all new fits, hence a tie at the GPU baseline."""
    raw = {"numpy": np.__version__, **json.loads(json.dumps(volume.settings()))}
    for key, source in (("training", full["training"]), ("times", times), ("runs", full["runs"])):
        old = {(r["case"], r["init"]): r for r in source}
        raw[key] = []
        for case, init in volume.KEYS:
            recipe, model = volume.CASES[case]
            ref = model + "/adaptive" if key == "runs" else model
            row = dict(old[ref, init], case=case, sha256=digest(case, init))
            if key == "training":
                row["schedule"] = list(volume.SCHEDULES[recipe])
                row["prefix"] = row["data"]
                if recipe == "expand":
                    row["data"] = digest(64, init)
            raw[key].append(deepcopy(row))
    return raw, raw.pop("times")


class VolumeChoiceTests(unittest.TestCase):
    def setUp(self):
        full, timings = synthetic()
        self.raw, self.times = archive(full, timings)
        self.enterContext(patch.object(physics_choice, "_scale_archive", return_value=(full, timings)))

    def test_grid_dashboard_and_published_timing_fallback(self):
        with patch.object(volume, "TIMES") as path:
            path.read_text.return_value = json.dumps(self.times)
            summary = study.summarize(self.raw)
        values, comparisons, nominee = summary
        self.assertIsNone(nominee)
        self.assertEqual(len(values), 20)
        self.assertEqual(set(values), set(study.NAMES))
        self.assertEqual(set(comparisons), set(volume.CASES))
        self.assertEqual(len(comparisons), 12)
        for k, row in comparisons.items():
            ref = "base-" + volume.CASES[k][1]
            self.assertEqual(set(row), {"fixed8", "adaptive", ref})
            self.assertEqual(row[ref]["first"], 0)
        self.assertEqual(set(study.diversity(values)), set(volume.MODELS))
        board = dashboard.development(summary, study.NAMES, study.PARAMETERS)
        for name, (_, model) in study.CASES.items():
            self.assertEqual(board["rows"][name]["weights"], scale.dimensions(model)[2])
        report = study.report(self.raw, self.times)
        self.assertIn("No recipe", report)
        self.assertIn("0 of 6 models", report)

    def test_nomination_and_claim_about_diversity_are_distinct(self):
        model = "large-original"
        for run in self.raw["runs"]:
            if run["case"].endswith(model):
                for key in ("trials", "delayed"):
                    run[key] = [dict(t, mean=0.95) for t in run[key]]
        # Equal results on both larger batches can nominate Expand by name, with zero diversity gain.
        values, rows, winner = study.summarize(self.raw, self.times)
        self.assertEqual(winner, "expand-" + model)
        self.assertEqual(study.choose(rows), winner)
        self.assertFalse(physics_choice.passed(study.diversity(values)[model]))
        self.assertIn(f"**Nominate {study.NAMES[winner]}", study.report(self.raw, self.times))

        # Expanding helped versus a bad Repeat run, while tying at least one mandatory reference.
        model = "small-attention"
        for run in self.raw["runs"]:
            if run["case"] == "repeat-" + model:
                for key in ("trials", "delayed"):
                    run[key] = [dict(t, mean=-0.95) for t in run[key]]
        values, rows, nominee = study.summarize(self.raw, self.times)
        direct = study.diversity(values)[model]
        self.assertTrue(physics_choice.passed(direct))
        self.assertEqual((direct["first"], direct["second"]), (6, 6))
        self.assertIsNone(study.choose({"expand-" + model: rows["expand-" + model]}))
        self.assertEqual(nominee, winner)
        self.assertIn("1 of 6 models", study.report(self.raw, self.times))

    def test_reject_mismatched_training_records_and_visit_budgets(self):
        for key in ("training", "runs"):
            with self.assertRaises(ValueError):
                study.validate({**self.raw, key: self.raw[key][:-1]}, self.times)
        for bad in (self.times[::-1], self.times[:-1], [dict(t, torch="different") for t in self.times]):
            with self.assertRaises(ValueError):
                study.validate(self.raw, bad)
        for i, bad in (
            (0, {"schedule": [8, 8, 256]}),
            (1, {"prefix": digest("wrong"), "data": digest("wrong")}),
            (2, {"sha256": "z" * 64}),
            (36, {"prefix": digest("different sample")}),
            (36, {"data": digest("one mismatch")}),
            (37, {"data": digest(8, 341)}),
        ):
            records = self.raw["training"].copy()
            records[i] = {**records[i], **bad}
            with self.subTest(i=i, fields=bad), self.assertRaises(ValueError):
                study.validate({**self.raw, "training": records}, self.times)
        for key in ("trials", "delayed", "goals", "moving"):
            row = self.raw["runs"][-1]
            row[key][0]["seed"] += 1
            with self.assertRaises(ValueError):
                study.summarize(self.raw, self.times)
            row[key][0]["seed"] -= 1
        for fit in self.raw["training"]:
            if fit["case"].startswith("expand-") and fit["init"] == 341:
                fit["data"] = digest(64, 340)
        with self.assertRaisesRegex(ValueError, "Repeated expanded sample"):
            study.validate(self.raw, self.times)

    def test_hash_order_and_local_verification(self):
        def arrays(seed, layout, blocks):
            self.assertEqual((seed, blocks), (340, 64))
            return tuple(np.full((128, i), layout * 3 + i) for i in (1, 2, 3))

        with patch.object(scale_data, "dataset", side_effect=arrays), patch.object(scale_data, "PAIRS", 2):
            prefix, full = study.data_hashes(340)
        for n, actual in ((16, prefix), (128, full)):
            stream = b"".join(a[:n].tobytes() for j in range(4) for a in arrays(340, j, 64))
            self.assertEqual(actual, hashlib.sha256(stream).hexdigest())
        with (
            patch.object(study, "data_hashes", side_effect=lambda i: (digest(8, i), digest(64, i))) as hashes,
            patch.object(physics_choice, "verify_local") as sidecars,
            patch.object(scale, "verify_row"),
            patch.object(scale, "load"),
        ):
            records = study.validate(self.raw, self.times, Path("new"), Path("old"))
            self.assertEqual(len(records["runs"]), 108)
            self.assertEqual(sidecars.call_count, 108)
            self.assertEqual(sidecars.call_args_list[0].args[0], Path("old/small-original-340.npz"))
            self.assertEqual(sidecars.call_args_list[-1].args[0], Path("new/expand/large-signed-345.npz"))
            self.assertEqual([c.args[0] for c in hashes.call_args_list], list(selection.INITS))
            hashes.side_effect = lambda i: (digest(8, i), digest(64, 900))
            with self.assertRaisesRegex(ValueError, "regenerated prefix"):
                study.validate(self.raw, self.times, Path("new"), Path("old"))


@unittest.skipUnless(volume.SOURCE.is_file(), "The volume archive is still being collected")
class ArchivedVolumeTests(unittest.TestCase):
    def test_archived_volume_and_diversity(self):
        raw = json.loads(volume.SOURCE.read_text())
        times = json.loads(volume.TIMES.read_text())
        self.assertEqual(study.report(raw, times), study.OUTPUT.read_text())
        values, rows, nominee = study.summarize(raw, times)
        self.assertEqual(nominee, study.choose(rows))
        for model, d in study.diversity(values).items():
            for field, gain, wins in (("trials", "ordinary", "first"), ("delayed", "delayed", "second")):
                new, old = [
                    [r[field] for r in raw["runs"] if r["case"] == k + "-" + model] for k in ("expand", "repeat")
                ]
                changes = [
                    sum(t["mean"] for t in a) / 28 - sum(t["mean"] for t in b) / 28
                    for a, b in zip(new, old, strict=True)
                ]
                self.assertAlmostEqual(d[gain], sum(changes) / 6)
                self.assertEqual(d[wins], sum(x > 0 for x in changes))
                difference = [
                    sum(t["crashes"] for ts in new for t in ts if t["body"] == body)
                    - sum(t["crashes"] for ts in old for t in ts if t["body"] == body)
                    for body in transfer_check.FAILURES
                ]
                self.assertEqual(d["failures" if field == "trials" else "delayed_failures"], difference)
