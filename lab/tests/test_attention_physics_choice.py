"""Audit the dynamics selection rule on synthetic paired visits without running a controller."""

import json
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual import selection, transfer_check
from lab.continual.attention import (
    choice,
    dashboard,
    physics,
    physics_study,
    scale,
    trust,
)
from lab.continual.attention import physics_choice as study
from lab.tests.test_attention_scale_choice import digest, synthetic


def archive(full, times):
    """Match every visit to the synthetic Adaptive CPU control, including every GPU comparison."""
    raw = {"numpy": np.__version__, **json.loads(json.dumps(physics_study.settings()))}
    for field, records in (("training", full["training"]), ("times", times), ("runs", full["runs"])):
        old = {(r["case"], r["init"]): r for r in records}
        rows = []
        for case, init in physics_study.KEYS:
            condition, model = physics_study.CASES[case]
            key = model + "/adaptive" if field == "runs" else model
            row = dict(old[key, init], case=case)
            if condition != "unchanged":
                row["sha256"] = digest(case, init)
                if field == "training":
                    row["data"] = digest(condition, init)
            rows.append(deepcopy(row))
        raw[field] = rows
    return raw


def contrasts(case, **changes):
    default = {
        "ordinary": 0.1,
        "delayed": 0.1,
        "minimum": 0.03,
        "first": 4,
        "second": 4,
        "failures": [0, 0, 0],
        "delayed_failures": [0, 0, 0],
        "losses": [],
    }
    return {ref: {**default, **changes} for ref in (*trust.REFERENCE, study.MATCHES[case])}


class PhysicsChoiceTests(unittest.TestCase):
    def setUp(self):
        full, times = synthetic()
        self.raw = archive(full, times)
        self.enterContext(patch.object(study, "_scale_archive", return_value=(full, times)))

    def test_paired_results_dashboard_and_three_references(self):
        summary = study.summarize(self.raw)
        values, rows, winner = summary
        self.assertIsNone(winner)
        self.assertEqual(len(values), 20)
        self.assertEqual(len(rows), 15)
        self.assertEqual(set(values), set(study.NAMES))
        for case, comparisons in rows.items():
            self.assertEqual(set(comparisons), {"fixed8", "adaptive", "unchanged-" + case.split("-")[-1]})
        self.assertIn("No intervention", study.report(self.raw))

        # A gain at both timings with the same model can qualify.
        best = "direction-signed"
        for run in self.raw["runs"]:
            if run["case"] == best:
                for timing in ("trials", "delayed"):
                    run[timing] = [dict(t, mean=0.95) for t in run[timing]]
        summary = study.summarize(self.raw)
        self.assertEqual(summary[-1], best)
        board = dashboard.development(summary, study.NAMES, study.PARAMETERS)
        self.assertEqual(board["candidate"], best)
        self.assertEqual(board["rows"][best]["weights"], 4073)
        self.assertEqual(board["rows"]["unchanged-original"]["weights"], 4058)
        self.assertEqual(len(board["rows"]), 20)
        self.assertIn(f"**Nominate {study.NAMES[best]}", study.report(self.raw))

    def test_every_reference_can_veto_and_no_control_is_eligible(self):
        k = "feedback-attention"
        self.assertEqual(study.choose({k: contrasts(k)}), k)
        for ref in contrasts(k):
            for field, limit in (("ordinary", 0), ("delayed", 0), ("minimum", 0), ("first", 3), ("second", 3)):
                rows = contrasts(k)
                rows[ref][field] = limit
                self.assertIsNone(study.choose({k: rows}), (ref, field))
            rows = contrasts(k)
            del rows[ref]
            with self.assertRaises(ValueError):
                study.choose({k: rows})
        with self.assertRaises(ValueError):
            study.choose({"unchanged-attention": contrasts(k)})
        wrong = contrasts(k)
        wrong["unchanged-original"] = wrong.pop("unchanged-attention")
        with self.assertRaises(ValueError):
            study.choose({k: wrong})

    def test_leave_one_out_and_tie_order_across_all_three_controls(self):
        k, other = "all-signed", "direction-signed"
        left, right = contrasts(k), contrasts(other)
        rows = {other: right, k: left}
        self.assertEqual(study.choose(rows), k)
        left["unchanged-signed"]["delayed"] = 0.09
        self.assertEqual(study.choose(rows), other)
        right["fixed8"]["delayed_failures"] = [5, 5, 5]
        self.assertEqual(study.choose(rows), other)
        right["adaptive"]["failures"] = [1, 0, 0]
        self.assertEqual(study.choose(rows), k)
        left["fixed8"]["losses"] = ["rover"]
        self.assertEqual(study.choose(rows), other)
        right["adaptive"]["losses"] = ["rover"]
        self.assertEqual(study.choose(rows), k)
        left["adaptive"]["losses"] = ["rover"]
        self.assertEqual(study.choose(rows), other)

        # Six wins can still depend entirely on the one mechanism omitted.
        values = {k: {}, other: {}}
        delta = np.ones(6)
        for prefix, total in (("", "main"), ("delayed_", "delayed")):
            for body in study.screen.trials.BODIES:
                values[k][prefix + body] = delta * (0.25 if body == "rover" else -0.01)
            values[k][total] = delta * (0.25 - 0.06) / 7
        for goal in ("ring", "feedback", "reversal", "moving", "moving_benefit"):
            values[k][goal] = delta * 0.01
        for key in ("trials_failures", "delayed_failures"):
            values[k][key] = np.zeros(3, dtype=int)
        values[other] = {key: np.zeros_like(v) for key, v in values[k].items()}
        d = choice.compare(values, k, other)
        self.assertEqual((d["first"], d["second"], d["omit"]), (6, 6, "rover"))
        self.assertAlmostEqual(d["minimum"], -0.01)
        self.assertIsNone(study.choose({k: {**contrasts(k), "adaptive": d}}))

    def test_reject_tampered_controls_physics_data_and_times(self):
        raw = self.raw
        for field in ("runs", "training", "times"):
            for bad in (raw[field][:-1], raw[field][::-1]):
                with self.assertRaises(ValueError):
                    study.validate({**raw, field: bad})
        for key, value in (("rules", ["fixed8"]), ("ticks", 5), ("precision", "float16"), ("interventions", {})):
            with self.assertRaises(ValueError):
                study.validate({**raw, key: value})
        for field, index, changed in (
            ("training", 3, {"losses": [0.1] * 8}),
            ("times", 8, {"train_s": 0.6}),
            ("runs", 12, {"moving": []}),
            ("training", 18, {"updates": 8191}),
            ("training", 19, {"parameters": 4073}),
            ("training", 20, {"losses": [float("inf")] * 8}),
            ("training", 21, {"data": "x" * 64}),
            ("training", 22, {"data": digest("mismatch")}),
            ("times", 23, {"train_s": np.nan}),
            ("times", 24, {"peak_bytes": 0}),
            ("times", 25, {"torch": "different"}),
            ("times", 26, {"sha256": digest("wrong file")}),
            ("runs", 27, {"sha256": digest("wrong file")}),
        ):
            records = raw[field].copy()
            records[index] = {**records[index], **changed}
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                study.validate({**raw, field: records})
        for r in raw["training"]:
            if r["case"].startswith("direction-") and r["init"] == 341:
                r["data"] = digest("direction", 340)
        with self.assertRaisesRegex(ValueError, "repeated"):
            study.validate(raw)

    def test_planning_checks_and_local_verification(self):
        raw = self.raw
        run = raw["runs"][-1]
        for field in ("moving", "goals", "trials", "delayed"):
            one = run[field].pop()
            with self.assertRaises(ValueError):
                study.summarize(raw)
            run[field].append(one)
        run["delayed"][0]["proposals"] -= 1
        with self.assertRaisesRegex(ValueError, "budget"):
            study.summarize(raw)
        run["delayed"][0]["proposals"] += 1
        paths = {}
        for case, init in physics_study.KEYS:
            folder, model = physics_study.location(case, Path("new"), Path("old"))
            path = study.motion.checkpoint(folder, model, init)
            for field, suffix, key in (
                ("training", ".json", model),
                ("times", ".times.json", model),
                ("runs", ".adaptive.json", model + "/adaptive"),
            ):
                rows = raw[field]
                r = next(r for r in rows if (r["case"], r["init"]) == (case, init))
                paths[path.with_suffix(suffix)] = json.dumps({**r, "case": key})
        with (
            patch.object(Path, "read_text", lambda p: paths[p]),
            patch.object(scale, "load") as load,
            patch.object(physics_study, "check_data") as check,
        ):
            study.validate(raw, Path("new"), Path("old"))
            self.assertEqual(load.call_count, 108)
            self.assertEqual(
                [c.args for c in check.call_args_list],
                [(i, s, Path("new"), Path("old")) for i, s in product(selection.INITS, physics.CASES)],
            )
            paths[Path("new/all/small-signed-345.adaptive.json")] = "{}"
            with self.assertRaisesRegex(ValueError, "local record"):
                study.validate(raw, Path("new"), Path("old"))


@unittest.skipUnless(physics_study.SOURCE.is_file(), "The physics archive is still being collected")
class ArchivedPhysicsTests(unittest.TestCase):
    def test_archived_scores_and_report(self):
        raw = json.loads(physics_study.SOURCE.read_text())
        self.assertEqual(study.report(raw), study.OUTPUT.read_text())
        values, rows, candidate = study.summarize(raw)
        self.assertEqual(candidate, study.choose(rows))
        for case in physics_study.CASES:
            runs = [r for r in raw["runs"] if r["case"] == case]
            for field, score in (("trials", "main"), ("delayed", "delayed")):
                direct = [sum(t["mean"] for t in r[field]) / 28 for r in runs]
                np.testing.assert_allclose(values[case][score], direct, rtol=0, atol=1e-14)
                failures = [
                    sum(t["crashes"] for r in runs for t in r[field] if t["body"] == b) for b in transfer_check.FAILURES
                ]
                np.testing.assert_array_equal(values[case][field + "_failures"], failures)
