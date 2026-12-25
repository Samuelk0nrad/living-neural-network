"""Cross-check model identity, paired aggregation and optional diagnostic evidence without training."""

import csv
import json
from itertools import product
from unittest import TestCase

import numpy as np

from lab.continual.attention import model_latency
from lab.continual.proposals import (
    analysis,
    budget,
    cable,
    fit,
    followup,
    horizon,
    native,
    replay,
    reports,
    rerank,
    spec,
    timing,
    visits,
)


class ProposalEvidence(TestCase):
    def test_controller_weight_and_batch_schedules_agree_across_main_and_secondary_tests(self):
        analysis.verify_training()
        for i in spec.FITS:
            rerank.check(i)
            horizon.check(i)
            ids = set()
            for k in followup.CASES:
                net, identity = followup.load(i, k)
                ids.add(identity)
                self.assertIs(net.rank.net, spec.rank(i)[0].net)
                self.assertTrue(all(not w.flags.writeable for w in net.weights.values()))
            self.assertEqual(len(ids), len(followup.CASES))
        for key in ("baseline", "direct-select", "refine-slope", "hybrid-utility"):
            net, _ = followup.load(1020, "rescore-" + key)
            self.assertIs(net.rank.rule, rerank.load(1020, followup.RANKER)[0])

    def test_native_samples_match_independent_reductions_and_counts(self):
        rows = visits.read()
        stats = json.loads((spec.DATA / "analysis.json").read_text())
        dashboard = json.loads((spec.DATA / "dashboard.json").read_text())
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({r["sha256"] for r in rows.values()}), 108)
        self.assertEqual(set(dashboard["notes"]), {f"round-11/{p.name}" for p in spec.ROOT.glob("*.md")})
        self.assertEqual(tuple(dashboard["primary"]), fit.PRIMARY)
        for k in fit.CASES:
            independent = []
            for init in spec.FITS:
                row = rows[k, init]
                per_timing = []
                for name in visits.P.DELAYS:
                    self.assertEqual(len(row[name]), 88)
                    self.assertTrue(all((v["decisions"], v["proposals"]) == (250, 5000) for v in row[name]))
                    if name in ("trials", "delayed"):
                        per_timing.append(np.mean([v["mean"] for v in row[name] if v["body"] in spec.MAIN]))
                independent.append(np.mean(per_timing))
            records = stats["records"][k]
            np.testing.assert_allclose(independent, records["by_fit"], atol=2e-15, rtol=0)
            model = dashboard["methods"][k]
            self.assertAlmostEqual(np.mean(independent), model["score"], places=14)
            if k == "baseline":
                baseline = np.array(independent)
            delta = np.array(independent) - baseline
            self.assertEqual(np.count_nonzero(delta > 0), model["main"]["positive"])
            self.assertEqual(np.count_nonzero(delta < 0), model["main"]["negative"])
            for name in analysis.COUNTED:
                self.assertEqual(
                    model["failures"][name],
                    sum(v["crashes"] for i in spec.FITS for v in rows[k, i]["trials"] if v["body"] == name),
                )
            self.assertEqual(model["primary"], model["test"] is not None)
        self.assertFalse(any(row["eligible"] for row in dashboard["methods"].values()))

    def test_native_body_folding_preserves_timing_and_start_pairs(self):
        values = np.arange(12 * 8 * 11 * 2 * 5, dtype=float).reshape(12, 8, 11, 2, 5)
        score = analysis.native_metrics(values)
        for j, k in enumerate(spec.BODIES):
            np.testing.assert_array_equal(score["both_" + k], values[:, :, j, :, 0].mean(-1))
        actual = score["both"].reshape(12, -1)
        for j in range(len(spec.MAIN)):
            np.testing.assert_array_equal(actual[:, 8 * j : 8 * (j + 1)], values[:, :, j, :, 0].mean(-1))

    def test_budgets_and_longer_trajectories_keep_block_order_and_detect_bad_inputs(self):
        for study in (budget.STUDY, followup.STUDY):
            with np.load(study.output, allow_pickle=False) as data:
                inputs = dict(data)
            x = study.validate(inputs)
            self.assertEqual(x.shape[:5], (len(study.cases), 12, 8, 11, 2))
            self.assertEqual(x.shape[-1], len(native.FIELDS) + (len(native.EXTRA) if study.details else 0))
            changed = inputs.copy()
            changed["seeds"] = np.roll(changed["seeds"], 1, axis=1)
            with self.assertRaisesRegex(ValueError, "allocation"):
                study.validate(changed)
            x[0, 0, 0, 0, 0, 4] += 1
            with self.assertRaisesRegex(ValueError, "forecast budget"):
                study.validate(inputs)
        for method, case in (
            ("primary", "hybrid-utility"),
            ("budget", "eleven-refine-slope"),
            ("followup", "hold-direct-select"),
        ):
            with self.assertRaisesRegex(ValueError, "archived"):
                replay.verify(method, 1020, case, "arm", "trials", seed=0)

    def test_followup_comparisons_and_budget_sensitivity_use_the_right_baseline(self):
        study = json.loads((spec.DATA / "analysis.json").read_text())
        original = study["records"]["baseline"]
        for case, measurements in zip(budget.CASES, budget.read(), strict=True):
            entry = study["budgets"][case]
            body_means = measurements[..., 0].mean(axis=(0, 1, 3))
            changes = [body_means[j] - original["means"]["both_" + name] for j, name in enumerate(spec.MAIN)]
            self.assertAlmostEqual(entry["rank"]["both"]["gain"], np.mean(changes))
            for j, name in enumerate(spec.MAIN):
                self.assertAlmostEqual(entry["omit"][name]["gain"], np.mean(np.delete(changes, j)))
            for name in analysis.COUNTED:
                count = measurements[:, :, spec.BODIES.index(name), 0, 3].sum()
                self.assertEqual(entry["failures"][name], count)
        raw = dict(zip(followup.CASES, followup.read(), strict=True))
        for key, x in raw.items():
            base = key if key in followup.PRIMARY else key.split("-", 1)[1]
            record = study["followup"][key]
            self.assertEqual(record["base"], base)
            for field, ref in (("matched", base), ("rank", "baseline")):
                delta = (x - raw[ref])[:, :, : len(spec.MAIN), :, 0].mean(axis=(1, 2, 3))
                reported = record[field]["both"]
                self.assertAlmostEqual(reported["gain"], delta.mean())
                self.assertEqual(reported["positive"], np.count_nonzero(delta > 0))
            for j, label in enumerate(native.EXTRA, len(native.FIELDS)):
                self.assertAlmostEqual(record["motor"][label], x[:, :, : len(spec.MAIN), :, j].mean())

    def test_timing_samples_use_same_fits_and_no_duplicate_phases(self):
        records = model_latency.read(timing.OUTPUT)
        samples = timing.checked(records)
        self.assertEqual(samples.shape, (2, 16, 12, 250, 4))
        for sample in samples:
            for raw in sample:
                stats = timing.summary(raw)
                self.assertEqual(stats["warm"]["n"], 2400)
                self.assertEqual(stats["loop"]["n"], 3000)
                controller = raw[..., 0] + raw[..., 1] + raw[..., 3]
                self.assertEqual(stats["controller"]["misses"], (controller > 80_000_000).sum())
                self.assertLessEqual(stats["controller"]["misses"], stats["loop"]["misses"])
        records[0]["runs"][0]["samples_ns"][0][1] = 0
        with self.assertRaisesRegex(ValueError, "Invalid phase"):
            timing.checked(records)

    def test_each_cable_condition_and_margin_available(self):
        with (spec.DATA / "cable.csv").open(newline="") as file:
            table = list(csv.DictReader(file))
        keys = {(row["case"], row["motors"], row["delay_ms"], row["goal"], row["reports"]) for row in table}
        self.assertEqual(len(keys), len(table))
        self.assertEqual(len(keys), 1210)
        expected = set(
            product(
                cable.CASES[1:], map(str, cable.WIDTHS), map(str, cable.DELAYS), ("fixed", "reversed"), cable.CHANNELS
            )
        )
        self.assertLessEqual(expected, keys)
        prior = next(
            r
            for r in table
            if r["case"] == "prior" and r["motors"] == r["delay_ms"] == r["goal"] == r["reports"] == "all"
        )
        data = analysis.switching()
        measured = analysis.paired_score(data["prior"][..., 1], data["baseline"][..., 1])
        self.assertAlmostEqual(float(prior["change"]), measured["gain"])
        self.assertAlmostEqual(float(prior["low"]), measured["low"])

    def test_decision_reports_and_archive_are_consistent(self):
        study = analysis.study()
        self.assertEqual(reports.driving(study), (spec.ROOT / "driving.md").read_text())
        self.assertEqual(reports.decisions(study), (spec.ROOT / "decisions.md").read_text())
        for reported in study["records"].values():
            if reported["test"] is not None:
                self.assertGreaterEqual(reported["test"]["adjusted"], reported["test"]["p"])
