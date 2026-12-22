"""Round 9 tables and demo files must trace to paired, frozen observations without a cache."""

import json
from unittest import TestCase

import numpy as np

from lab.continual import screen, transfer_check
from lab.continual.adaptation import (
    dashboard,
    deployment,
    evaluate,
    live_files,
    report,
    results,
    saturation,
    study,
    swaps,
    timing,
    validate,
)
from lab.continual.decisions import audit
from lab.continual.results import STATIC, compact


class PublishedTests(TestCase):
    def test_fresh_archives_share_only_within_training_seed(self):
        # The old-driver bridge deliberately reuses Round 8 starts. The five primary tests must not.
        fits, starts, inputs, files = set(), set(), set(), set()
        for name in study.COHORTS:
            p = evaluate.Protocol(name, "original")
            training = json.loads(p.source.read_text())["training"]
            groups = json.loads(p.audits["decisions"].read_text())["seeds"]
            self.assertEqual(groups, [list(p.seeds(i)) for i in p.INITS])
            self.assertEqual(len(set(np.ravel(groups))), 96)
            starts.update(np.ravel(groups))
            for init in p.INITS:
                cohort = [r for r in training if r["init"] == init]
                self.assertEqual([r["role"] for r in cohort], list(p.CASES))
                fits.add(init)
                for field in ("short_data", "long_data", "schedule"):
                    (digest,) = {fit[field] for fit in cohort}
                    inputs.add(digest)
                files.update(fit["sha256"] for fit in cohort)
        self.assertEqual((len(fits), len(starts), len(inputs), len(files)), (60, 480, 180, 480))

    def test_published_tables_and_choice_sets(self):
        for name in study.COHORTS:
            p = evaluate.Protocol(name, "original")
            with self.subTest(study=name):
                raw, rows, observations = validate.read(p=p)
                self.assertEqual(len(rows), 12 * len(p.CASES))
                self.assertEqual(set(observations), set(p.audits))
                for cfg, measurements in observations.values():
                    bodies = 4 if cfg["phase"] == "transfer" else 7
                    self.assertEqual(measurements["menu_regret"].shape, (1, 12, bodies, 2, 8, len(cfg["observers"])))
                summary = results.summarize(raw, rows, observations, p)
                report.render(summary, raw, check=True)
                for k, r in summary["fresh"]["scores"].items():
                    self.assertAlmostEqual(r["by_fit"].mean(), np.mean(list(r["timing"].values())))
                for (k, ref), contrast in summary["fresh"]["contrasts"].items():
                    self.assertAlmostEqual(contrast["delta"], np.mean(list(contrast["omitting"].values())))
                    self.assertEqual(len(contrast["diff"]), 12)
                    self.assertNotEqual(k, ref)
        live_files.check()

    def test_relative_cost_uses_the_random_mean_of_each_body_before_pooling(self):
        group = {
            "menus": {"a": {"random_regret": 0.1}, "b": {"random_regret": 0.001}},
            "scores": {"original": {"body": {"a": np.array([0.05, 0.15]), "b": np.array([0.0, 0.001])}}},
        }
        ratios = report.relative_costs(group)["original"]
        self.assertAlmostEqual(ratios["a"], 1.0)
        self.assertAlmostEqual(ratios["b"], 0.5)
        self.assertAlmostEqual(np.mean(list(ratios.values())), 0.75)
        group["menus"]["b"]["random_regret"] = 0.0
        self.assertIsNone(report.relative_costs(group))

    def test_saturation_labels_follow_only_the_windows_used(self):
        for short, long, weight, expected in (
            (0, 1, None, "Off"),
            (1, 0, 0, "Full"),
            (1, 0, 1, "Off"),
            (0, 0, 0.4, "Off"),
            (1, 1, 0.8, "Full"),
            (0, 1, 0.1, "Partial"),
            (0.25, 1, 0, "Partial"),
            (0, 0.75, 1, "Partial"),
            (0, 1, 1e-16, "Partial"),
        ):
            self.assertEqual(saturation.STATES[saturation.classify(short, long, weight)], expected)
        with self.assertRaises(ValueError):
            saturation.classify(0, 1, 2)

    def test_conditional_counts_recover_all_costs(self):
        saturation.run(check=True)
        doc = json.loads(saturation.DATA.read_text())
        audit_values = validate.read(p=saturation.P)[2]["decisions"][1]
        tables = saturation.validate_counts(doc, audit_values)
        for label, count in (("training", 24576), ("driving", 10752)):
            self.assertTrue(np.all(tables[label][..., 0].sum((0, 2)) == count))
        doc["runs"][0]["driving"][1][1][1][3] += 0.05
        with self.assertRaises(ValueError):
            saturation.validate_counts(doc, audit_values)
        doc["runs"][0]["training"][0][0][1][0] += 1
        with self.assertRaisesRegex(ValueError, "Invalid count"):
            saturation.validate_counts(doc, audit_values)

    def test_frozen_swaps_recover_originals_and_split_interactions_across_orders(self):
        swaps.run(check=True)
        a, b = swaps.PAIRS[0]
        costs = {}
        for combination in swaps.product((a, b), repeat=3):
            x, y, z = [int(source == b) for source in combination]
            costs[swaps.key(combination)] = np.full(12, x + 2 * y + 3 * z + 4 * y * z)
        changes = swaps.contributions(costs, a, b)
        np.testing.assert_array_equal(changes, np.repeat([[1], [4], [5]], 12, axis=1))
        doc = json.loads(swaps.SOURCE.read_text())
        doc["runs"][0]["rows"][0][2][0][1][audit.SCORES.index("motion_mse")] += 0.001
        with self.assertRaisesRegex(ValueError, "changed a forecast"):
            swaps.measurements(doc)

    def test_selection_cpu_times_and_controller_identity(self):
        timing.run(check=True)
        doc = timing.model_latency.read(timing.SOURCE)
        source = json.loads(timing.P.source.read_text())
        rows = timing.summarize(doc, source)
        self.assertEqual(len(rows), 10)
        panel = json.loads(STATIC.read_text())["research"]["groups"]["selectionConfirm"]
        for key, times in rows.items():
            displayed = panel["rows"][key]["cost"]
            self.assertEqual(displayed["timingSeed"], 960)
            self.assertAlmostEqual(displayed["p99"], max(t["p99"] for t in times.values()) / 1000)
        self.assertTrue(all(stat["n"] == 1000 for models in rows.values() for stat in models.values()))
        row = doc["runs"][0]
        row["sha256"] = doc["runs"][1]["sha256"]
        with self.assertRaisesRegex(ValueError, "weights"):
            timing.summarize(doc, source)

    def test_refuse_changed_records_or_mixed_training(self):
        p = evaluate.PROTOCOL
        archive = json.loads(p.source.read_text())
        rows = validate.controls(archive)
        fits = archive["training"]
        for field in ("short_data", "long_data", "schedule", "training_rule", "role", "sha256"):
            broken = [*fits]
            broken[0] = {**fits[0], field: fits[13][field]}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate.fits(broken)
        with self.assertRaises(ValueError):
            validate.fits(fits[:-1])
        with self.assertRaises(ValueError):
            validate.controls({**archive, "runs": archive["runs"][:-1]})
        with self.assertRaises(ValueError):
            validate.controls({**archive, "resampling": 111})
        with self.assertRaises(ValueError):
            validate.controls(
                {**archive, "runs": [{**archive["runs"][0], "sha256": fits[1]["sha256"]}, *archive["runs"][1:]]}
            )
        doc = json.loads(p.audits["decisions"].read_text())
        first = doc["runs"][0]
        first["sha256"]["cross"] = first["sha256"]["local"]
        with self.assertRaisesRegex(ValueError, "Different driver"):
            validate.observations("decisions", doc, rows)

    def test_test_time_bypass_preserves_motion_and_bridge_preserves_original_decisions(self):
        for name, phase in (("adaptation", "bridge"), ("calibration", "decisions"), ("selection", "decisions")):
            p = evaluate.Protocol(name, "original")
            rows = validate.controls(json.loads(p.source.read_text()), p=p)
            doc = json.loads(p.audits[phase].read_text())
            doc["runs"][0]["rows"][1][2][0][-1 if name != "adaptation" else 0][audit.SCORES.index("motion_mse")] += 0.01
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "changed"):
                validate.observations(phase, doc, rows, p=p)

    def test_frozen_panel_uses_separate_starts_and_both_feedback_contrasts(self):
        data = json.loads(STATIC.read_text())["research"]["groups"]["deploymentCheck"]
        self.assertEqual(data, compact(dashboard.deployment_group()))
        summary = deployment.publish(check=True)
        for key, row in data["rows"].items():
            self.assertNotIn("cost", row)
            self.assertEqual(row["weights"], 4073)
            for column, metric in enumerate(("feedback", "reversal", "moving", "moving_benefit")):
                self.assertAlmostEqual(row["goals"][column], summary["driving"]["scores"][key][metric])
            for i, ms in enumerate((0, 40)):
                for part, label in (("fresh", "regret"), ("extra", "transfer")):
                    self.assertAlmostEqual(row["probe"][label][i], summary[part]["scores"][key]["timing"][ms])
            self.assertEqual(row["probe"]["decisions"], 5376)
            self.assertEqual(row["probe"]["transferCount"], 3072)
        self.assertEqual(data["candidate"], "prior")
        self.assertEqual(data["reference"], "original")

    def test_every_dashboard_row_is_from_its_own_starts_and_observer(self):
        data = json.loads(STATIC.read_text())["research"]["groups"]
        for key, (name, first) in dashboard.PANELS.items():
            p = evaluate.Protocol(name, "original")
            source = json.loads(p.source.read_text())
            choices = json.loads(p.audits["decisions"].read_text())
            panel = data[key]
            self.assertEqual((panel["candidate"], panel["reference"], panel["starts"]), (first, "original", 96))
            self.assertEqual(list(panel["rows"]), list(p.CASES))
            self.assertEqual(panel, compact(dashboard.group(name, first)))
            for k, entry in panel["rows"].items():
                visits = [r for r in source["runs"] if r["case"] == k]
                self.assertEqual([r["init"] for r in visits], list(p.INITS))
                observer = choices["observers"].index(k)
                probe = entry["probe"]
                self.assertEqual(probe["decisions"], 5376)
                for pos, task, metric in ((0, "goals", "ring"), (3, "moving", "score")):
                    diff = [item[metric] - item["cross"] for r in visits for item in r[task]]
                    self.assertAlmostEqual(entry["goals"][pos], np.mean(diff))
                if name == "replication":
                    transfer = json.loads(p.audits["transfer"].read_text())
                    self.assertEqual(probe["transferCount"], 3072)
                    for d in (0, 1):
                        z = [
                            pos[observer][audit.SCORES.index("menu_regret")]
                            for r in transfer["runs"]
                            for pos in r["rows"][d][2]
                        ]
                        self.assertAlmostEqual(probe["transfer"][d], np.mean(z))
                demo = live_files.key_for(name, k)
                self.assertEqual(entry.get("demo"), demo)
                if demo:
                    self.assertEqual(visits[0]["sha256"], live_files.SPECS[demo]["sha256"])
                self.assertEqual(entry["weights"], p.recipes[k].parameters)
                for label, prefix in (("bypass", evaluate.BYPASS), ("uniform", evaluate.EQUAL)):
                    extra = prefix + k
                    self.assertEqual(label in probe, extra in choices["observers"])
                    if label in probe:
                        number = choices["observers"].index(extra)
                        for d in (0, 1):
                            values = [
                                pos[number][audit.SCORES.index("menu_regret")]
                                for r in choices["runs"]
                                for pos in r["rows"][d][2]
                            ]
                            self.assertAlmostEqual(probe[label][d], np.mean(values))
                for d, field in enumerate(("trials", "delayed")):
                    measured = np.array([[v["mean"] for v in r[field] if v["body"] in screen.BODIES] for r in visits])
                    self.assertEqual(measured.shape, (12, 56))
                    self.assertEqual(compact(measured.mean(1).tolist()), entry["pairs"][d])
                    crashes = [
                        sum(v["crashes"] for r in visits for v in r[field] if v["body"] == b)
                        for b in transfer_check.FAILURES
                    ]
                    self.assertEqual(crashes, entry["failures"][d])
                    for body in p.BODIES:
                        label = report.BODIES[body]
                        if body not in screen.BODIES:
                            extra = [v["mean"] for r in visits for v in r[field] if v["body"] == body]
                            self.assertEqual(len(extra), 96)
                            self.assertAlmostEqual(entry["transferVisits"][label][d], np.mean(extra))
                            if name != "replication":
                                self.assertNotIn("costByTransfer", probe)
                                continue
                            raw, slot = transfer, "costByTransfer"
                        else:
                            raw, slot = choices, "costByBody"
                        cost = [
                            x[observer][audit.SCORES.index("menu_regret")]
                            for r in raw["runs"]
                            if r["body"] == body
                            for x in r["rows"][d][2]
                        ]
                        self.assertEqual(len(cost), 96)
                        self.assertAlmostEqual(probe[slot][label][d], np.mean(cost))
                    x = np.array(
                        [decision[observer] for record in choices["runs"] for decision in record["rows"][d][2]]
                    )
                    self.assertEqual(x.shape, (672, len(audit.SCORES)))
                    for label, metric in (("regret", "menu_regret"), ("trueEndpoints", "endpoint_regret")):
                        self.assertAlmostEqual(float(x[:, audit.SCORES.index(metric)].mean()), probe[label][d])
