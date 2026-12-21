"""Cross-check the deeper studies using arithmetic independent of the dashboard helpers."""

import unittest
from math import isfinite
from statistics import fmean

from lab.continual import comparisons, results


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studies = results.aggregate()["studies"]

    def test_paired_gain_has_consistent_sign_and_equal_replication_weight(self):
        for key, study in self.studies.items():
            panels = study["panels"]
            self.assertEqual(len({p["title"] for p in panels}), len(panels), key)
            for p in panels:
                with self.subTest(study=key, measure=p["title"]):
                    base = p["rows"][p["base"]]
                    self.assertIn(p["focus"], p["rows"])
                    self.assertNotEqual(p["focus"], p["base"])
                    self.assertEqual(base["wins"], 0)
                    self.assertEqual(base["ties"], base["n"])
                    for row in p["rows"].values():
                        self.assertEqual(row["n"], base["n"])
                        self.assertIn(row["n"], (6, 24, 48))
                        self.assertEqual(len(row["by_init"]), 6)
                        self.assertEqual(row["by_init"].keys(), base["by_init"].keys())
                        self.assertTrue(all(map(isfinite, row["by_init"].values())))
                        self.assertLessEqual(row["wins"] + row["ties"], row["n"])
                        self.assertAlmostEqual(row["gain"], fmean(row["by_init"].values()))
                        direction = -1 if p["lower"] else 1
                        self.assertAlmostEqual(row["gain"], direction * (row["mean"] - base["mean"]))

    def test_invalid_pairings_missing_runs_and_nonfinite_observations_fail_closed(self):
        base = {(i, s): 1.0 for i in range(6) for s in range(4)}
        for problem in ("missing", "unbalanced", "unpaired", "nonfinite"):
            a, b = base.copy(), base.copy()
            if problem == "missing":
                del a[(0, 1)], b[(0, 1)]
            if problem == "unbalanced":
                a[(5, 9)] = a.pop((0, 1))
                b = a.copy()
            if problem == "unpaired":
                b[(5, 9)] = b.pop((5, 1))
            if problem == "nonfinite":
                b[(2, 0)] = float("nan")
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                comparisons.panel("test", "metric", {"a": a, "b": b}, "a", "b")

    def test_overview_compares_the_centered_and_neutral_visit_for_every_lab_body(self):
        data = results.read("center-check")
        panels = self.studies["center-check"]["panels"]
        selected = {p["body"]: p for p in panels if "body" in p}
        self.assertEqual(set(selected), set(data["public"]))
        for name, p in selected.items():
            self.assertEqual(p["base"], "No motor input")
            self.assertEqual(p["focus"], "Centered motion")
            row = p["rows"][p["focus"]]
            changes = {}
            for r in data["runs"]:
                if not r["centered"]:
                    continue
                trials = [t for t in r["native"] if t["body"] == name]
                self.assertEqual(len(trials), 8)
                changes[str(r["init"])] = [t["mean"] - t["neutral"]["mean"] for t in trials]
            self.assertEqual(row["by_init"], {k: fmean(v) for k, v in changes.items()})
            self.assertEqual(row["wins"], sum(d > 0 for scores in changes.values() for d in scores))

    def test_rover_claim_counts_lifetimes_and_only_the_three_returns(self):
        raw = results.read("fresh")
        for method in ("slow", "frozen"):
            by_fit = {}
            for r in raw["runs"]:
                if r["program"] != "joint":
                    continue
                values = {}
                for model in ("fixed", "learned"):
                    values[model] = {}
                    for t in r["cases"][model + "_" + method]["trials"]:
                        self.assertEqual([i for i, v in enumerate(t["visits"]) if v["no_gap"] is not None], [2, 4, 5])
                        values[model][t["seed"]] = fmean(t["visits"][k]["early"] for k in (2, 4, 5))
                self.assertEqual(len(values["fixed"]), 8)
                by_fit[str(r["init"])] = [v - values["fixed"][k] for k, v in values["learned"].items()]
            p = next(p for p in self.studies["fresh"]["panels"] if p["title"] == f"Learned reward · {method} · Returns")
            row = p["rows"]["Learned memory"]
            self.assertEqual(row["by_init"], {k: fmean(v) for k, v in by_fit.items()})
            self.assertEqual(row["wins"], sum(d > 0 for scores in by_fit.values() for d in scores))

    def test_assignment_excludes_original_archive_and_keeps_signal_groups_separate(self):
        raw = results.read("assignment")
        self.assertEqual({r["init"] for r in raw["runs"]}, set(range(250, 256)))
        self.assertEqual(raw["archive"]["init"], 200)
        for name in raw["public"]:
            records = [t for r in raw["runs"] for t in r["trials"] if t["body"] == name]
            self.assertEqual({t["seed"] for t in records}, set(range(32000, 32048)))
            for t in records:
                self.assertEqual(t["cases"]["mean"]["gain"]["span"], 0)
                self.assertEqual(len({v["gain"]["plans"] for v in t["cases"].values()}), 1)
            p = next(
                p
                for p in self.studies["assignment"]["panels"]
                if p["title"] == name.capitalize() + " · both offsets ranked first"
            )
            self.assertEqual(
                p["rows"]["Offsets"]["mean"], fmean(t["cases"]["aligned"]["groups"]["both"] for t in records)
            )
            self.assertNotIn("200", p["rows"]["Offsets"]["by_init"])

    def test_mix_uses_the_declared_rule_and_ratios_of_sums(self):
        summary = self.studies["mixed-horizon"]
        data = results.read("mixed-horizon")
        self.assertEqual(summary["selection"]["selected"], "mixed")
        for case, name in comparisons.SCHEDULES.items():
            sources = [r["cases"][case] for r in data["runs"]]
            scores = summary["selection"]["cases"][case]
            for body in ("arm", "delayed_arm"):
                trials = [t for run in sources for t in run["trials"] if t["body"] == body]
                self.assertAlmostEqual(fmean(t["mean"] for t in trials), scores[body])
                for k, v in summary["relative"][comparisons.BODIES[body]][name].items():
                    error = sum(t["drift"][k]["error"] ** 2 for t in trials)
                    still = sum(t["drift"][k]["still"] ** 2 for t in trials)
                    self.assertAlmostEqual(error / still, v)
        self.assertEqual(len(summary["relative"]), 7)

    def test_motor_switch_averages_bodies_before_counting_wins(self):
        raw = results.read("motor-switch")
        panels = self.studies["motor-switch"]["panels"]
        p = panels[0]
        self.assertEqual(p["title"], "Three bodies · First 2 s after reversal")
        scores = {}
        for run in raw["runs"]:
            visits = [t for t in run["trials"] if t["wiring"] == "midpoint"]
            self.assertEqual(len(visits), 12)
            for seed in {t["seed"] for t in visits}:
                trials = [t for t in visits if t["seed"] == seed]
                self.assertEqual({t["body"] for t in trials}, {"arm", "tracker", "rover"})
                scores[run["init"], seed, run["condition"]] = fmean(t["post20"] for t in trials)
        diff = {(i, s): v - scores[i, s, "baseline"] for (i, s, c), v in scores.items() if c == "silent_reversal"}
        row = p["rows"][p["focus"]]
        self.assertEqual(row["n"], len(diff))
        self.assertEqual(row["wins"], sum(x > 0 for x in diff.values()))
        self.assertAlmostEqual(row["gain"], fmean(diff.values()))
        self.assertEqual(sum(v > 0 for v in row["by_init"].values()), 4)
        for init, v in row["by_init"].items():
            self.assertAlmostEqual(v, fmean(x for (i, _), x in diff.items() if i == int(init)))
        recovery = next(p for p in panels if p["title"] == "Three bodies · Reached recovery threshold")
        for r in recovery["rows"].values():
            self.assertAlmostEqual(r["mean"], 71 / 72)

    def test_new_arm_and_quad_apply_opposite_gain_conventions(self):
        raw = results.read("center-path")
        panels = self.studies["center-path"]["panels"]
        arm = next(p for p in panels if p["title"] == "Telescoping arm · Full visit")
        quad = next(p for p in panels if p["title"] == "Quadcopter · Crashes or falls")
        for p, body, field, sign in ((arm, "polar", "mean", 1), (quad, "quad", "crashes", -1)):
            gains = [
                sign * (t["path"][field] - t["teacher"][field])
                for r in raw["runs"]
                for t in r["trials"]
                if t["body"] == body
            ]
            row = p["rows"]["Two steps"]
            self.assertEqual(p["base"], "One step")
            self.assertEqual(row["n"], 24)
            self.assertEqual(row["wins"], sum(v > 0 for v in gains))
            self.assertAlmostEqual(row["gain"], fmean(gains))
        self.assertEqual(arm["rows"]["Two steps"]["wins"], 16)
        self.assertAlmostEqual(quad["rows"]["Two steps"]["gain"], -4 / 24)

    def test_command_ranking_scores_hold_out_zero_and_give_each_visit_one_vote(self):
        raw = results.read("candidates")
        panels = self.studies["candidates"]["panels"]
        total = 0
        for body in raw["public"]:
            trials = [t for r in raw["runs"] for t in r["trials"] if t["body"] == body]
            self.assertEqual(len(trials), 24)
            for active in (False, True):
                title = (
                    comparisons.LIVE_BODIES[body]
                    + " · "
                    + ("Active" if active else "All")
                    + " starts vs. random nonzero"
                )
                p = next(p for p in panels if p["title"] == title)
                gains = []
                for trial in trials:
                    diffs = []
                    self.assertEqual(len(trial["samples"]), 12)
                    for sample in trial["samples"]:
                        if active and sample["down"]:
                            continue
                        values = sample["actual"]
                        self.assertEqual(len(values), 25)
                        if not active:
                            total += len(values)
                        diffs.append(values[sample["chosen"]] - fmean(values[1:]))
                    gains.append(fmean(diffs))
                self.assertAlmostEqual(p["rows"]["Model choice"]["gain"], fmean(gains))
        self.assertEqual(total, 36000)
