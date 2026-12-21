"""Audit the recorded paired experiments and the public summaries."""

import hashlib
import json
import re
import unittest
from statistics import fmean

from lab.continual import report, reproduce, results
from lab.continual.lifetime import ROUTE
from lab.continual.worlds import FAMILIES, HOLDOUT


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = results.aggregate()

    def test_published_tables_and_dashboard_come_from_raw_measurements(self):
        self.assertEqual(report.report(self.study), (results.FOLDER / "results.md").read_text())
        self.assertEqual(report.study_tables(self.study), (results.FOLDER / "comparisons.md").read_text())
        self.assertEqual(results.serialize(self.study), results.STATIC.read_text())
        self.assertEqual(json.loads(results.STATIC.read_text()), results.compact(self.study))
        self.assertEqual(
            {p.stem for p in results.DATA.glob("*.json")},
            {*reproduce.COMMANDS, "decision", "wire-decision", "wire-life", "centered-decision", "rover-life"},
        )

    def test_checkpoint_inventory_and_published_digests(self):
        note = (results.FOLDER / "reproduce.md").read_text()
        entries = re.findall(r"^([a-f0-9]{64})  ([\w-]+\.npz)$", note, re.MULTILINE)
        self.assertCountEqual(
            [filename for _, filename in entries], [path.name for path in results.FOLDER.glob("*.npz")]
        )
        for digest, filename in entries:
            self.assertEqual(hashlib.sha256((results.FOLDER / filename).read_bytes()).hexdigest(), digest, filename)

    def test_development_panels_and_budget_counts(self):
        self.assertEqual(len(self.study["memory"]), 30)
        for method in self.study["memory"].values():
            self.assertEqual(method["gap"]["n"], 12)
            self.assertEqual(len(method["gap"]["by_init"]), 3)
            self.assertEqual(len(method["visits"]), 6)
        self.assertEqual(len(self.study["progression"]), 11)
        for method in self.study["progression"].values():
            self.assertEqual(method["n"], 48)
            self.assertEqual(set(method["by_init"]), {str(i) for i in range(10, 16)})
            self.assertEqual(method["visits"][0]["carried"], method["visits"][0]["fresh"])
        self.assertEqual(self.study["progression"]["base/frozen"]["ties"], 48)
        self.assertEqual(len(self.study["control"]), 9)
        for body in self.study["control"].values():
            expected = body["methods"]["neutral"]["trials"]
            for method in body["methods"].values():
                self.assertEqual(method["n"], 12)
                self.assertEqual([s for s, _ in method["trials"]], [s for s, _ in expected])
                paired = [x - y for (_, x), (_, y) in zip(method["trials"], expected, strict=True)]
                self.assertEqual(method["difference"], fmean(paired))
                self.assertEqual(method["wins"], sum(d > 0 for d in paired))
        self.assertEqual(len(self.study["scale"]), 12)
        scale = self.study["scale"]
        self.assertEqual(
            {scale[k]["updates"] for k in ("small", "large", "anchor", "steps_256", "steps_16384")}, {8192}
        )
        self.assertEqual({scale[k]["unique"] for k in ("small", "large", "anchor", "fixed", "narrow")}, {131072})

    def test_fresh_comparisons_pair_exactly_the_three_returns(self):
        self.assertNotIn(HOLDOUT, FAMILIES)
        raw = results.read("confirm-memory")
        self.assertEqual(tuple(raw["route"]), ROUTE)
        for route, first in (("original", 8000), ("cable", 8100)):
            comparison = self.study["confirm"]["memory"][route]["switch_gru/slow"]["vs_gru"]
            scores = {}
            for r in raw["runs"]:
                for t in r["lives"]:
                    if t["route"] != route or t["method"] != "slow" or r["model"] not in ("switch_gru", "gated"):
                        continue
                    visits = t["visits"]
                    self.assertEqual(tuple(v["body"] for v in visits), ROUTE)
                    self.assertEqual([i for i, v in enumerate(visits) if v["no_gap"] is not None], [2, 4, 5])
                    scores[r["model"], t["seed"]] = fmean(visits[i]["early"] for i in [2, 4, 5])
            differences = [scores["switch_gru", s] - scores["gated", s] for s in range(first, first + 48)]
            self.assertEqual(comparison["n"], 48)
            self.assertEqual(comparison["difference"], fmean(differences))
            self.assertEqual(comparison["wins"], sum(d > 0 for d in differences))
            for i in range(6):
                self.assertEqual(comparison["by_init"][str(20 + i)], fmean(differences[i * 8 : i * 8 + 8]))

    def test_confirmation_does_not_count_visits_as_independent_lives(self):
        test = self.study["confirm"]
        self.assertEqual(set(test["memory"]), {"original", "cable"})
        self.assertEqual(len(test["control"]), 7)
        self.assertEqual(len(test["scale"]), 4)
        scores = [body["comparison"] for m in test["control"].values() for body in m.values()]
        scores += [r["comparison"] for r in test["reversals"].values()]
        scores += [r["comparison"] for r in test["scale"].values()]
        for r in scores:
            self.assertEqual(r["n"], 48)
            self.assertEqual(set(r["by_init"]), {str(i) for i in range(20, 26)})
            self.assertAlmostEqual(r["difference"], fmean(r["by_init"].values()))
        self.assertEqual(test["control"]["neutral"]["cable"]["comparison"]["ties"], 48)
        self.assertEqual(test["scale"]["anchor"]["comparison"]["ties"], 48)

    def test_later_trials_pair_bodies_before_counting_wins(self):
        d = self.study
        self.assertEqual(len(d["mixed"]), 6)
        self.assertEqual(len(d["channels"]), 8)
        self.assertEqual(len(d["relevance"]), 16)
        comparisons = [r["comparison"] for r in [*d["channels"], *d["mixed"].values(), *d["relevance"]]]
        comparisons += list(d["effects"].values()) + list(d["gain_effects"].values())
        comparisons += [c for r in d["alignment"] for c in r["comparisons"].values()]
        comparisons += [r["comparison"] for panel in d["units"].values() for r in panel.values()]
        for r in comparisons:
            self.assertEqual(r["n"], 24)
            self.assertEqual(len(r["by_init"]), 6)
            self.assertAlmostEqual(r["difference"], fmean(r["by_init"].values()))
        for s in (2, 5):
            expected = fmean(r["test"] - r["baseline"] for r in d["relevance"] if r["sensors"] == s)
            self.assertAlmostEqual(expected, d["gain_effects"][f"{s} readings"]["difference"])
        for name in ("channels", "relevance", "alignment", "units"):
            raw = results.read(name)
            self.assertEqual({r["updates"] for r in raw["runs"]}, {8192})
            self.assertTrue(set(raw["families"]) <= set(FAMILIES))

    def test_joint_study_matches_the_three_real_returns_and_crashes_in_each_life(self):
        study = self.study["joint"]
        raw = results.read("joint")
        self.assertEqual(len(raw["runs"]), 24)
        self.assertEqual({r["updates"] for r in raw["runs"]}, {8192})
        self.assertEqual(set(study), {"lab", "generated"})
        for route, first in (("lab", 14000), ("generated", 14100)):
            self.assertEqual(set(study[route]), {"slow", "frozen"})
            for mode, panel in study[route].items():
                params = {"fixed": 4010, "fixed_switch": 4010, "learned": 4002, "learned_switch": 4002, "neutral": 0}
                self.assertEqual({k: v["parameters"] for k, v in panel["models"].items()}, params)
                self.assertEqual(panel["models"]["neutral"]["gap"]["ties"], 24)
                values = {}
                for name, summary in panel["models"].items():
                    lives = [
                        life
                        for run in raw["runs"]
                        if name == "neutral"
                        or (run["learned"], run["switched"]) == (name.startswith("learned"), name.endswith("_switch"))
                        for life in run["lives"]
                        if life["route"] == route and life["method"] == ("neutral" if name == "neutral" else mode)
                    ]
                    self.assertEqual(sorted(life["seed"] for life in lives), list(range(first, first + 24)))
                    for life in lives:
                        self.assertEqual(tuple(v["body"] for v in life["visits"]), ROUTE)
                    values[name] = {t["seed"]: fmean(t["visits"][i]["early"] for i in [2, 4, 5]) for t in lives}
                    self.assertAlmostEqual(summary["return"], fmean(values[name].values()))
                    self.assertAlmostEqual(
                        summary["crashes"], fmean(sum(v["crashes"] for v in t["visits"]) for t in lives)
                    )
                    self.assertEqual(len(summary["visits"]), 6)
                self.assertEqual(set(panel["comparisons"]), set(params) - {"learned_switch"})
                for name, score in panel["comparisons"].items():
                    diffs = [values["learned_switch"][s] - values[name][s] for s in range(first, first + 24)]
                    self.assertEqual(score["n"], 24)
                    self.assertEqual(score["wins"], sum(d > 0 for d in diffs))
                    self.assertEqual(score["difference"], fmean(diffs))
                    self.assertEqual(score["by_init"], {str(70 + i): fmean(diffs[4 * i : 4 * i + 4]) for i in range(6)})

    def test_reject_duplicate_and_unpaired_records(self):
        with self.assertRaises(ValueError):
            results.paired([(0, 2, 1.0, 0.0), (0, 2, 1.0, 0.0)])
        with self.assertRaises(ValueError):
            results.contrast({(1, 2): 0.0}, {(2, 1): 0.0})
        with self.assertRaises(ValueError):
            results.average_panels([{1: 0.0}, {2: 0.0}])
        for name, variant in (("relevance", "weighted"), ("channels", "temporary")):
            raw = results.read(name)
            raw["runs"].append(raw["runs"][0])
            with self.assertRaises(ValueError):
                results.matched_channels(raw, variant)
        raw = results.read("objective")
        raw["runs"].append(raw["runs"][0])
        with self.assertRaises(ValueError):
            results.control(results.read("generalize"), raw)
        raw = results.read("confirm-control")
        raw["runs"].append(raw["runs"][0])
        with self.assertRaises(ValueError):
            results.confirm_control(raw)

    def test_all_tables_have_matching_columns(self):
        count = 0
        columns = None
        for line in (report.report(self.study) + "\n" + report.study_tables(self.study)).splitlines():
            if not line.startswith("|"):
                columns = None
                continue
            if columns is None:
                count += 1
                columns = line.count("|")
            self.assertEqual(line.count("|"), columns, line)
        self.assertGreater(count, 30)
