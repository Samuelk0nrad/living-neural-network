"""Cross-check displayed Round 8 values directly against individual visits and fork records."""

import json
from statistics import fmean
from unittest import TestCase

from lab.continual.decisions import study
from lab.continual.results import STATIC

STUDIES = ("fresh", "stages", "coverage", "scoring", "balance")
GROUPS = ("menuConfirm", "stagesConfirm", "reuseConfirm", "coverageConfirm", "scoringConfirm", "balanceConfirm")


def archive(key):
    return json.loads((study.FOLDER / "data" / (key + ".json")).read_text())


class DisplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        snapshot = json.loads(STATIC.read_text())["research"]
        cls.bodies = tuple(snapshot["bodies"])
        cls.groups = {k: snapshot["groups"][k] for k in GROUPS}

    def test_exact_seed_pairs_and_mechanism_totals(self):
        rows = {}
        for name in STUDIES:
            for visit in archive(name)["runs"]:
                key = visit["case"], visit["init"]
                self.assertNotIn(key, rows)
                rows[key] = visit
        for group, panel in self.groups.items():
            for case, row in panel["rows"].items():
                for j, timing in enumerate(("trials", "delayed")):
                    with self.subTest(group=group, case=case, timing=timing):
                        visits = [rows[case, i][timing] for i in range(800, 812)]
                        all_trials = [t for v in visits for t in v]
                        per_body = [[t["mean"] for t in all_trials if t["body"] == b] for b in self.bodies]
                        self.assertTrue(all(len(v) == panel["starts"] == 96 for v in per_body))
                        self.assertEqual(row["bodies"][j], [round(fmean(v), 8) for v in per_body])
                        paired = [fmean(t["mean"] for t in v if t["body"] in self.bodies) for v in visits]
                        self.assertEqual(row["pairs"][j], [round(z, 8) for z in paired])
                        failures = [
                            sum(t["crashes"] for t in all_trials if t["body"] == b)
                            for b in ("raw_drone", "cartpole", "quad")
                        ]
                        self.assertEqual(row["failures"][j], failures)

    def test_shared_histories_include_every_state_and_ignore_only_all_tied_sets(self):
        measured = {}
        method = archive("fresh")["gpu"]["candidate"][0]
        for name in STUDIES:
            raw = archive(name + "-decisions")
            idx = raw["scores"].index("best_rate")
            missed = raw["scores"].index("menu_regret")
            for column, owner in enumerate(raw["observers"]):
                case = {"original": "control", method: "candidate"}.get(owner, owner)
                for j in (0, 1):
                    records = [run["rows"][j] for run in raw["runs"]]
                    observer = [values[column] for _, _, rows in records for values in rows]
                    common = [v for _, rows, _ in records for v in rows]
                    total = len(observer) * 8
                    self.assertEqual(total, 5376)
                    best = sum(r[idx] for r in observer) * 8
                    flat = sum(r[raw["common"].index("flat")] for r in common) * 8
                    values = {
                        "regret": fmean(r[missed] for r in observer),
                        "best": best / total,
                        "flat": flat / total,
                        "bestIfDifferent": (best - flat) / (total - flat),
                        "randomRegret": fmean(r[raw["common"].index("random_regret")] for r in common),
                        "zeroRegret": fmean(r[raw["common"].index("zero_regret")] for r in common),
                    }
                    self.assertEqual(measured.setdefault((case, j), values), values)
        for group, panel in self.groups.items():
            for case, row in panel["rows"].items():
                for j in (0, 1):
                    with self.subTest(group=group, case=case, timing=j):
                        for key, expected in measured[case, j].items():
                            self.assertAlmostEqual(row["probe"][key][j], expected, delta=5.01e-9)
