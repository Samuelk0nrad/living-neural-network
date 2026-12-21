"""Cross-check the nine perturbations of the training examples against the same six controls."""

import json
import unittest
from statistics import fmean

import numpy as np

from lab.continual import experience_choice as study
from lab.continual import refinement_choice, scale_current, screen, selection


class ExperienceChoiceTests(unittest.TestCase):
    def test_matched_checkpoints_and_published_decision(self):
        rows = study.load()
        self.assertEqual(len(rows), 9)
        self.assertEqual(study.report(rows), study.OUTPUT.read_text())
        prior = json.loads(scale_current.SOURCE.read_text())
        hashes = {r["init"]: r["sha256"] for r in prior["runs"] if r["case"] == scale_current.DEFAULT}
        self.assertEqual(set(hashes), set(selection.INITS))
        variants = set()
        for name, (cases, base, _) in study.STUDIES.items():
            raw = json.loads((refinement_choice.FOLDER / "data" / (name + ".json")).read_text())
            self.assertEqual(len(raw["runs"]), len(cases) * len(hashes))
            for run in raw["runs"]:
                if run["case"] == base:
                    self.assertEqual(hashes[run["init"]], run["sha256"])
                else:
                    self.assertRegex(run["sha256"], r"^[a-f0-9]{64}$")
                    self.assertNotIn(run["sha256"], hashes.values())
                    variants.add(run["sha256"])
        self.assertEqual(len(variants), len(rows) * len(selection.INITS))

    def test_every_body_and_timing_has_equal_weight(self):
        records = study.load()
        for name, (cases, base, _) in study.STUDIES.items():
            raw = json.loads((refinement_choice.FOLDER / "data" / (name + ".json")).read_text())
            keyed = {(r["case"], r["init"]): r for r in raw["runs"]}
            for case in cases:
                if case == base:
                    continue
                row = records[name, case]
                scores = np.zeros((2, len(selection.INITS), len(screen.BODIES)))
                for t, timing in enumerate(("trials", "delayed")):
                    for i, init in enumerate(selection.INITS):
                        for b, body in enumerate(screen.BODIES):
                            new, original = (
                                fmean(v["mean"] for v in keyed[k, init][timing] if v["body"] == body)
                                for k in (case, base)
                            )
                            scores[t, i, b] = new - original
                self.assertAlmostEqual(row["ordinary"], float(scores[0].mean()))
                self.assertAlmostEqual(row["delayed"], float(scores[1].mean()))
                for i, key in enumerate(("first", "second")):
                    self.assertEqual(row[key], int((scores[i].mean(axis=1) > 0).sum()))
                self.assertAlmostEqual(
                    row["minimum"], min(float(np.delete(scores, i, axis=2).mean()) for i in range(len(screen.BODIES)))
                )

    def test_reject_incomplete_or_unpaired_studies(self):
        for name in study.STUDIES:
            raw = json.loads((refinement_choice.FOLDER / "data" / (name + ".json")).read_text())
            raw["runs"][-1]["trials"][-1]["seed"] += 1
            with self.assertRaises(ValueError):
                refinement_choice.scores(raw, name, study.STUDIES)
            raw["runs"].pop()
            with self.assertRaises(ValueError):
                refinement_choice.scores(raw, name, study.STUDIES)
