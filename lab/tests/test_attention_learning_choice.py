"""Audit changes in training on paired synthetic and published development records."""

import json
import unittest
from unittest.mock import patch

from lab.continual.attention import learning, learning_choice, physics_choice
from lab.tests.test_attention_scale_choice import digest, synthetic


def archive(name, full, times):
    raw = {"numpy": full["numpy"], **json.loads(json.dumps(learning.settings(name)))}
    for field, records in (("training", full["training"]), ("times", times), ("runs", full["runs"])):
        old = {(r["case"], r["init"]): r for r in records}
        rows = []
        for case, init in learning.keys(name):
            variant, model = learning.CASES[name][case]
            key = model + "/adaptive" if field == "runs" else model
            row = {**old[key, init], "case": case}
            if variant != "base":
                row["sha256"] = digest(case, init)
                if field == "training":
                    row.update(learning.options(variant))
                    if name == "twins":
                        row.update(original_data=row["data"], data=digest(learning.source(variant), init))
            rows.append(row)
        raw[field] = rows
    return raw


class PublishedLearningTests(unittest.TestCase):
    def test_exact_pairing_and_selection(self):
        for name in learning.GRID:
            with self.subTest(study=name):
                raw = json.loads(learning.SOURCES[name].read_text())
                _, contrasts, nominee = learning_choice.summarize(raw, name)
                self.assertEqual(len(raw["runs"]), len(learning.keys(name)))
                eligible = [
                    case
                    for case, refs in contrasts.items()
                    if all(
                        row["ordinary"] > 0
                        and row["delayed"] > 0
                        and min(row["first"], row["second"]) >= 4
                        and row["minimum"] > 0
                        for row in refs.values()
                    )
                ]
                self.assertEqual(eligible, [] if nominee is None else [nominee])
                self.assertEqual(
                    learning_choice.report(raw, name),
                    learning.SOURCES[name].parents[1].joinpath(name + ".md").read_text(),
                )


class LearningChoiceTests(unittest.TestCase):
    def setUp(self):
        self.ref = synthetic()
        self.enterContext(patch.object(physics_choice, "_scale_archive", return_value=self.ref))

    def test_requires_a_matching_control_and_checks_every_visit(self):
        for name, winner in (("width", "inverse-largest-signed"), ("twins", "source-contrast-small-original")):
            raw = archive(name, *self.ref)
            self.assertIsNone(learning_choice.summarize(raw, name)[-1])
            for run in raw["runs"]:
                if run["case"] == winner:
                    for timing in ("trials", "delayed"):
                        run[timing] = [dict(t, mean=0.95) for t in run[timing]]
            values, rows, chosen = learning_choice.summarize(raw, name)
            self.assertEqual(winner, chosen)
            self.assertEqual(set(values), set(learning_choice.names(name)))
            self.assertEqual(set(rows[winner]), {"fixed8", "adaptive", learning.MATCHES[name][winner]})
            self.assertIn("**Nominate " + learning_choice.names(name)[winner], learning_choice.report(raw, name))
            raw["runs"][-1]["trials"] = raw["runs"][-1]["trials"][1:]
            with self.assertRaises(ValueError):
                learning_choice.summarize(raw, name)

    def test_alternate_label_metadata_cannot_change(self):
        raw = archive("twins", *self.ref)
        for key in ("original_data", "twins", "data"):
            with patch.dict(raw["training"][-1], {key: digest("wrong")}), self.assertRaises(ValueError):
                learning_choice.validate("twins", raw)
        raw = archive("width", *self.ref)
        with patch.dict(raw["training"][-1], {"step_power": 0.5}), self.assertRaises(ValueError):
            learning_choice.validate("width", raw)
        raw["times"][0]["train_s"] = 1.0
        with self.assertRaises(ValueError):
            learning_choice.validate("width", raw)
