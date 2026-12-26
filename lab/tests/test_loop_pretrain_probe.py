"""Paired forecasts can be verified without a training runtime."""

from copy import deepcopy
from unittest import TestCase

from lab.continual.loop import pretrain_probe as probe


class PretrainingProbe(TestCase):
    def test_paired_fits_and_columns(self):
        report = probe.summary()
        rendered = probe.results(report)
        self.assertEqual(len(probe.validate()), 8)
        for stage, label in zip(probe.study.STAGES, ("Physics", "Goals", "Online"), strict=True):
            metrics = report[stage]["pooled"]
            single = metrics["single_skill"]
            self.assertEqual(len(single["paired"]), 8)
            self.assertAlmostEqual(sum(single["paired"]) / 8, single["delta"])
            self.assertEqual(sum(d > 0 for d in single["paired"]), single["positive"])
            columns = "| " + label + " | Pooled |"
            line = next(s for s in rendered.splitlines() if s.startswith(columns)).split("|")
            self.assertEqual(line[6].strip(), f"{metrics['single_gain']['short']:.3f}")
            self.assertEqual(line[9].strip(), f"{metrics['single_direction']['long']:.3f}")
        self.assertEqual((probe.cohort.FOLDER / "pretrain-probe.md").read_text(), rendered)

    def test_rejects_mismatched_training_or_measurement(self):
        fit = probe.study.FITS[0]
        record = probe.read(fit)
        for where, field, value in (
            (("public40", "protocol"), "seed", 0),
            (("sources", "long"), "step", 6143),
            (("sources", "short"), "sha256", "1" * 64),
            (("public40", "by_family", "arm", "long", "single"), "actual_rms", 0.7),
            (("public40", "by_lesson", "short", "multi"), "count", 1),
        ):
            changed = deepcopy(record)
            node = changed["stages"]["goals"]
            for key in where:
                node = node[key]
            node[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.check(changed, fit)
