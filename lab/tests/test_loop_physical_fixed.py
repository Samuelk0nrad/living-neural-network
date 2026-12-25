"""Paired qualification of whole saved networks on independent starts."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from lab.continual.loop import (
    archive,
    coverage,
    duration_fixed,
    frequency_fixed,
    guards,
    installed,
    report,
)
from lab.continual.loop import physical_fixed as fixed
from lab.watch.experiment import MODELS


def synthetic(file):
    aliases = dict(zip(fixed.STUDY.new, installed.NEW, strict=True))
    study = replace(
        fixed.STUDY,
        file=file,
        starts=np.arange(8750900, 8750996).reshape(12, 8),
        presets={**fixed.PRESETS, **{k: installed.PRESETS[v] for k, v in aliases.items()}},
        direct_file=lambda case, agent: installed.direct_file(aliases[case], agent),
    )
    data = {k: np.asarray(v) for k, v in installed.metadata(study).items()}
    for k, axes in installed.SHAPES.items():
        shape = len(study.cases), *study.starts.shape, *axes
        if k in ("menus", "actions"):
            data[k] = np.full(shape, "b" * 64)
            continue
        data[k] = np.zeros(shape)
        for j in range(2, len(study.cases)):
            data[k][j] = (j - 1) / 8
    data["menus"][2:] = ""
    data["values"][..., 3] = 0
    data["lag"][..., 3] = 0
    return study, data


class PhysicalFiles(TestCase):
    def test_registration_matches_independent_group_order(self):
        self.assertEqual(fixed.CANDIDATE, "preserve")
        self.assertEqual(len(fixed.STUDY.tests), 12)
        self.assertEqual(
            fixed.STUDY.cases, ("fit460", "rank", "long_changing", "lag", "focus", "extended", "preserve", "varied")
        )
        np.testing.assert_array_equal(fixed.STUDY.starts, np.arange(1380000, 1380096).reshape(12, 8))
        for earlier in (installed.original(), duration_fixed.STUDY, frequency_fixed.STUDY):
            self.assertFalse(np.intersect1d(earlier.starts, fixed.STARTS).size)

    def test_direct_and_parent_matching(self):
        for k in ("lag", "focus"):
            agent = MODELS[fixed.PRESETS[k]].load("frozen", 0)
            self.assertEqual(fixed.direct_file(k, agent), (1240, archive.digest(coverage.path(k, 1240))))
            with self.assertRaises(ValueError):
                fixed.direct_file("focus" if k == "lag" else "lag", agent)
            bad = replace(agent.model, read_bias=agent.model.read_bias + 0.003)
            with self.assertRaises(ValueError):
                fixed.direct_file(k, SimpleNamespace(spec=agent.spec, model=bad))

    def test_veto_and_delay_specific_differences(self):
        with TemporaryDirectory() as tmp:
            study, data = synthetic(Path(tmp) / "scores.npz")
            k = study.cases.index(fixed.CANDIDATE)
            b = archive.BODIES.index("raw_drone")
            data["values"][k, :, :, b, 1, 0] = 0.32
            archive.output(study.file, **data)
            result = fixed.summary(study)
            self.assertTrue(result["passed"])
            self.assertIn("Preserve passed", fixed.results(result))
            self.assertIn("12 comparisons together", fixed.results(result))
            chart = report.physical_files_chart(result)
            self.assertEqual(len(chart["decisions"]), 12)
            self.assertIsNone(chart["files"]["fit460"]["both"])
            self.assertTrue(chart["files"]["preserve"]["both"])
            self.assertEqual(chart["files"]["preserve"]["flight"]["clear"], [96, 96])
            self.assertAlmostEqual(result["flight"]["rank"]["changes"][1]["gain"], 0.32)
            self.assertEqual(result["flight"]["preserve"]["clear"], [96, 96])
            self.assertEqual(len(result["descriptive"]), 5)
            data["goals"][k, ..., guards.GOALS.index("reversal")] = -0.5
            data["values"][k, 0, 1, b, 0, 3] = 2
            archive.output(study.file, **data)
            result = fixed.summary(study)
            self.assertFalse(result["passed"])
            self.assertEqual(result["flight"]["preserve"]["clear"], [95, 96])
            self.assertIn("Preserve did not pass", fixed.results(result))
            for ref in installed.CONTROLS:
                verdict = result["guards"][fixed.CANDIDATE + "-" + ref]["decision"]
                self.assertEqual(verdict["losses"], ["reversal"])
                self.assertEqual(verdict["increased"], ["raw_drone"])
