"""Verify the repeated viewer qualification on synthetic visits and off-study starts."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lab.continual.loop import (
    archive,
    duration,
    duration_fixed,
    guards,
    installed,
    streaming,
)
from lab.continual.loop import frequency_fixed as fixed
from lab.tests.test_loop_duration_fixed import fixture as synthetic_visits
from lab.watch.experiment import MODELS


def fixture(file):
    """Keep the live comparators and stand in for the new file with the real Long parent."""
    _, data = synthetic_visits(file)
    study = replace(
        fixed.STUDY,
        file=file,
        starts=np.arange(8750600, 8750696).reshape(12, 8),
        presets={**fixed.PRESETS, "long_changing": "r12-long"},
        direct_file=lambda case, agent: duration_fixed.direct_file("long" if case == fixed.CANDIDATE else case, agent),
    )
    data.update({k: np.asarray(v) for k, v in installed.metadata(study).items()})
    return study, data


class FrequencyFixed(TestCase):
    def test_confirmations_have_distinct_starts_files_and_holm_families(self):
        study = fixed.STUDY
        np.testing.assert_array_equal(study.starts, np.arange(1120000, 1120096).reshape(12, 8))
        for earlier in (installed.original(), duration_fixed.STUDY):
            self.assertFalse(np.intersect1d(study.starts, earlier.starts).size)
            self.assertNotEqual(study.file.parent, earlier.file.parent)
        self.assertEqual(
            tuple(study.presets.values()),
            ("candidate", "r10-rank", "r12-changing", "r12-long-mixed", "r12-long-changing"),
        )
        self.assertEqual(len(study.tests), 6)
        self.assertEqual(study.new, ("changing", "long_mixed", "long_changing"))
        self.assertEqual(fixed.CANDIDATE, "long_changing")
        for case in ("long_mixed", "long_changing"):
            self.assertEqual(duration.initial(case, 1240), duration.initial("long_mixed", 1240))
            self.assertNotEqual(duration.path(case, 1240), duration.path("long", 1240))
        self.assertNotEqual(duration.path("long_mixed", 1240), duration.path("long_changing", 1240))

    def test_reversal_veto_applies_to_the_nominee_even_when_ordinary_control_passes(self):
        with TemporaryDirectory() as tmp:
            study, data = fixture(Path(tmp) / "trial.npz")
            rev = guards.GOALS.index("reversal")
            data["goals"][1, ..., rev] = 0.125
            data["goals"][-2, ..., rev] = -0.125
            for n in (9, 10):
                data["goals"][-1, :n, ..., rev] = 0.0
                data["goals"][-1, n:, ..., rev] = 0.25
                archive.output(study.file, **data)
                result = fixed.summary(study)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["candidate"], "long_changing")
                self.assertFalse(result["both"]["long_mixed"])
                self.assertEqual(result["passed"], n < 10)
                self.assertTrue(result["guards"]["long_changing-fit460"]["decision"]["passed"])
                self.assertEqual(
                    result["guards"]["long_changing-rank"]["decision"]["losses"], ["reversal"] if n == 10 else []
                )
                for test in result["tests"].values():
                    self.assertTrue(test["passed"])
                    self.assertEqual(test["adjusted"], 6 / 4096)
                pairs = result["descriptive"]
                self.assertEqual(set(pairs), {"long_mixed", "changing"})
                for ref, ordinary, reversal in (("changing", 0.25, 0.125), ("long_mixed", 0.125, -0.125)):
                    self.assertEqual(pairs[ref]["ordinary"]["blocks"], [ordinary] * 12)
                    self.assertEqual(pairs[ref]["reversal"]["blocks"], [-reversal] * n + [0.25 - reversal] * (12 - n))
                    self.assertNotIn("adjusted", pairs[ref]["ordinary"])
                note = fixed.results(result)
                self.assertIn(f"lost {n} of the twelve groups", note)
                self.assertIn(
                    "This triggered the reversal veto" if n == 10 else "This did not trigger the reversal veto", note
                )
                self.assertIn("Long Changing minus", note)
                self.assertIn("Long Changing passed" if n < 10 else "Long Changing did not pass", note)
                self.assertIn("Long Changing − Rank", note)
                self.assertNotIn("Long Mixed minus", note)
                self.assertNotIn("Long supplied the starting weights", note)

    def test_incompatible_file_mapping_and_previous_checkpoints_are_rejected(self):
        study, data = fixture(Path("unused"))
        installed.check(data, study)
        with self.assertRaises(ValueError):
            installed.check({**data, "seeds": duration_fixed.STARTS}, study)
        with self.assertRaisesRegex(ValueError, "Viewer weights"):
            fixed.STUDY.direct_file("long_mixed", MODELS["r12-long"].load("frozen", 0))
        if duration.path("long_changing", 1240).is_file():
            with self.assertRaisesRegex(ValueError, "Viewer weights"):
                fixed.STUDY.direct_file("long_changing", MODELS["r12-long-mixed"].load("frozen", 0))

    def test_real_clock_and_feedback_on_off_study_starts(self):
        exported = duration.path(fixed.CANDIDATE, 1240).is_file()
        study = fixed.STUDY if exported else fixture(Path("unused"))[0]
        ids = installed.identities(study)
        self.assertEqual([x["seed"] for x in ids.values()], [460, 1020, 201260, 1240, 1240])
        self.assertEqual(ids["changing"], installed.identities()["changing"])
        self.assertEqual(ids["long_mixed"], installed.identities(duration_fixed.STUDY)["long_mixed"])
        net = duration.model(fixed.CANDIDATE if exported else "long", 1240)
        seed = 8750861
        for delay in archive.DELAYS:
            row, digest, menu = installed.native(fixed.CANDIDATE, seed, "tracker", delay, presets=study.presets)
            v, calls = streaming.rollout(net, "tracker", [seed], delay, schedule=np.full((250, 1), 2))
            np.testing.assert_array_equal(calls, 2)
            np.testing.assert_allclose(row[:4], v[0, :4], atol=2e-12, rtol=0)
            self.assertAlmostEqual(row[4], v[0, 4], places=7)
            self.assertEqual(len(digest), 64)
            self.assertEqual(menu, "")
