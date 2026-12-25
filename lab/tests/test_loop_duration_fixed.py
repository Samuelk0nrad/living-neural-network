"""Use off-study starts and synthetic visits to check the second viewer comparison."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from lab.continual.loop import archive, duration, guards, installed, streaming
from lab.continual.loop import duration_fixed as fixed
from lab.watch.experiment import MODELS


def fixture(file):
    """Stand in for new viewer registrations with two older full-rate files."""
    aliases = {"mixed": "mixed", "long": "physics", "long_mixed": "changing"}
    study = replace(
        fixed.STUDY,
        file=file,
        starts=np.arange(8750300, 8750396).reshape(12, 8),
        presets={**fixed.PRESETS, **{k: installed.PRESETS[v] for k, v in aliases.items()}},
        direct_file=lambda case, agent: installed.direct_file(aliases[case], agent),
    )
    data = {k: np.asarray(v) for k, v in installed.metadata(study).items()}
    for k, axes in installed.SHAPES.items():
        shape = len(study.cases), *study.starts.shape, *axes
        if k in ("menus", "actions"):
            data[k] = np.full(shape, "6" * 64)
        else:
            data[k] = np.zeros(shape)
            for n in range(2, len(study.cases)):
                data[k][n] = (n - 1) / 8
    data["menus"][2:] = ""
    data["values"][..., 3] = 0
    data["lag"][..., 3] = 0
    return study, data


class DurationFixed(TestCase):
    def test_population_and_original_comparison_are_disjoint(self):
        study = fixed.STUDY
        np.testing.assert_array_equal(study.starts, np.arange(1090000, 1090096).reshape(12, 8))
        previous = installed.original()
        self.assertEqual(previous.tests, installed.TESTS)
        self.assertEqual(previous.cases, installed.CASES)
        self.assertEqual(len(previous.tests), 12)
        self.assertFalse(np.intersect1d(previous.starts, study.starts).size)
        self.assertNotEqual(study.file.parent, previous.file.parent)
        self.assertEqual(
            tuple(study.presets.values()), ("candidate", "r10-rank", "r12-mixed", "r12-long", "r12-long-mixed")
        )
        self.assertEqual(study.new, ("mixed", "long", "long_mixed"))
        self.assertEqual(len(study.tests), 6)
        with self.assertRaises(ValueError):
            replace(study, starts=np.zeros_like(study.starts))
        with self.assertRaises(ValueError):
            replace(study, presets={**study.presets, "rank": "candidate"})

    def test_new_loader_must_match_the_actual_training_file(self):
        net = duration.model("long", 1240)
        self.assertEqual(
            fixed.direct_file("long", SimpleNamespace(model=net)), (1240, archive.digest(duration.path("long", 1240)))
        )
        for bad in [replace(net, read_bias=net.read_bias + 1), replace(net, attention=not net.attention)]:
            with self.assertRaisesRegex(ValueError, "Viewer weights"):
                fixed.direct_file("long", SimpleNamespace(model=bad))

    def test_holm_family_descriptive_contrasts_and_vetoes_stay_separate(self):
        with TemporaryDirectory() as tmp:
            study, data = fixture(Path(tmp) / "trial.npz")
            archive.output(study.file, **data)
            s = fixed.summary(study)
            json.dumps(s, allow_nan=False)
            self.assertTrue(s["passed"])
            self.assertEqual(s["candidate"], "long_mixed")
            self.assertEqual(set(s["tests"]), set(study.tests))
            for result in s["tests"].values():
                self.assertEqual(result["adjusted"], 6 / 4096)
            for ref, expected in [("mixed", 0.25), ("long", 0.125)]:
                for field in ("ordinary", "reversal"):
                    difference = s["descriptive"][ref][field]
                    self.assertEqual(difference["blocks"], [expected] * 12)
                    self.assertNotIn("adjusted", difference)
            self.assertIn("Long Mixed passed", fixed.results(s))
            data["goals"][-1, ..., guards.GOALS.index("reversal")] = -0.5
            data["values"][-1, 0, 0, archive.BODIES.index("raw_drone"), 0, 3] = 1
            archive.output(study.file, **data)
            s = fixed.summary(study)
            self.assertFalse(s["passed"])
            self.assertTrue(s["both"]["mixed"] and s["both"]["long"])
            self.assertEqual(s["descriptive"]["mixed"]["reversal"]["gain"], -0.625)
            for ref in installed.CONTROLS:
                label = "long_mixed-" + ref
                self.assertTrue(s["tests"][label]["passed"])
                self.assertEqual(s["guards"][label]["decision"]["losses"], ["reversal"])
                self.assertEqual(s["guards"][label]["decision"]["increased"], ["raw_drone"])
            self.assertIn("Long Mixed did not pass", fixed.results(s))
            with self.assertRaises(FileExistsError):
                installed.evaluate(1, study=study)

    def test_archive_rejects_relabelled_files_starts_menus_and_time(self):
        study, data = fixture(Path("unused"))
        installed.check(data, study)
        for key in ("identities", "seeds", "tests", "menus", "actions", "lag"):
            with self.subTest(key=key):
                v = data[key].copy()
                if key == "lag":
                    v[-1, 0, 0, 1, 0, 1] = 0.5
                else:
                    v.flat[0] = 0 if key == "seeds" else ""
                with self.assertRaises(ValueError):
                    installed.check({**data, key: v}, study)

    def test_live_presets_follow_their_own_network_at_both_motor_delays(self):
        seed = 8750498
        # Exercise all five slots even before the two new files are installed.
        exported = duration.path("long_mixed", 1240).is_file()
        study = fixed.STUDY if exported else fixture(Path("unused"))[0]
        ids = installed.identities(study)
        if exported:
            self.assertEqual([rec["seed"] for rec in ids.values()], [460, 1020, 201260, 1240, 1240])
        for case in study.new:
            if exported and case != "mixed":
                model = duration.model(case, 1240)
            else:
                model = MODELS[study.presets[case]].load("frozen", seed).model
            for delay in archive.DELAYS:
                row, actions, menus = installed.native(case, seed, "rover", delay, presets=study.presets)
                expected, calls = streaming.rollout(model, "rover", [seed], delay, schedule=np.full((250, 1), 2))
                np.testing.assert_array_equal(calls, 2)
                np.testing.assert_allclose(row[:4], expected[0, :4], atol=2e-12, rtol=0)
                self.assertAlmostEqual(row[4], expected[0, 4], places=7)
                self.assertEqual(len(actions), 64)
                self.assertEqual(menus, "")
