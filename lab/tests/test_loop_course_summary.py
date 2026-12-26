"""Offline summaries using synthetic paired traces and archived control identities."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import change_flight, cold_scan, course_summary, screen_archive


class CourseSummary(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for folder in ("launches", "changes", "screens"):
            (self.root / folder).mkdir()
        self.weights = {}
        for run in ("course-twin-a", "course-flight-a"):
            path = course_summary.ROOT / "screens" / f"{run}.json.gz"
            (self.root / "screens" / path.name).write_bytes(path.read_bytes())
            for key, digest in screen_archive.load(path)["manifest"]["files"].items():
                self.weights[run + "-" + key.removeprefix("control-").removesuffix(".npz")] = digest
        # A smaller required inventory still includes the deliberately partial sudden-base selection.
        self.enterContext(patch.object(course_summary, "LAUNCHES", {"course-twin": ("course-twin-a",)}))
        changes = {"sudden-base": ("course-flight-a", "course-twin-a")}
        self.enterContext(patch.object(course_summary, "CHANGES", changes))
        self.launches = [n for n in self.weights if n.startswith("course-twin-")]
        self.changes = [n for n in self.weights if n.endswith(("-fade", "-rattle"))]
        self.launch = self.write("course-twin", self.launches)
        self.change = self.write("sudden-base", self.changes)

    def write(self, stem, names, *, mutate=None, **options):
        meta = {"models": names, "weights": [self.weights[n] for n in names], "batch": 96, "torch": "test"}
        if stem.startswith("sudden-"):
            folder = "changes"
            meta.update(
                change_flight.PROTOCOL,
                seed=2543000,
                channels=[12],
                seconds=8,
                at=75,
                modes=list(change_flight.MODES),
                device="cpu",
                pack=1,
            )
            trace = np.ones((len(names), 1, 3, 96, 400), np.uint8)
            trace[:, :, :, 0, 10:60] = 2  # Exclude a pre-switch contact in every branch.
            trace[:, :, :, 0, 60] = 3
            trace[:, :, 1, 1, 151] = 0  # Lose and regain a prior hold without contact.
            trace[:, :, 2, 2, 160:210] = 2
            trace[:, :, 2, 2, 210] = 3  # A separate post-contact hold.
            data = {"trace": trace, "lag": np.zeros(96, bool), "ports": change_flight._ports(meta["seed"], 96)}
        else:
            folder = "launches"
            meta.update(
                seed=2530200,
                channels=[12, 38],
                seconds=20,
                modes=["own", "tied"],
                device="cuda",
                pack=4,
                metrics=list(cold_scan.METRICS),
            )
            values = np.zeros((len(names), 2, 2, 96, 8), np.float32)
            values[:, 0, 0, 0] = (0, 1000, 950, 950, 10, 5, 5, 1)
            values[:, 0, 1, 0] = (0, 250, 200, 200, 5, 0, 1, 0)
            data = {"values": values, "wiring": np.zeros((96, 2), bool)}
        if mutate:
            mutate(data)
        path = self.root / folder / f"{stem}.npz"
        np.savez_compressed(path, panel=json.dumps(meta | options), **data)
        return path

    def test_paired_markdown_and_cli(self):
        md = course_summary.results(self.root)
        self.assertIn("| 12 | 1 / 1 | 1 / 0 | 1 / 0 | 0.198 / 0.042 | 50.000% / 0.000% |", md)
        self.assertIn("| 38 | 0 / 0 | 0 / 0 | 0 / 0 | 0.000 / 0.000 | — / — |", md)
        self.assertIn("| steady | 95 / 96 | 0 | — | 5.000 | 95 | 0 | 0 / 0 | 0 |", md)
        self.assertIn("| single | 95 / 96 | 0 | 0 / 0 | 5.000 | 95 | 1 | 1 / 1 | 0 |", md)
        self.assertIn("| double | 95 / 96 | 1 | 1 / 0 |", md)
        self.assertIn("| 94 | 0 | 0 / 1 | 1 |", md)
        argv = ["course_summary", "--directory", str(self.root)]
        argv += ["--launches", "course-twin", "--changes", "sudden-base"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
            course_summary.main()
        self.assertEqual(out.getvalue(), md + "\n")

    def test_extra_panels_are_paired_and_unique_within_each_experiment(self):
        for stem, field in (("course-next", "wiring"), ("sudden-next", "lag")):
            with self.subTest(stem=stem):
                self.write(stem, ["course-flight-a-plain"], device="cuda", pack=1)
                self.assertIn("course-flight-a-plain", course_summary.results(self.root))
                self.write(stem, ["course-flight-a-plain"], mutate=lambda d, field=field: d[field].__setitem__(-1, True))
                with self.assertRaisesRegex(ValueError, "Unpaired cases"):
                    course_summary.summary(self.root)
                extra = self.write(stem, ["course-twin-a-fade"])
                with self.assertRaisesRegex(ValueError, "Duplicate model"):
                    course_summary.summary(self.root)
                extra.unlink()

    def test_rejects_mismatched_metadata_inventory_weights_and_traces(self):
        for options in (
            {"seed": 1},
            {"channels": [12]},
            {"modes": ["own"]},
            {"seconds": 5},
            {"device": "cpu"},
            {"weights": ["f" * 64] * 4},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.write("course-twin", self.launches, **options)
                course_summary.summary(self.root)
        self.write("course-twin", self.launches[1:])
        with self.assertRaisesRegex(ValueError, "inventory"):
            course_summary.summary(self.root)
        self.write("course-twin", self.launches)
        for options in (
            {"at": 76},
            {"seed": 1},
            {"modes": ["steady", "single"]},
            {"mutate": lambda d: d["trace"].__setitem__((0, 0, 1, 0, 1), 0)},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.write("sudden-base", self.changes, **options)
                course_summary.summary(self.root)

    def test_missing_and_corrupt_evidence_fails_closed(self):
        for path in (self.launch, self.change, self.root / "screens/course-twin-a.json.gz"):
            original = path.read_bytes()
            path.unlink()
            with self.subTest(missing=path.name), self.assertRaises(ValueError):
                course_summary.summary(self.root)
            path.write_bytes(original[:25])
            with self.subTest(corrupt=path.name), self.assertRaises(ValueError):
                course_summary.summary(self.root)
            path.write_bytes(original)
