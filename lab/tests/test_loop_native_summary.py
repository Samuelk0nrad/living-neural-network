"""Offline native reports from synthetic visits and portable public checkpoint identities."""

import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import flight_transfer as flight
from lab.continual.loop import native_summary as study
from lab.continual.loop import screen_archive, student_flight
from lab.tests.test_loop_flight_transfer import _launch, _row


def _archive(doc):
    payload = {"panel": doc, "sha256": flight._sha(flight._json(doc))}
    return gzip.compress(flight._json(payload), mtime=0)


class NativeSummaryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path("offline")
        cls.files = {}
        maps = [flight._cable(_launch(s, 38)) for s in flight.SEEDS]
        # At the last tick, a crash and a clear flight both have first_s == 20.
        clear, drift, crash = _row(), _row(unstable=(60,)), _row(999)
        for panel in ("course-flight-a", "course-twin-a"):
            screen = Path("screens", f"{panel}.json.gz")
            cls.files[cls.root / screen] = (study.ROOT / screen).read_bytes()
            ids = {}
            for file, digest in screen_archive.load(study.ROOT / screen)["manifest"]["files"].items():
                name = file.removeprefix("control-").removesuffix(".npz")
                ids[name] = digest
                weight = Path("students", f"{panel}-{name}.npz")
                cls.files[cls.root / weight] = (study.ROOT / weight).read_bytes()
            trials = []
            for header in student_flight._headers(ids):
                delay = header["delay_ms"]
                source = crash if header["sensors"] == 38 else drift if delay else clear
                rows = [dict(source, seed=s, delay_ms=delay) for s in flight.SEEDS]
                trials.append(dict(header, rows=rows))
            doc = {"protocol": student_flight._protocol(ids), "cables": maps, "trials": trials}
            cls.files[cls.root / "native" / f"{panel}.json.gz"] = _archive(doc)

    def setUp(self):
        self.data = self.files.copy()
        self.path = self.root / "native/course-twin-a.json.gz"
        self.weight = self.root / "students/course-twin-a-plain.npz"
        self.screen = self.root / "screens/course-twin-a.json.gz"
        self.enterContext(patch.object(study, "PANELS", ("course-flight-a",)))

        def read(path):
            if path not in self.data:
                raise FileNotFoundError(path)
            return self.data[path]

        def folder_paths(folder, pattern):
            return (p for p in self.data if p.parent == folder and p.match(pattern))

        self.enterContext(patch.object(Path, "read_bytes", read))
        self.enterContext(patch.object(Path, "glob", folder_paths))

    def test_all_lessons_delays_widths_and_cli(self):
        with patch.object(student_flight, "_collect", side_effect=AssertionError):
            rows = study.summary(self.root)
            md = study.results(self.root)
            with redirect_stdout(io.StringIO()) as out:
                study.main(["--directory", str(self.root), "--panels", "course-flight-a", "course-twin-a"])
        self.assertEqual(out.getvalue(), md + "\n")
        self.assertEqual(len(rows), 2 * 4 * 2 * 3)
        self.assertEqual({row["delay_ms"] for row in rows}, {0, 40, "both"})
        self.assertEqual({row["mode"] for row in rows}, {"ordinary"})
        self.assertIn("no tied-motor control", md)
        self.assertIn("2525000–2525031", md)
        self.assertIn("| course-twin-a-plain | 32 / 32 | 32 / 32 | 32 / 0 | 32 / 0 |", md)
        self.assertIn("| course-flight-a-fade | 32 / 32 | 0 / 0 | 32 / 32 | 0 / 0 |", md)
        for r in rows:
            self.assertEqual(md.count(f"| {r['name']} |"), 2)
            if r["delay_ms"] == "both":
                self.assertEqual(r["visits"], 64)
                self.assertEqual(r["contact"], 64 if r["sensors"] == 38 else 0)
                self.assertEqual(r["sustained"], 0 if r["sensors"] == 38 else 32)

    def test_panel_selection_and_missing_evidence(self):
        for names in ([], ["../other"], ["course-flight-a"] * 2):
            with self.subTest(names=names), self.assertRaises(ValueError):
                study.summary(self.root, panels=names)
        for path in (self.path, self.weight, self.screen):
            with patch.dict(self.data):
                del self.data[path]
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "course-twin-a"):
                    study.summary(self.root, panels=["course-twin-a"])
        del self.data[self.root / "native/course-flight-a.json.gz"]
        with self.assertRaisesRegex(ValueError, "course-flight-a"):
            study.summary(self.root)

    def test_rejects_resealed_unpaired_or_incomplete_panels(self):
        for bad in ("seeds", "cables", "width", "control", "delay", "order", "lesson"):
            doc = json.loads(gzip.decompress(self.data[self.path]))["panel"]
            if bad == "seeds":
                doc["protocol"]["seeds"].reverse()
            elif bad == "cables":
                doc["cables"].reverse()
            elif bad == "width":
                doc["trials"] = [t for t in doc["trials"] if t["sensors"] == 12]
            elif bad == "control":
                doc["protocol"]["control"] = "tied"
            elif bad == "delay":
                doc["trials"][1]["delay_ms"] = 0
            elif bad == "order":
                doc["trials"][0]["rows"].reverse()
            else:
                del doc["protocol"]["sha256"]["plain"]
                doc["trials"] = [t for t in doc["trials"] if t["name"] != "plain"]
            with (
                self.subTest(bad=bad),
                patch.dict(self.data, {self.path: _archive(doc)}),
                self.assertRaisesRegex(ValueError, "course-twin-a"),
            ):
                study.summary(self.root)

    def test_three_way_identity_and_checksum(self):
        payload = json.loads(gzip.decompress(self.data[self.path]))
        doc = payload["panel"]
        payload["sha256"] = "0" * 64
        with (
            patch.dict(self.data, {self.path: gzip.compress(flight._json(payload))}),
            self.assertRaisesRegex(ValueError, "checksum"),
        ):
            study.summary(self.root)
        self.data[self.weight] = b"changed"
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            study.summary(self.root)
        digest = flight._sha(self.data[self.weight])
        doc["protocol"]["sha256"]["plain"] = digest
        for trial in doc["trials"]:
            if trial["name"] == "plain":
                trial["sha256"] = digest
        self.data[self.path] = _archive(doc)
        with self.assertRaisesRegex(ValueError, "training screen"):
            study.summary(self.root)
