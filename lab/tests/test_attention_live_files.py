"""Verify viewer-only loads and exact development-file provenance without running a policy."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual import file_trials
from lab.continual.attention import live_files, trust

# Independent source paths. Several studies save identically named predictor files.
SOURCES = {
    "r7-wide": "width/inverse/largest-signed",
    "r7-practice": "volume/repeat/large-attention",
    "r7-direction": "physics/direction/small-attention",
    "r7-signed": "scale/small-signed",
    "r7-small": "scale/small-original",
    "r7-medium": "scale/medium-original",
    "r7-attention": "scale/small-attention",
    "r7-large-attention": "scale/large-attention",
    "r7-wide-base": "scale/largest-signed",
    "r7-sensors": "density/expanded-features-signed",
    "r7-goals": "twins/source-labels/small-signed",
    "r7-mirror": "twins/opposite-contrast/small-signed",
    "r7-history8": "horizon/signed-8",
    "r7-history32": "horizon/signed-32",
    "r7-history128": "horizon/signed-128",
    "r7-transformer": "trust/attention",
}


class LiveFilesTests(unittest.TestCase):
    def test_published_files_match_training_and_assessment_archives(self):
        live_files.check()
        specs = live_files.SPECS
        self.assertEqual(list(specs), list(SOURCES))
        self.assertEqual(len({s["label"] for s in specs.values()}), len(specs))
        self.assertEqual(len({s["sha256"] for s in specs.values()}), len(specs))
        for key, spec in specs.items():
            with self.subTest(key=key):
                self.assertIn(spec["reference"], set(specs) | {"adaptive", "selected"})
                self.assertNotEqual(spec["reference"], key)
                self.assertTrue(spec["description"].startswith("Demo · training seed 341."))
                self.assertTrue((trust.FOLDER / spec["report"]).is_file())
                self.assertEqual(Path(spec["file"]).parent, Path("live"))
                self.assertEqual(file_trials.fingerprint(trust.FOLDER / spec["file"]), spec["sha256"])

    def test_only_numeric_files_needed_for_frozen_viewer(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "round-7"
            shutil.copytree(trust.FOLDER / "live", folder / "live")
            (folder.parent / "round-6").mkdir()
            shutil.copyfile(trust.FOLDER / live_files.BASE_FILE, folder / live_files.BASE_FILE)
            with patch.object(Path, "read_text", side_effect=AssertionError("Viewer read a results archive")):
                for key, spec in live_files.SPECS.items():
                    with self.subTest(key=key):
                        net = live_files.load(key, folder)
                        self.assertEqual(sum(w.size for w in net.weights), spec["parameters"])
                        self.assertTrue(all(not w.flags.writeable for w in net.weights))
                        history = int(key.removeprefix("r7-history")) if key.startswith("r7-history") else 8
                        self.assertEqual(net.history, history)
                        self.assertEqual(net.reward_window, 8 if key.startswith("r7-history") else 18)
                        self.assertEqual(net.penalty, 0.001)
                        self.assertEqual(spec["adaptive"], bool(getattr(net, "held", 0)))

    def test_copy_from_source_layout_and_reject_wrong_original(self):
        # Reconstruct the cache layout from the pinned bytes to exercise --copy even on a clean checkout.
        with TemporaryDirectory() as temp:
            folder, cache = Path(temp) / "round-7", Path(temp) / "cache"
            (folder / "data").mkdir(parents=True)
            (folder.parent / "round-6").mkdir()
            shutil.copyfile(trust.FOLDER / live_files.BASE_FILE, folder / live_files.BASE_FILE)
            for key, source in SOURCES.items():
                path = cache / f"{source}-341.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(trust.FOLDER / live_files.SPECS[key]["file"], path)
                study = "memory" if key == "r7-transformer" else source.split("/")[0]
                archive = folder / "data" / f"{study}.json"
                if not archive.exists():
                    shutil.copyfile(trust.FOLDER / "data" / archive.name, archive)
            live_files.check(folder, verify=cache, copy=True)
            for key, source in SOURCES.items():
                path = folder / live_files.SPECS[key]["file"]
                self.assertEqual(path.read_bytes(), (cache / f"{source}-341.npz").read_bytes(), key)
            (cache / "width/inverse/largest-signed-341.npz").write_bytes(b"wrong file")
            with self.assertRaisesRegex(ValueError, "source checkpoint"):
                live_files.check(folder, verify=cache)

    def test_reject_swaps_corruption_and_wrong_parameter_count(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "round-7"
            (folder / "live").mkdir(parents=True)
            spec = live_files.SPECS["r7-small"]
            path = folder / spec["file"]
            path.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "Different weights"):
                live_files.load("r7-small", folder)
            with np.load(trust.FOLDER / spec["file"], allow_pickle=False) as archive:
                saved = dict(archive)
            for bad in (saved["w0"].reshape(-1, 1, 1), np.full_like(saved["w0"], np.nan)):
                np.savez(path, **{**saved, "w0": bad})
                with patch.dict(spec, sha256=file_trials.fingerprint(path)), self.assertRaises(ValueError):
                    live_files.load("r7-small", folder)
            with patch.dict(spec, parameters=1), self.assertRaisesRegex(ValueError, "Unexpected predictor"):
                live_files.load("r7-small", trust.FOLDER)
            rule = live_files.SPECS["r7-transformer"]["file"]
            shutil.copyfile(trust.FOLDER / rule, folder / rule)
            (folder.parent / "round-6").mkdir()
            (folder / live_files.BASE_FILE).write_bytes(b"wrong source")
            with self.assertRaisesRegex(ValueError, "Round 6 base"):
                live_files.load("r7-transformer", folder)
