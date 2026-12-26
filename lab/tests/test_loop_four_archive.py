"""Transport, protocol and lineage checks using a small public stand-in for remote results."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import four_archive as study
from lab.continual.loop import four_physics, four_primary, four_selection
from lab.continual.loop.four_device.queue_four import encode, save_result, sha
from lab.continual.loop.screen_archive import _original


class FourTransport(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.train, self.score = self.base / "train", self.base / "score"
        self.train.mkdir()
        self.score.mkdir()
        self.key = "pair-1241"
        root = study.parents.ROOT / "local-study"
        self.doc = study.screen_archive.load(root / "screens" / "course-twin-a.json.gz")
        data = self.doc["manifest"]
        origin = data["parent"]["sha256"]
        self.job = {"study": data["study"], "parent": origin + ".npz", "parent_sha256": origin}
        self.schedule = {"jobs": {self.key: self.job}, "parents": {"original.npz": origin}}
        paths = {name: root / "students" / name.replace("control-", "course-twin-a-") for name in data["files"]}
        for name in ("manifest.json", "plan.json", "control.json"):
            path = paths[name] = self.base / name
            path.write_bytes(_original(data | {"files": {}} if name == "plan.json" else data))
        self.training = self.train / (self.key + ".zip")
        save_result(self.training, self.key, self.job, paths, training_s=2.0, torch=data["torch"])
        # Exercise the transport only. Repackage an existing desktop panel as
        # an own-only fixture under test metadata, never as observed outcomes.
        with np.load(root / "launches" / "course-twin.npz", allow_pickle=False) as archive:
            samples = dict(archive)
        meta = study.cold_scan.validate(samples)
        meta.update(seed=2534500, models=["plain", "label", "fade", "rattle"], modes=["own"], pack=1, device="cpu")
        self.launches = dict(
            samples, panel=np.array(json.dumps(meta, sort_keys=True)), values=samples["values"][:, :, :1]
        )
        self.save_scores()
        self.destination = self.base / "out"
        scores = {"train": {self.key: "done"}, "score": {self.key: "done"}}
        counts = {k: {"done": 1, "failed": 0, "running": 0, "deferred": 0} for k in scores}
        self.status = {
            "stages": scores,
            "counts": counts,
            "plan": sha(encode(self.schedule)),
            "tiny": False,
            "jobs": 1,
            "final": True,
            "failed": {"train": [], "score": []},
            "started": 1000,
            "elapsed_s": 12,
        }
        (self.base / "summary.json").write_bytes(encode(self.status))

    def save_scores(self, record=None):
        data = self.doc["manifest"]
        report = self.doc["report"]
        paths = {n: self.base / n for n in ("flight.npz", "flight.json", "transfer.json")}
        np.savez_compressed(paths["flight.npz"], **self.launches)
        paths["transfer.json"].write_bytes(_original(report))
        paths["flight.json"].write_bytes(_original(list(study.cold_scan.summary(self.launches))))
        original = study.members(self.training, self.key, self.job)
        save_result(
            self.score / (self.key + ".zip"),
            self.key,
            self.job,
            paths,
            scoring_s=1,
            training_record=record or sha(encode(original)),
            models=data["files"],
        )

    def mock_run(self):
        raw = self.doc["report"]["control"]
        ref = (study._expected_pairs(raw), self.launches["wiring"].tobytes())
        rewards = {k: {"parent": d["plain"]} for k, d in raw["act"]["by_family"].items()}
        flights = [dict(s, name="parent") for s in study.four_stats.flight_rows(self.launches) if s["name"] == "plain"]
        parents = {self.job["parent_sha256"]: (rewards, flights)}
        self.enterContext(patch.object(study, "plan", return_value=self.schedule))
        self.enterContext(patch.object(study, "_ordered", side_effect=lambda s: s["jobs"].items()))
        self.enterContext(patch.object(study, "_parents", return_value=(parents, ref)))
        self.enterContext(patch.object(study.parents, "files", return_value=[]))
        study.ingest(self.base, self.base, self.destination)

    def test_release_plan(self):
        schedule = study.plan()
        self.assertEqual(len(schedule["parents"]), 24)
        self.assertEqual(len(list(study._ordered(schedule))), 240)
        self.assertEqual(
            schedule["jobs"]["joint-1241"]["parent_sha256"],
            next(v for k, v in schedule["parents"].items() if k.endswith("/long_1240.npz")),
        )

    def test_compact_roundtrip_and_selection(self):
        self.mock_run()
        rows, _, audit = study.read(self.destination)
        self.assertEqual(len(rows), 4)
        self.assertEqual(audit["weights"]["compared"], 0)
        self.assertIsNone(four_selection.selection(rows)["winner"])
        self.assertEqual(four_primary.primary(rows)["launches"]["all"], 96)
        self.assertTrue(four_physics.physics(rows)["missing"])
        path = self.base / "picked.npz"
        study.extract(self.base, self.key, "label", path, directory=self.destination)
        self.assertEqual(sha(path.read_bytes()), self.doc["manifest"]["files"]["control-label.npz"])
        (self.destination / "launches" / "foreign.npz").touch()
        with self.assertRaisesRegex(ValueError, "launches"):
            study.read(self.destination)

    def test_mismatched_training_record_is_rejected(self):
        self.save_scores("f" * 64)
        with self.assertRaisesRegex(ValueError, "score lineage"):
            self.mock_run()
        self.assertFalse(self.destination.exists())

    def test_different_draws_are_rejected(self):
        original = self.doc["report"]["control"]
        protocol = original["pulse1"]["protocol"]
        protocol["history"] += 1
        with self.assertRaisesRegex(ValueError, "pulse history"):
            study._expected_pairs(original)

    def test_reject_incomplete_or_foreign_job(self):
        self.status["stages"]["score"][self.key] = "deferred"
        (self.base / "summary.json").write_bytes(encode(self.status))
        with self.assertRaisesRegex(ValueError, "outcome counts"):
            study._run_status(self.base, self.schedule)
        self.job["study"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "run plan"):
            study._run_status(self.base, self.schedule)
