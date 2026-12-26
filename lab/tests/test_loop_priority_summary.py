"""Small synthetic public-panel records. No model, simulator or training cache."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import arm_keep, cold_scan
from lab.continual.loop import priority_summary as study


class PrioritySummary(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for folder in ("launches", "arms"):
            (self.root / folder).mkdir()
        self.docs, weights = {}, {}
        for panel in study.PANELS:
            run = f"priority-{panel}-a"
            review = panel == "review"
            files, lessons = {}, []
            for name, kind in study.LANES.items():
                lessons.append(
                    {
                        "name": name,
                        "priority": kind,
                        "replay": 0.5 if review else 0,
                        "replay_source": "better",
                        "interaction": 1,
                        "feedback": 1,
                        "scale": 1,
                        "teacher": 0,
                    }
                )
                label = f"{run}-{name}"
                weights[label] = files[f"control-{name}.npz"] = hashlib.sha256(label.encode()).hexdigest()
            cfg = dict(study.PRACTICE, seed=2491000, lessons=lessons, replay_count=512 if review else 0)
            m = {
                "study": cfg,
                "files": files,
                "parent": study.RECENT,
                "optimizer": "AdamW, zero weight decay, fresh per phase",
            }
            if review:
                m["replay"] = {"previous": study.OLDER}
            self.docs[run] = {"name": run, "manifest": m, "replay": study.EVAL}
        self.enterContext(patch.object(study.screen_archive, "load", side_effect=lambda p: self.docs[p.name[:-8]]))
        self.enterContext(patch.object(study, "BOOT", 128))

        # Different label orders exercise joins in both archives.
        self.meta = {
            "models": list(reversed(weights)),
            "weights": list(reversed(weights.values())),
            "batch": 96,
            "seed": 2530200,
            "seconds": 20,
            "channels": [12, 38],
            "modes": ["own", "tied"],
            "pack": 1,
            "device": "cpu",
            "torch": "test",
            "metrics": list(cold_scan.METRICS),
        }
        self.wiring = np.zeros((96, 2), bool)
        self.wiring[:53, 1] = True
        self.enterContext(patch.object(study, "WIRING", hashlib.sha256(self.wiring.tobytes()).hexdigest()))
        self.values = np.zeros((10, 2, 2, 96, len(cold_scan.METRICS)), np.float32)
        self.values[..., 1] = 1000
        self.values[..., 1, :, 2:4] = 950  # Every tied result differs from the ordinary commands.

        def flight(label, width, ticks):
            self.values[self.meta["models"].index(f"priority-{label}"), width, 0, :, 2:4] = np.asarray(ticks)[..., None]

        base = np.arange(96) * 5
        flight("fresh-a-plain", 0, base)
        flight("fresh-a-delay", 0, base + np.where(self.wiring[:, 1], 100, 50))
        flight("fresh-a-lagged", 0, base + 150)
        flight("review-a-hard", 1, 950)
        flight("review-a-rolled", 1, 949)
        self._write()

        ids = {"parent": study.OLDER["sha256"], **weights}
        starts = {"seeds": np.arange(53), "targets": np.zeros((53, 2))}
        self.enterContext(patch.object(arm_keep, "START_SHA", arm_keep.reach_switch._digest(starts)))
        full = np.ones((11, 2, 53, len(arm_keep.reach.FIELDS)))
        hit = np.zeros(full.shape[:-1], bool)
        hit[0, :, :3] = True
        hit[list(ids).index("priority-fresh-a-delay"), 1, 2:6] = True
        for key in ("best", "worst", "late"):
            arm_keep._column(full, key)[:] = ~hit
        arm_keep._column(full, "inside")[:] = hit
        data = {k: np.asarray(v) for k, v in arm_keep.HEADER.items()}
        data.update(
            starts,
            labels=np.array(list(ids)),
            sha256=np.array(list(ids.values())),
            full=full,
            rotated=full,
            inside=np.repeat(hit[..., None].astype(np.uint8) * 255, arm_keep.TICKS // 8, axis=-1),
            baseline=np.zeros((2, 2, *full.shape[2:])),
        )
        np.savez(self.root / "arms/priority.npz", **data, digest=arm_keep._digest(data))

    def _write(self):
        np.savez(
            self.root / "launches/course-priority.npz",
            panel=json.dumps(self.meta),
            wiring=self.wiring,
            values=self.values,
        )

    def test_matched_lag_intervals_width_and_arm_retention(self):
        data = study.summary(self.root)
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["counts"], {"all": 96, "0": 43, "40": 53})
        self.assertEqual(len(data["scores"]), 10)
        pairs = {(r["panel"], r["difference"]): r for r in data["contrasts"]}
        self.assertEqual(len(pairs), 8)
        row = pairs["fresh", "delay − plain"]
        # The baseline varies across starts. Only paired differences have zero spread in each stratum.
        self.assertEqual(row["40"]["interval"], [[2, 2], [0, 0]])
        self.assertEqual(row["0"]["interval"], [[1, 1], [0, 0]])
        self.assertAlmostEqual(row["all"]["stable_s"][0], 149 / 96)
        self.assertEqual(pairs["fresh", "delay − lagged"]["40"]["stable_s"], [-1, 0])
        self.assertEqual(pairs["review", "hard − rolled"]["40"]["sustained"], [0, 53])
        self.assertEqual(pairs["review", "hard − plain"]["0"]["stable_s"], [0, 19])
        self.assertEqual(row["arm_holds"], [0, 4])
        self.assertEqual(data["scores"][1]["arm"]["retained"], [0, 1])
        self.assertEqual(data["parent"]["holds"], [3, 3])
        md = study.results(self.root)
        self.assertIn("| fresh | delay − plain | 12 | +1.552", md)
        self.assertIn("| review | hard − rolled | 38 | +0.020 [+0.020, +0.020]", md)
        self.assertIn("| fresh | delay | 0 / 4 | 0 / 1 |", md)

    def test_reject_unmatched_flights_and_controls(self):
        for change, detail in (
            ({"seed": 1}, "protocol"),
            ({"weights": list(reversed(self.meta["weights"]))}, "identities"),
        ):
            with patch.dict(self.meta, change), self.assertRaisesRegex(ValueError, detail):
                self._write()
                study.summary(self.root)
        self.wiring[[1, 60]] = self.wiring[[60, 1]]
        self._write()
        with self.assertRaisesRegex(ValueError, "wiring"):
            study.summary(self.root)

    def test_reject_changed_recipe_or_wrong_arm_parent(self):
        review = self.docs["priority-review-a"]["manifest"]
        for target, changes, detail in (
            (review["study"], {"seed": 1}, "schedule"),
            (review["study"]["lessons"][2], {"priority": "delay"}, "lesson"),
            (review["study"]["lessons"][3], {"replay": 0}, "lesson"),
            (review["replay"], {"previous": study.RECENT}, "sources"),
        ):
            with patch.dict(target, changes), self.assertRaisesRegex(ValueError, detail):
                study.summary(self.root)
        with patch.object(study, "OLDER", study.RECENT), self.assertRaisesRegex(ValueError, "arm identities"):
            study._arms(self.root, dict(zip(self.meta["models"], self.meta["weights"], strict=True)))


if __name__ == "__main__":
    unittest.main()
