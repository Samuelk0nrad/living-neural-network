"""The fixed study and its stop/restart rules are verifiable without an accelerator."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lab.continual.loop.four_device import queue_four as queue
from lab.continual.loop.four_device import study_plan


class FourDevice(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {"RUN_START": "1800000000"}))
        self.now = self.enterContext(patch.object(queue.time, "time", return_value=1800000010))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.job = {"example": True}
        self.plan = {"jobs": {"a": self.job}, "queues": [["a"], [], [], []]}

    def test_budget_and_independent_rows(self):
        rows = list(study_plan.assignments())
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({k for _, k, _, _ in rows}), 240)
        self.assertEqual(len({p for _, _, p, _ in rows}), 24)
        self.assertEqual(sum(v["goals"] + v["pre"] for _, _, _, v in rows), 974848)
        seen = set()
        for lane, key, parent, spec in rows:
            self.assertEqual(spec["goals"] % sum(spec["windows"]), 0)
            self.assertEqual(len(spec["lessons"]), 4)
            self.assertEqual(len({x["name"] for x in spec["lessons"]}), 4)
            identity = (parent, json.dumps(spec, sort_keys=True))
            self.assertNotIn(identity, seen)
            seen.add(identity)
        for i in range(4):
            q = [k for slot, k, _, _ in rows if slot == i]
            self.assertEqual([k.rsplit("-", 1)[0] for k in q[:4]], ["launch", "pair", "fast", "contrast"])
        launch = [(parent, spec["seed"]) for _, k, parent, spec in rows if k.startswith("launch-")]
        self.assertEqual(len({p for p, _ in launch}), 8)
        self.assertEqual(len({s for _, s in launch}), 8)

    def test_stop_after_slow_progress_write(self):
        worker = queue.Queue(self.plan, self.root, True)
        self.now.return_value = worker.until - 0.1
        original = worker.status

        def slow(*args, **kwargs):
            original(*args, **kwargs)
            self.now.return_value = worker.until + 0.01

        with patch.object(worker, "status", slow), patch.object(subprocess, "run") as call:
            self.assertFalse(worker.invoke("train", "a", ""))
            call.assert_not_called()
        self.assertEqual(worker.stages["train"]["a"], "deferred")

    def test_restore_cannot_extend_deadline_or_change_study(self):
        queue.Queue(self.plan, self.root, True).status()
        with patch.dict(os.environ, {"RUN_START": "1800000100"}), self.assertRaises(ValueError):
            queue.Queue(self.plan, self.root, True)
        self.job["new"] = 1
        with self.assertRaises(ValueError):
            queue.Queue(self.plan, self.root, True)

    def test_incomplete_score_is_never_an_independent_result(self):
        folder = self.root / "score"
        path = folder / "a.zip"
        sample = self.root / "manifest.json"
        sample.write_text(json.dumps({"files": {"control-a.npz": hashlib.sha256(b"a").hexdigest()}}))
        worker = queue.Queue(self.plan, self.root, True)
        queue.save_result(self.root / "train" / "a.zip", "a", self.job, {"manifest.json": sample})
        queue.save_result(path, "a", self.job, {"flight.json": sample}, training_record="stale", models={})
        self.now.return_value = worker.until + 1
        self.assertFalse(worker.invoke("score", "a", ""))
        self.assertFalse(path.exists())
        self.assertTrue(path.with_suffix(".invalid").exists())

    def test_failed_scoring_is_reported(self):
        worker = queue.Queue(self.plan, self.root, True)

        def stages(stage, key, device):
            worker.status(stage, key, "done" if stage == "train" else "failed")
            return stage == "train"

        with patch.object(worker, "invoke", stages), self.assertRaisesRegex(RuntimeError, "score"):
            worker.run()
        self.assertTrue(queue.read(self.root / "summary.json")["final"])
