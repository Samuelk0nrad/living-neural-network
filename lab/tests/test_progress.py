import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lab import progress
from lab.watch.server import make_app
from lab.watch.session import Session


class ProgressTests(unittest.TestCase):
    def test_only_completed_trials_count_and_the_run_is_removed(self):
        routes = {route.path: route.endpoint for route in make_app(Session()).routes if hasattr(route, "endpoint")}
        get = routes["/api/runs"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(progress, "DIRECTORY", Path(tmp)):
            self.assertEqual(get(), [])
            with progress.Progress("trial", 3) as run:
                self.assertEqual(get()[0]["done"], 0)
                run.completed("arm", 3, SimpleNamespace(error="", faults=0))
                run.completed("tracker", 1, SimpleNamespace(error="stopped", faults=2))
                row, = get()
                self.assertEqual((row["name"], row["done"], row["total"], row["failed"]), ("trial", 2, 3, 1))
                self.assertEqual(row["last"], "tracker · seed 1")
                self.assertNotIn("scores", row)
            self.assertEqual(get(), [])

    def test_unfinished_and_corrupt_files_never_replace_a_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(progress, "DIRECTORY", Path(tmp)):
            with self.assertRaises(RuntimeError), progress.Progress("trial", 2):
                raise RuntimeError("interrupted")
            Path(tmp, f"{os.getpid()}.json").write_text("truncated")
            Path(tmp, "draft.tmp").write_text("{}")
            self.assertEqual(progress.current(), [])
