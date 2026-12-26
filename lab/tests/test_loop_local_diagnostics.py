"""Cross-check a starter checkpoint and its two anonymous policy descendants."""

import gzip
import json
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_diagnostics as diag
    from lab.continual.loop import local_study, pulse, train


@skipUnless(find_spec("torch"), "Torch training only")
class LocalDiagnostics(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        base = Path(self.enterContext(TemporaryDirectory()))
        self.folder = base / "tiny_run"
        self.origin = base / "initial.npz"
        self.alt = base / "alt.npz"
        self.cfg = local_study.Study(
            seed=770,
            lessons=(pulse.Lesson("first"), pulse.Lesson("second", refresh=0.1)),
            batch=4,
            steps=4,
            pre=0,
            goals=1,
            shapes=(local_study.BASIC,),
            width=6,
        )
        recipe = self.cfg.recipe()
        net, _ = train._initialize(recipe, None, "cpu")
        for path, step in [(self.origin, 2), (self.alt, 3)]:
            train.save(path, net, recipe, step, [])
        with redirect_stdout(StringIO()):
            local_study.run(self.cfg, self.folder, initial=self.origin)

    def test_equal_checkpoint_bytes_and_explicit_replay_are_required(self):
        path = self.folder / "result.json.gz"
        options = {"seed": 3838, "batch": 2, "batches": 1}
        with self.assertRaises(ValueError):
            diag.measure(self.folder, "displacement", parent=self.alt, **options)
        report = diag.measure(self.folder, "displacement", parent=self.origin, **options)
        self.assertEqual(report["weights"]["parent"], local_study.digest(self.origin))
        self.assertEqual(set(report["results"]), {"arm", "flight", "thrust"})
        for row in report["results"].values():
            self.assertEqual(set(row["by_lesson"]), {"first", "second", "parent"})
            self.assertEqual(row["protocol"]["fit"], 770)
        diag.save(path, report)
        with self.assertRaises(FileExistsError):
            diag.save(path, report)
        self.assertEqual(json.loads(gzip.decompress(path.read_bytes())), report)
        diag.save(path, diag.measure(self.folder, "displacement", parent=self.origin, **options), replay=True)
        with self.assertRaises(ValueError):
            diag.save(path, {**report, "stage": "physics"}, replay=True)

    def test_shift_draws_one_batch_per_body(self):
        with self.assertRaises(ValueError):
            diag.measure(self.folder, "shift", seed=770, batch=2, batches=2)
        report = diag.measure(self.folder, "shift", seed=770, batch=2, batches=1)
        self.assertEqual(set(report["weights"]), {"first", "second"})
        for treatment in report["results"]["raw"].values():
            for lesson in treatment.values():
                self.assertEqual(lesson["delta"]["pre"], [0.0] * 8)

    def test_reject_ambiguous_measurements(self):
        for kind, batches in [("none", 1), ("displacement", 101), ("displacement", 0)]:
            with self.assertRaises(ValueError):
                diag.measure(self.folder, kind, seed=1, batches=batches)
