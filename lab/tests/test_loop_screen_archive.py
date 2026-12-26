"""Portable local development evidence and its boundary with actual model replay."""

import gzip
import hashlib
import json
import subprocess
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from lab.continual.loop import screen_archive as archive


def digest(obj):
    raw = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def repack(path, doc):
    path.write_bytes(gzip.compress(json.dumps(doc).encode(), mtime=0))


class OfflineChecks(TestCase):
    def test_zero_effect_ratios_are_null_but_prediction_error_still_counts(self):
        zero = {
            "count": 1,
            "nonzero": 0,
            "finite": True,
            "actual_rms": 0,
            "predicted_rms": 2,
            "direction": None,
            "skill": None,
            "gain": None,
        }
        perfect = {
            "count": 1,
            "nonzero": 1,
            "finite": True,
            "actual_rms": 2,
            "predicted_rms": 2,
            "direction": 1,
            "skill": 1,
            "gain": 1,
        }
        pooled = dict(perfect, count=2, actual_rms=2**0.5, gain=2**0.5, skill=0)
        archive._score(zero, 1)
        archive._score(pooled, 2)
        archive._pooled(pooled, [zero, perfect])
        with self.assertRaises(ValueError):
            archive._score(dict(zero, gain=0), 1)
        with self.assertRaises(ValueError):
            archive._pooled(dict(pooled, skill=1), [zero, perfect])

    def test_duplicate_keys_and_invalid_documents(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "screen.gz"
            for bad in (b'{"format":"v1","format":"v1"}', b"{}", b"[]", b"null"):
                path.write_bytes(gzip.compress(bad))
                with self.subTest(data=bad), self.assertRaises(ValueError):
                    archive.load(path)
            path.write_bytes(gzip.compress(b"{}")[:-3])
            with self.assertRaisesRegex(ValueError, "gzip"):
                archive.load(path)


@skipUnless(find_spec("torch"), "Tiny CPU training and local evaluation")
class ScreenArchive(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.loop import local_compare, local_study, pulse

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.folder = cls.root / "sprint" / "tiny"
        cls.raw = cls.root / "tiny.json"
        cls.options = {"seed": 2320060, "batch": 2, "steps": 5, "history": 1}
        cfg = local_study.Study(
            seed=2260060,
            lessons=(pulse.Lesson("first"), pulse.Lesson("joint", couple=True)),
            shapes=(local_study.BASIC,),
            width=4,
            batch=2,
            steps=4,
            pre=1,
            goals=1,
            horizon=2,
        )
        with torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()):
            local_study.run(cfg, cls.folder)
            cls.report = local_compare.measure(cls.folder, raw=True, **cls.options)
            local_study.write(cls.raw, cls.report)
        cls.manifest = json.loads((cls.folder / "manifest.json").read_bytes())

    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.temp / "screen.json.gz"

    def test_live_round_trip_is_byte_stable_and_replay_arguments_work(self):
        import torch

        from lab.continual.loop import local_compare

        doc = archive.write(self.folder, self.raw, self.path, **self.options)
        second = self.temp / "second.gz"
        archive.write(self.folder, self.raw, second, **self.options)
        self.assertEqual(self.path.read_bytes(), second.read_bytes())
        self.assertNotIn(str(self.root).encode(), gzip.decompress(self.path.read_bytes()))
        self.assertEqual(doc["manifest"], self.manifest)
        self.assertEqual(doc["report"], self.report)
        self.assertEqual(doc["report_sha256"], hashlib.sha256(self.raw.read_bytes()).hexdigest())
        self.assertEqual(doc["replay"], dict(self.options, raw=True, device="cpu"))
        self.assertEqual(archive.load(self.path), doc)
        with torch.random.fork_rng(devices=[]):
            self.assertEqual(local_compare.measure(self.folder, **doc["replay"]), self.report)
        with self.assertRaises(FileExistsError):
            archive.write(self.folder, self.raw, self.path, **self.options)

    def test_unrecognized_fields_survive_without_training_imports_or_source_files(self):
        from lab.continual.loop import local_study

        with TemporaryDirectory() as root:
            folder = copytree(self.folder, Path(root) / "tiny")
            for key in ("plan", "physics", "control", "manifest"):
                path = folder / f"{key}.json"
                data = json.loads(path.read_bytes())
                cfg = data["study"]
                cfg.pop("event", None)  # Earlier records predate this optional field.
                cfg["future_field"] = ["v2", 7]
                cfg["lessons"][0]["future_loss"] = 0.125
                local_study.write(path, data)
            raw = folder.parent / "tiny.json"
            local_study.write(raw, dict(self.report, source=local_study.digest(folder / "manifest.json"), study=cfg))
            archive.write(folder, raw, self.path, **self.options)
        self.assertFalse(folder.exists())
        # -S removes third-party packages. Run with only the module and the portable file present.
        (self.temp / "screen_archive.py").write_bytes(Path(archive.__file__).read_bytes())
        script = """
import sys
import screen_archive
doc = screen_archive.load("screen.json.gz")
assert doc["report"]["study"]["future_field"] == ["v2", 7]
assert doc["manifest"]["study"]["lessons"][0]["future_loss"] == 0.125
assert "torch" not in sys.modules and "numpy" not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", script], cwd=self.temp, check=True)

    def test_writer_requires_plan_cumulative_endpoints_weights_and_evaluation_arguments(self):
        for key in self.options:
            with self.subTest(key=key), self.assertRaises(ValueError):
                archive.write(self.folder, self.raw, self.path, **(self.options | {key: self.options[key] + 1}))
        folder = copytree(self.folder, self.temp / "tiny")
        for key in (
            "plan.json",
            "manifest.json",
            "physics.json",
            "control.json",
            "physics-first.npz",
            "control-joint.npz",
        ):
            path = folder / key
            before = path.read_bytes()
            path.write_bytes(before + b" ")
            with self.subTest(file=key), self.assertRaises(ValueError):
                archive.write(folder, self.raw, self.path, **self.options)
            path.write_bytes(before)
        (folder / "control-extra.npz").write_bytes(b"")
        with self.assertRaises(ValueError):
            archive.write(folder, self.raw, self.path, **self.options)
        self.assertFalse(self.path.exists())

    def test_rehashed_physics_weights_cannot_stand_in_for_control(self):
        from lab.continual.loop import local_study

        folder = copytree(self.folder, self.temp / "tiny")
        key = "control-first.npz"
        (folder / key).write_bytes((folder / "physics-first.npz").read_bytes())
        manifest = deepcopy(self.manifest)
        manifest["files"][key] = local_study.digest(folder / key)
        for filename in ("control.json", "manifest.json"):
            local_study.write(folder / filename, manifest)
        raw = self.temp / "tiny.json"
        local_study.write(raw, dict(self.report, source=digest(manifest)))
        with self.assertRaisesRegex(ValueError, "lineage"):
            archive.write(folder, raw, self.path, **self.options)
        self.assertFalse(self.path.exists())

    def test_rehashed_raw_report_still_needs_matching_protocol_counts_and_rollups(self):
        doc = archive.write(self.folder, self.raw, self.path, **self.options)
        for label, corrupt in (
            ("study", lambda r: r["study"].update(seed=0)),
            ("stages", lambda r: r.pop("physics")),
            ("horizons", lambda r: r["control"].pop("pulse2")),
            ("families", lambda r: r["physics"]["pulse2"]["by_family"].pop("base")),
            ("lessons", lambda r: r["control"]["act"]["by_family"]["arm"].pop("joint")),
            ("shapes", lambda r: r["control"]["act"]["protocol"]["shapes"].reverse()),
            ("step seed", lambda r: r["control"]["act"]["protocol"].update(seed=self.options["seed"])),
            ("readout", lambda r: r["control"]["pulse2"]["protocol"]["readout"].update(joint="single")),
            ("tape", lambda r: r["physics"]["pulse1"]["protocol"].update(tape_steps=3)),
            ("raw", lambda r: r["control"]["act"].pop("raw")),
            ("raw length", lambda r: r["control"]["act"]["raw"]["no_action"]["last"].pop()),
            ("raw columns", lambda r: r["control"]["act"]["raw"]["by_lesson"]["first"].pop("roughness")),
            ("missing", lambda r: r["control"]["act"]["raw"]["by_lesson"]["joint"]["mean"].__setitem__(0, None)),
            ("starts", lambda r: r["control"]["act"]["no_action"]["overall"].update(starts=1)),
            ("zero", lambda r: r["control"]["act"]["no_action"]["by_family"]["base"].update(power=0.1)),
            ("rollup", lambda r: r["control"]["act"]["by_lesson"]["first"].update(mean=99)),
            ("family rollup", lambda r: r["control"]["act"]["by_family"]["arm"]["first"].update(last=99)),
            ("finite", lambda r: r["control"]["act"]["by_lesson"]["joint"].update(finite=False)),
            ("nan", lambda r: r["control"]["act"]["raw"]["no_action"]["mean"].__setitem__(0, float("nan"))),
            ("permuted", lambda r: r["physics"]["pulse2"]["by_lesson"]["joint"].update(permuted=None)),
            ("pulse finite", lambda r: r["control"]["pulse1"]["by_lesson"]["first"]["single"].update(finite=False)),
            ("pulse count", lambda r: r["physics"]["pulse1"]["by_family"]["base"]["joint"]["multi"].update(count=7)),
            ("pulse gain", lambda r: r["physics"]["pulse1"]["by_lesson"]["first"]["single"].update(gain=99)),
            ("pulse skill", lambda r: r["control"]["pulse2"]["by_lesson"]["joint"]["change"].update(skill=-99)),
            ("pulse nonzero", lambda r: r["control"]["pulse2"]["by_lesson"]["joint"]["change"].update(nonzero=-1)),
        ):
            with self.subTest(case=label):
                report = deepcopy(self.report)
                corrupt(report)
                repack(self.path, dict(doc, report=report, report_sha256=digest(report)))
                with self.assertRaises(ValueError):
                    archive.load(self.path)

    def test_changed_provenance_and_unsupported_replay_claims_fail_offline(self):
        doc = archive.write(self.folder, self.raw, self.path, **self.options)
        for changed in (
            dict(doc, format="other"),
            dict(doc, replay=dict(doc["replay"], raw=False)),
            dict(doc, replay=dict(doc["replay"], replayed=True)),
            dict(doc, report_sha256="0" * 64),
            dict(doc, manifest=dict(doc["manifest"], graph=True)),
        ):
            repack(self.path, changed)
            with self.assertRaises(ValueError):
                archive.load(self.path)
        for bad in ("/tmp/private", r"C:\private\path"):
            manifest = deepcopy(self.manifest)
            manifest["study"]["future_field"] = bad
            report = dict(self.report, source=digest(manifest), study=manifest["study"])
            repack(self.path, dict(doc, manifest=manifest, report=report, report_sha256=digest(report)))
            with self.assertRaisesRegex(ValueError, "absolute path"):
                archive.load(self.path)

    def test_single_life_and_scheduled_endpoints_with_a_parent(self):
        import torch

        from lab.continual.loop import local_compare, local_study, pulse

        initial = None
        options = dict(self.options, batch=1, history=0)
        for pre, goals, stage in ((1, 0, "physics"), (0, 1, "control")):
            folder = self.temp / stage
            raw = self.temp / f"{stage}.json"
            cfg = local_study.Study(
                seed=123,
                lessons=(pulse.Lesson("one"),),
                shapes=(local_study.BASIC,),
                width=3,
                batch=2,
                steps=4,
                pre=pre,
                goals=goals,
            )
            with torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()):
                local_study.run(cfg, folder, initial=initial)
                local_study.write(raw, local_compare.measure(folder, raw=True, **options))
            path = raw.with_suffix(".json.gz")
            archive.write(folder, raw, path, **options)
            doc = archive.load(path)
            self.assertEqual(set(doc["report"]), {"source", "study", stage})
            self.assertIsNone(doc["report"][stage]["pulse1"]["by_lesson"]["one"]["permuted"])
            if initial:
                self.assertEqual(doc["manifest"]["parent"]["sha256"], local_study.digest(initial))
            initial = folder / "physics-one.npz"
