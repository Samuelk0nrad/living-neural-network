"""Synthetic archives only. Exercise the offline readers without a simulator."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import arm_keep, cold_scan
from lab.continual.loop import replay_analysis as study
from lab.continual.loop import screen_archive as archive


def _screen(root, run, seed, weights):
    lessons, files = [], {}
    for i, name in enumerate(study.ROWS):
        lesson = dict.fromkeys(["twin", "effect", "relative", "power", "smooth", "late", "refresh"], 0.0)
        lessons.append(
            dict(
                lesson,
                name=name,
                scale=1,
                feedback=1,
                couple=False,
                exchange=False,
                replay=0.5 if i else 0.0,
                replay_source=name if i else "better",
            )
        )
        label = f"{run}-{name}"
        path = root / "students" / f"{label}.npz"
        recipe = {
            "width": 128,
            "seed": seed,
            "attention": 1,
            "batch": 8,
            "steps": 48,
            "updates": 3584,
            "pretrain": 0,
            "lr": 0.0002,
        }
        meta = {"recipe": recipe, "source": study.RECENT, "step": 3584}
        arrays = {"mix.weight": (256, 392), "mix.bias": (256,), "read.weight": (8, 128), "read.bias": (8,)}
        params = {k: np.zeros(shape, np.float32) for k, shape in arrays.items()}
        params["read.bias"][0] = i
        np.savez_compressed(path, meta=json.dumps(meta), **params)
        weights[label] = files[f"control-{name}.npz"] = archive._sha(path.read_bytes())
    cfg = dict(
        study.PRACTICE,
        seed=seed,
        lessons=lessons,
        stride=4,
        tape_extra=3,
        pattern="white",
        pre_rate=0.003,
        bound=4,
        clip=0.5,
    )
    returns = [[0.5] + [-0.5] * 511, [0.0] * 512]
    records = [
        archive.replay_receipt(seed + 50000000 + i, list(shape), n * 48, returns, "a" * 64)
        for i, (shape, n) in enumerate(zip(study.SHAPES, cfg["windows"], strict=True))
    ]
    manifest = {
        "study": cfg,
        "files": files,
        "device": "cpu",
        "graph": False,
        "torch": "test",
        "parent": study.RECENT,
        "replay": {"previous": study.OLDER, "records": records},
        "report": 128,
        "optimizer": "AdamW, zero weight decay, fresh per phase",
        "metrics": {"control": ["sample"] * 5},
    }
    common = {"batch": 32, "device": "cpu", "dtype": "torch.float32", "shapes": archive.SHAPES}
    zero = dict.fromkeys(archive.METRICS, 0.0)
    families = {k: {} for k in archive.FAMILIES}
    raw = {"by_lesson": {}, "no_action": {k: [0.0] * 160 for k in archive.REWARDS}}
    act = {
        "protocol": dict(common | archive.CONTROL, seed=2320001, steps=64, quarter=16),
        "raw": raw,
        "by_lesson": {},
        "by_family": families,
        "no_action": {
            "overall": dict(zero, starts=160, finite=True),
            "by_family": {f: dict(zero, starts=32, finite=True) for f in families},
        },
    }
    protocol = dict(
        common | archive.PULSE,
        seed=2320000,
        history=16,
        horizon=1,
        tape_steps=24,
        readout=dict.fromkeys(study.ROWS, "single"),
        permuted="roll whole final hidden states by one life within each lesson",
    )
    pulse = {"protocol": protocol, "by_lesson": {}, "by_family": {k: {} for k in families}}
    for i, name in enumerate(study.ROWS):
        scores = dict(zero, mean=i / 8)
        raw["by_lesson"][name] = {k: [v] * 160 for k, v in scores.items()}
        act["by_lesson"][name] = dict(scores, starts=160, finite=True)
        for by_name in families.values():
            by_name[name] = dict(scores, starts=32, finite=True)
        for f in [*families, None]:
            samples = [s for s in archive.SHAPES if not f or s["family"] == f]
            tests = {}
            for test in archive.TESTS:
                n = sum(32 * s["sensors"] * (s["motors"] if test == "single" else 1) for s in samples)
                tests[test] = {
                    "count": n,
                    "nonzero": n,
                    "finite": True,
                    "actual_rms": 1,
                    "predicted_rms": 1,
                    "direction": 0.5,
                    "gain": 1,
                    "skill": 0,
                }
            out = pulse["by_family"][f] if f else pulse["by_lesson"]
            out[name] = dict(tests, permuted=tests)
    report = {
        "study": cfg,
        "source": archive._sha(archive._original(manifest)),
        "control": {"act": act, "pulse1": pulse},
    }
    doc = {
        "format": archive.FORMAT,
        "name": run,
        "report": report,
        "manifest": manifest,
        "replay": study.EVAL,
        "report_sha256": archive._sha(archive._original(report)),
    }
    path = root / "screens" / f"{run}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))


class ReplayAnalysis(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for folder in ("students", "screens", "launches", "arms"):
            (self.root / folder).mkdir()
        weights = {}
        for seed, run in study.RUNS.items():
            _screen(self.root, run, seed, weights)
        self.panel = {
            "batch": 96,
            "seed": 2530200,
            "seconds": 20,
            "channels": [12, 38],
            "modes": ["own", "tied"],
            "metrics": list(cold_scan.METRICS),
            "pack": 1,
            "device": "cpu",
            "torch": "test",
            "models": list(weights),
            "weights": list(weights.values()),
        }
        self.values = np.zeros((12, 2, 2, 96, 8), np.float32)
        self.values[3, 0, 0, :3] = (0, 1000, 950, 950, 1, 0, 1, 0)
        self.values[7, 1, 1, 1] = (0, 1000, 950, 950, 1, 0, 1, 0)
        self.wiring = np.zeros((96, 2), bool)
        self.wiring[1::2, 1] = True
        self._write_flight()
        # Reverse label order so positional joins fail.
        ids = {"parent": study.OLDER["sha256"], **dict(reversed(weights.items()))}
        starts = {"seeds": np.arange(53), "targets": np.zeros((53, 2))}
        self.enterContext(patch.object(arm_keep, "START_SHA", arm_keep.reach_switch._digest(starts)))
        full = np.ones((13, 2, 53, len(arm_keep.reach.FIELDS)))
        hits = np.zeros((13, 2, 53, arm_keep.TICKS), bool)
        hits[0, :, :4] = True
        hits[list(ids).index("replay-visits-a-better"), 1, :2] = True
        for key in ("best", "worst", "late"):
            arm_keep._column(full, key)[:] = ~hits[..., 0]
        arm_keep._column(full, "inside")[:] = hits[..., 0]
        data = {k: np.asarray(v) for k, v in arm_keep.HEADER.items()}
        data.update(
            starts,
            labels=np.array(list(ids)),
            sha256=np.array(list(ids.values())),
            full=full,
            rotated=full.copy(),
            inside=np.packbits(hits, axis=-1),
            baseline=np.zeros((2, 2, *full.shape[2:])),
        )
        np.savez(self.root / "arms/choices.npz", **data, digest=arm_keep._digest(data))

    def _write_flight(self):
        np.savez(
            self.root / "launches/course-choices.npz",
            panel=json.dumps(self.panel),
            values=self.values,
            wiring=self.wiring,
        )

    def test_seed_pairing_lag_models_and_arms(self):
        data = study.summary(self.root)
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["parent_arm"]["all"]["hold"], 8)
        self.assertEqual(data["launch_counts"], {"all": 96, "0": 48, "40": 48})
        delta = data["practice"][2485000]["paired"]["better − shifted"]
        self.assertEqual([delta["arm"][j]["hold"] for j in ("all", "3", "5")], [2, 0, 2])
        self.assertEqual(delta["control"]["arm"]["reward"], 0.25)
        self.assertEqual([delta["flight"][f"12-own-{lag}"]["sustained"] for lag in ("all", 0, 40)], [3, 2, 1])
        self.assertIsNone(delta["flight"]["12-tied-all"]["differential"])
        counts = [d["scores"]["better"]["flight"]["38-tied-40"]["clear"] for d in data["practice"].values()]
        self.assertEqual(counts, [0, 1, 0])
        md = study.results(self.root)
        self.assertIn("| 2485000 | better − shifted | +3 / +0 |", md)
        self.assertIn("| 2486000 | better | 38 | 0 / 1 |", md)

    def test_choice_ties_and_batch_boundaries(self):
        left = [0] * 16
        left[0], left[7], left[8], left[15] = -1, 1, 1, -1
        doc = archive.replay_receipt(1, ["arm", 9, 3], 96, [left, [0] * 16], "a" * 64)
        receipt = study._receipt(doc)
        self.assertEqual(receipt["ties"], 12)
        self.assertEqual(receipt["pooled"]["older"], 8)
        self.assertEqual(receipt["shifted"]["older"], receipt["better"]["older"])
        self.assertEqual(receipt["shifted"]["return"], -1 / 16)

    def test_wrong_protocol_inventory_and_student(self):
        self.panel["seed"] += 1
        self._write_flight()
        with self.assertRaisesRegex(ValueError, "flight protocol"):
            study.summary(self.root)
        self.panel["seed"] -= 1
        self.panel["weights"].reverse()
        self._write_flight()
        with self.assertRaisesRegex(ValueError, "flight identities"):
            study.summary(self.root)
        (self.root / "students/replay-visits3-a-plain.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "plain bytes"):
            study.summary(self.root)

    def test_practice_seed_parent_and_source(self):
        run = study.RUNS[2485000]
        doc = archive.load(self.root / "screens" / f"{run}.json.gz")
        with patch.object(archive, "load", return_value=doc):
            with self.assertRaisesRegex(ValueError, "practice"):
                study._screen(self.root, 2486000, run, {})
            with patch.dict(doc["manifest"]["parent"], seed=1), self.assertRaisesRegex(ValueError, "snapshots"):
                study._screen(self.root, 2485000, run, {})
            doc["manifest"]["study"]["lessons"][1]["replay_source"] = "better"
            with self.assertRaisesRegex(ValueError, "lesson"):
                study._screen(self.root, 2485000, run, {})
