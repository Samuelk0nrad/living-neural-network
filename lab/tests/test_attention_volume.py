"""Verify large-batch scheduling, nested inputs and resumption without training or policy runs."""

import hashlib
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.attention import motion, scale, scale_data, volume

PREFIX, FULL = "1" * 64, "2" * 64


def training(init, model, data=PREFIX):
    return {
        "init": init,
        "case": model,
        "updates": 8192,
        "parameters": scale.dimensions(model)[2],
        "losses": [0.1] * 8,
        "sha256": "a" * 64,
        "data": data,
    }


def untrained(init, model, folder, data, hashes, *, schedule):
    """Write an ordinary scale bundle with the initial weights and synthetic timing fields."""
    path = motion.checkpoint(folder, model, init)
    motion.save(scale.model(init, model), path, model)
    row = training(init, model, hashes[schedule[0]])
    row["sha256"] = scale.file_trials.fingerprint(path)
    timing = {"init": init, "case": model, "sha256": row["sha256"], "setup_s": 1, "train_s": 2, "peak_bytes": 3}
    scale.save_json(path.with_suffix(".times.json"), timing)
    scale.save_json(path.with_suffix(".json"), row)
    return row


class VolumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_equal_budgets_and_complete_passes(self):
        self.assertEqual(len(volume.KEYS), 72)
        self.assertEqual(volume.KEYS, tuple(product(volume.CASES, range(340, 346))))
        self.assertEqual(volume.SCHEDULES, {"repeat": (8, 64, 2048), "expand": (64, 8, 2048)})
        self.assertEqual(volume.settings()["rules"], ("adaptive",))
        self.assertEqual(volume.settings()["rate"], 0.002)
        for blocks, passes, batch in volume.SCHEDULES.values():
            rows = scale_data.PAIRS * blocks
            plan = scale_data.schedule(340, blocks, passes, batch)
            self.assertEqual(rows * 4 * passes, 8192 * batch)
            for _ in range(passes):
                counts = np.zeros((4, rows), dtype=np.uint8)
                for _ in range(4 * rows // batch):
                    layout, indices = next(plan)
                    self.assertEqual(len(indices), batch)
                    counts[layout, indices] += 1
                self.assertTrue((counts == 1).all())
            self.assertIsNone(next(plan, None))

    def test_prefix_is_layout_major_and_equal_to_original_scale_inputs(self):
        def fake(init, layout, blocks):
            return tuple(np.arange(blocks * 2 * k, dtype=np.float64).reshape(-1, k) + layout + init for k in (3, 4, 5))

        with patch.object(scale_data, "dataset", side_effect=fake), patch.object(scale_data, "PAIRS", 2):
            original, reference = scale.prepare(340)
            data, hashes = volume.prepare(340)
            self.assertEqual(hashes[8], reference[8])
            self.assertEqual(hashes[64], hashlib.sha256(b"".join(x.tobytes() for r in data for x in r)).hexdigest())
            self.assertEqual(volume.prepare(340, 8)[1], {8: reference[8]})
            for short, long in zip(original, data, strict=True):
                for a, b in zip(short, long, strict=True):
                    np.testing.assert_array_equal(a, b[: len(a)])
            with self.assertRaises(ValueError):
                volume.prepare(340, 7)

    def test_prefix_requires_all_six_scale_references(self):
        path = self.folder / "scale.json"
        rows = [training(340, model) for model in volume.MODELS]
        for row in rows:
            target = motion.checkpoint(self.folder, row["case"], 340)
            scale.save_json(target.with_suffix(".json"), row)
        self.assertEqual(volume.prefix(340, self.folder), PREFIX)
        with patch.object(scale, "SOURCE", path):
            scale.save_json(path, {"training": rows})
            self.assertEqual(volume.prefix(340), PREFIX)
            for bad in (rows[:-1], [*rows, rows[0]], [*rows[:-1], {**rows[-1], "data": FULL}]):
                scale.save_json(path, {"training": bad})
                with self.assertRaises(ValueError):
                    volume.prefix(340)

    def test_fit_wraps_same_scale_model_and_validates_local_artifacts(self):
        data, hashes = object(), {8: PREFIX, 64: FULL}
        model = "small-attention"
        with patch.object(scale, "fit", side_effect=untrained) as trainer:
            for condition, schedule in {"base": (8, 8, 256), **volume.SCHEDULES}.items():
                case = f"{condition}-{model}"
                row = volume.fit(340, case, self.folder, data, hashes)
                trainer.assert_called_with(340, model, self.folder / condition, data, hashes, schedule=schedule)
                restored, timing = volume.record(self.folder, case, 340, PREFIX)
                self.assertEqual(restored, row)
                self.assertEqual(row["case"], case)
                self.assertEqual(row["data"], hashes[schedule[0]])
                self.assertEqual(timing["case"], case)
                path = volume.checkpoint(self.folder, case, 340)
                self.assertEqual(json.loads(path.with_suffix(".json").read_text())["case"], model)
                for field, value in (("schedule", [8, 1, 32]), ("prefix", FULL), ("updates", 100), ("data", "bad")):
                    with self.assertRaises(ValueError):
                        volume.verify_row({**row, field: value}, 340, case, path)
                with self.assertRaises(ValueError):
                    volume.record(self.folder, case, 340, FULL)
                scale.save_json(path.with_suffix(".times.json"), {**timing, "case": model, "sha256": "0" * 64})
                with self.assertRaises(ValueError):
                    volume.record(self.folder, case, 340, PREFIX)

    def test_single_fit_and_resume_avoid_unneeded_data_and_gpu(self):
        args = ["--train-only", "--init", "340", "--case", "repeat-small-original", "--folder", str(self.folder)]
        with (
            patch.object(volume, "evaluate") as evaluate,
            patch.object(volume, "prefix", return_value=PREFIX),
            patch.object(volume, "prepare", return_value=(object(), {8: PREFIX})) as prepare,
            patch.object(volume, "_cuda") as gpu,
            patch.object(scale, "fit", side_effect=untrained) as trainer,
            patch("builtins.print"),
        ):
            volume.main(args)
            volume.main([*args, "--resume"])
            evaluate.assert_not_called()
            prepare.assert_called_once_with(340, 8)
            gpu.assert_called_once()
            trainer.assert_called_once()

    def test_full_run_shares_one_dataset_per_seed_and_rejects_mismatched_hash(self):
        data, hashes = object(), {8: PREFIX, 64: FULL}
        with (
            patch.object(volume, "prefix", return_value=PREFIX) as prefix,
            patch.object(volume, "prepare", return_value=(data, hashes)) as prepare,
            patch.object(volume, "_cuda") as gpu,
            patch.object(volume, "fit") as trainer,
            patch("builtins.print"),
        ):
            volume.train(self.folder, volume.CASES, (340,))
            prepare.assert_called_once_with(340, 64)
            self.assertEqual(trainer.call_count, 12)
            for case in volume.CASES:
                trainer.assert_any_call(340, case, self.folder, data, hashes)
            prefix.return_value = FULL
            with self.assertRaises(ValueError):
                volume.train(self.folder, volume.CASES, (340,))
            gpu.assert_called_once()

    def test_partial_resume_detects_inconsistent_expanded_inputs_before_training(self):
        cases = ("expand-small-original", "expand-small-attention")
        for case in cases:
            path = volume.checkpoint(self.folder, case, 340)
            path.parent.mkdir(exist_ok=True)
            path.with_suffix(".json").touch()
        with (
            patch.object(volume, "prefix", return_value=PREFIX),
            patch.object(volume, "prepare", return_value=(object(), {8: PREFIX, 64: "3" * 64})) as prepare,
            patch.object(volume, "_cuda") as gpu,
            patch.object(volume, "record", side_effect=[({"data": FULL}, {}), ({"data": "3" * 64}, {})]) as cached,
        ):
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                volume.train(self.folder, cases, (340,), resume=True)
            prepare.assert_not_called()
            cached.side_effect = [({"data": FULL}, {})]
            with self.assertRaisesRegex(ValueError, "reproduce"):
                volume.train(self.folder, (cases[0], "expand-small-signed"), (340,), resume=True)
            gpu.assert_not_called()

    def test_evaluation_normalizes_only_adaptive_records_in_protocol_order(self):
        def fake_record(folder, case, init, expected):
            model = volume.spec(case)[1]
            row = {**training(init, model), "case": case}
            return row, {"case": case, "init": init}

        def fake_measure(init, model, rule, folder, resume):
            self.assertEqual(rule, "adaptive")
            self.assertTrue(resume)
            self.assertIn(folder.name, volume.SCHEDULES)
            return {"case": model + "/" + rule, "init": init, "sha256": "a" * 64}

        output = self.folder / "volume.json"
        with (
            patch.object(volume, "prefix", return_value=PREFIX),
            patch.object(volume, "train") as train,
            patch.object(volume, "record", side_effect=fake_record),
            patch.object(scale, "measure", side_effect=fake_measure),
        ):
            volume.main(["--evaluate-only", "--resume", "--output", str(output), "--folder", str(self.folder)])
            train.assert_not_called()
        raw = json.loads(output.read_text())
        times = json.loads((self.folder / "volume-times.json").read_text())
        for rows in (raw["training"], raw["runs"], times):
            self.assertEqual(tuple((r["case"], r["init"]) for r in rows), volume.KEYS)
