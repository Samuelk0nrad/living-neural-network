"""Verify the paired physical derivative diagnostic without using study starts."""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import fall_audit as audit


def fixture():
    meta = {
        "fit": 1240,
        "cases": audit.CASES,
        "seeds": (101, 102),
        "sources": ("A", "B", "C"),
        "batch": 4,
        "steps": 16,
        "motor": np.arange(4) % 2,
        "doses": audit.DOSES,
    }
    shape = (3, 2, 4)
    paths = (*shape, 8)
    wire = np.eye(2)[meta["motor"]][:, None, :]
    data = {
        **meta,
        "lag": np.zeros(shape, np.uint8),
        "rest": np.full(shape, 15, np.uint8),
        "commands": np.broadcast_to(np.array(audit.DOSES)[:, None] * wire, (*paths, 2)).copy(),
        "return": np.zeros(paths),
        "gradient": np.ones((*shape, 2)),
        "contacts": np.zeros((*paths, 32), bool),
        "fingerprints": np.full(paths, "a" * 64),
    }
    data["return"][..., 2:4] = (audit.TINY, -audit.TINY)
    data["return"][..., 4:] = (0.25, -0.25, 0.25, -0.25)
    # One trajectory in each set of four falls. Its unmodified derivative
    # has the wrong sign. The large positive branch avoids the fall.
    data["contacts"][..., 0, :, 3] = True
    data["gradient"][..., 0, 0] = -1
    data["contacts"][..., 0, 4, 3] = False
    data["return"][..., 0, 4] = 0.75
    data["fingerprints"][..., 0, 4] = "b" * 64
    return meta, data


class Analysis(TestCase):
    def test_seed_allocation_is_distinct_from_development(self):
        seeds = [s for i in audit.FITS for s in audit.seeds(i)]
        self.assertEqual(seeds, list(range(80441000, 80441024)))
        self.assertFalse(set(seeds).intersection((80431227, 80431228)))
        with self.assertRaises(ValueError):
            audit.trial(1252)

    def test_forward_and_event_corruption_fail_closed(self):
        meta, data = fixture()
        audit.check(data, meta)
        for field, ix, value in (
            ("lag", (1, 0, 0), 2),
            ("rest", (1, 0, 0), 45),
            ("return", (0, 0, 2, 1), 0.01),
            ("return", (0, 0, 2, 6), 0.23),
            ("contacts", (0, 0, 0, 6, 3), False),
            ("contacts", (0, 0, 0, 3, 7), True),
            ("contacts", (0, 0, 3, 2, 4), True),
            ("commands", (0, 0, 0, 4, 0), -0.05),
            ("gradient", (0, 0, 0, 0), np.nan),
            ("fingerprints", (0, 0, 0, 1), "f" * 64),
        ):
            v = data[field].copy()
            v[ix] = value
            with self.subTest(field=field, ix=ix), self.assertRaises(ValueError):
                audit.check({**data, field: v}, meta)
        with self.assertRaises(ValueError):
            audit.check({**data, "sources": ("A", "C", "B")}, meta)
        with self.assertRaises(ValueError):
            audit.check({**data, "return": data["return"].astype(np.float32)}, meta)

    def test_archive_roundtrip_resume_and_verified_replay(self):
        meta, data = fixture()
        batch = {k: v[0, 0].copy() for k, v in data.items() if k not in meta}

        class FakePool:
            def map(self, func, jobs):
                return [batch for _ in jobs]

        with TemporaryDirectory() as tmp, patch.object(audit, "identity", return_value=meta):
            root = Path(tmp)
            pool = FakePool()
            audit.collect(pool, 1240, root=root, resume=False, replay=False)
            audit.collect(None, 1240, root=root, resume=True, replay=False)
            audit.collect(pool, 1240, root=root, resume=False, replay=True)
            with self.assertRaises(FileExistsError):
                audit.collect(pool, 1240, root=root, resume=False, replay=False)
            with self.assertRaises(ValueError):
                audit.collect(pool, 1240, root=root, resume=True, replay=True)
            batch["gradient"][0, 1] = -0.11
            with self.assertRaises(AssertionError):
                audit.collect(pool, 1240, root=root, resume=False, replay=True)

    def test_paired_worlds_effect_magnitudes_and_choice_values(self):
        _, data = fixture()
        rows = [{**data, "fit": i} for i in audit.FITS]
        study = audit.summarize(rows)
        self.assertEqual(study["worlds"], 96)
        combined = study["records"]["pooled"]
        fall = combined["local"]["fall"]
        self.assertEqual(fall["n"], 72)
        self.assertEqual(fall["original"]["matches"], 0)
        self.assertEqual(fall["original"]["rmse"], 2.0)
        self.assertEqual(fall["attached"]["matches"], 72)
        self.assertEqual(fall["attached"]["rmse"], 0.0)
        large = combined["finite"]
        self.assertEqual(large["changed"]["n"], 72)
        self.assertEqual(large["same"]["n"], 216)
        self.assertEqual(large["changed"]["available"], 0.5)
        self.assertEqual(large["forced"]["available"], 0.25)
        self.assertEqual(large["all"]["original"]["gain"], 0.0625)
        self.assertEqual(large["all"]["original"]["weighted"], 0.6)
        self.assertEqual(large["all"]["attached"]["gain"], 0.3125)
        self.assertEqual(combined["attached_gain"]["positive"], 12)
        np.testing.assert_array_equal(combined["attached_gain"]["blocks"], np.full(12, 0.25))
        json.dumps(study, allow_nan=False)
        self.assertIn("Attached minus original", audit.results(study))
        with self.assertRaises(ValueError):
            audit.summarize(rows[::-1])

    def test_tiny_event_changes_are_excluded_and_zero_directions_break_ties(self):
        meta, data = fixture()
        data["contacts"][..., 0, 2, 3] = False
        data["gradient"].fill(0)
        data["return"][..., 4:] = 0
        audit.check(data, meta)
        study = audit.summarize([{**data, "fit": i} for i in audit.FITS])
        record = study["records"]["pooled"]
        self.assertEqual(record["excluded"], 72)
        self.assertEqual(record["local"]["fall"]["n"], 0)
        self.assertIsNone(record["local"]["fall"]["original"]["rmse"])
        self.assertEqual(record["finite"]["all"]["attached"]["gain"], 0)
        self.assertIsNone(record["finite"]["all"]["original"]["weighted"])
        self.assertIn("—", audit.results(study))
        json.dumps(study, allow_nan=False)


@skipUnless(find_spec("torch"), "Training environment required")
class Numerical(TestCase):
    def test_contact_derivative_restores_the_sensor_path_without_altering_outcomes(self):
        import torch

        from lab.continual.loop.cell import Loop

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(713092)
            net = Loop(9, attention=True, change=40.0).double().eval().requires_grad_(False)
            cfg = replace(audit.coverage.schedule("lag", 1240), batch=8, steps=64)
            rng = torch.get_rng_state()
            dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
            result = audit.experiment(net, cfg, 73536)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual((dtype, threads), (torch.get_default_dtype(), torch.get_num_threads()))
            self.assertTrue(all(p.grad is None for p in net.parameters()))
            meta = {"batch": 8, "steps": 64, "motor": np.arange(8) % 2, "seeds": (73536,), "cases": ("one",)}
            audit.check({**meta, **{k: v[None, None] for k, v in result.items()}}, meta)
            mask = result["contacts"]
            self.assertTrue((mask[:, 0:1] == mask[:, 2:4]).all())
            self.assertTrue((mask[:, 0:1] != mask[:, 4:6]).any())
            self.assertTrue((mask[:, 0:1] == mask[:, 6:8]).all())
            self.assertTrue(np.all(mask[:, 0].any(-1)))
            numeric = (result["return"][:, 2] - result["return"][:, 3]) / (2 * audit.TINY)
            np.testing.assert_allclose(result["gradient"][:, 1], numeric, rtol=0, atol=1e-8)
            self.assertGreater(np.max(abs(numeric - result["gradient"][:, 0])), 1e-5)
            self.assertTrue(np.any(result["gradient"][:, 0] * numeric < 0))
