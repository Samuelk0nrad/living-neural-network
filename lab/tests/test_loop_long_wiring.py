"""Exercise the long motor pilot independently of every study visit."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    archive,
    batch_scale,
    coverage,
    coverage_curves,
    flight,
    guard_groups,
    policy,
)
from lab.continual.loop import flight_budget_eval as panel
from lab.continual.loop import flight_reversal as reversal
from lab.continual.loop import long_wiring as study
from lab.continual.loop import long_wiring_results as results
from lab.tests.test_loop_flight_budget import example


def frames(net, seeds, delay):
    v = np.zeros((2, 250, len(seeds)))
    if net == study.CONDITION:
        v[:] = -0.0625 if delay else 0
        v[1, 125:] += 0.5
    return {"frames": v, "prefix": np.ones((2, 32), np.uint8), "events": np.zeros((2, len(seeds), 1000), bool)}


def air(k, net, seeds, d, plan):
    assert k == net == study.CONDITION and plan.learned == (k,)
    v = np.zeros((len(seeds), 2, 6))
    v[..., 0] = -0.0625 if d else 0
    v[..., 2] = flight.WINDOWS
    v[..., 3] = v[..., 4] = flight.TICKS
    return v, np.zeros((len(seeds), 3000), bool)


def native(job):
    _, body, seeds, d = job
    x = np.zeros((len(seeds), 6))
    if body == flight.BODY and d:
        x[:, 0] = -0.0625
    if body == "quad":
        x[:, 0] = 0.5
    return x


class Pilot(TestCase):
    def setUp(self):
        cache = study.cohort.CACHE
        cache.mkdir(exist_ok=True, parents=True)
        root = Path(self.enterContext(TemporaryDirectory(dir=cache)))
        self.enterContext(patch.object(study, "ROOT", root))
        self.enterContext(patch.object(batch_scale, "path", side_effect=lambda k: root / "old" / f"{k}.npz"))
        for k in study.CASES:
            p = study.path(k)
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(k.encode())
        self.enterContext(patch.object(study, "model", side_effect=lambda k: k))
        self.enterContext(patch.object(coverage_curves, "_job", side_effect=native))
        self.enterContext(patch.object(flight, "measure", side_effect=air))
        self.enterContext(patch.object(reversal, "measure", side_effect=frames))
        self.enterContext(
            patch.object(guard_groups, "_switched", return_value=np.tile([0.25, 0.125, 0.0, 0.0], (8, 1)))
        )
        self.enterContext(patch.object(guard_groups, "_reversed", return_value=np.zeros((8, 2, 3))))
        self.ref = example() | {"events": np.zeros((2, 3, 2, 8, 3000), bool)}
        self.enterContext(patch.object(panel, "read", return_value=self.ref))
        self.pool = self.enterContext(ThreadPoolExecutor(1))
        self.enterContext(redirect_stdout(StringIO()))
        self.i = study.budget.FITS[-1]

    def test_roundtrip_inventory_and_exact_replay(self):
        do = study.collect
        do(self.pool, self.i, resume=False, replay=False)
        row = study.read(self.i, match_controls=True)
        self.assertEqual(row["fit"], 1240)
        np.testing.assert_array_equal(row["starts"], np.arange(1500056, 1500064))
        self.assertEqual(row["paired_frames"].shape, (12, 2, 2, 250, 8))
        do(self.pool, self.i, resume=True, replay=False)
        do(self.pool, self.i, resume=False, replay=True)
        with self.assertRaises(FileExistsError):
            do(self.pool, self.i, resume=False, replay=False)
        row["paired_frames"][0, 0, 1, -1, 0] = 0.1
        archive.output(study.file(self.i), **row)
        with self.assertRaisesRegex(ValueError, "replay"):
            do(self.pool, self.i, resume=False, replay=True)
        self.ref["flight"][1, 2, 1, 1, 0, 0] = 0.1
        with self.assertRaisesRegex(ValueError, "Unchanged aircraft"):
            study.check(self.i, row, match_controls=True)

    def test_reject_mislabelled_prefix_and_metadata(self):
        row = study.metadata(self.i) | study.measure(self.pool, self.i)
        for k, bad in (
            ("change_tick", 499),
            ("fit", 1241),
            ("starts", panel.starts(1241)),
            ("fields", reversal.FIELDS[::-1]),
        ):
            with self.assertRaises(ValueError):
                study.check(self.i, row | {k: bad})
        row["paired_prefix"][0, 1, 1, 0] = 0
        with self.assertRaisesRegex(ValueError, "digest"):
            study.check(self.i, row)

    def test_gain_is_paired_by_start_before_bootstrapping(self):
        row = study.metadata(self.i) | study.measure(self.pool, self.i)
        files, refs = [], []
        for i in range(8):
            f = {k: row[k].copy() for k in study.NATIVE}
            f.update({k: v for k, v in row.items() if k.startswith("paired_")})
            r = example()
            start = (i * 8 + np.arange(8)) / 256
            r["flight"][1, 2, :, :, 0, 0] = start
            r["tracker"][1, 2, :, 0] = -start
            f["flight"][:, :, 0, 0] = start + np.array([[0.25], [-0.125]])
            f["tracker"][:, 0] = -start + 0.25
            files.append(f)
            refs.append(r)
        changes = results.summarize(files, refs)["changes"]
        for k, g in (("flight", 0.0625), ("flight_0", 0.25), ("flight_40", -0.125), ("early", 0.25)):
            self.assertEqual([changes[k][v] for v in ("gain", "low", "high")], [g] * 3)

    def test_pairing_includes_both_delays_and_never_uses_confirmation_score(self):
        row = study.metadata(self.i) | study.measure(self.pool, self.i)
        self.ref["flight"][0, 2, ..., 0] = 0.8
        self.ref["tracker"][0, 2] = 0.75
        data = results.summarize([row] * 8, [self.ref] * 8)
        self.assertTrue(data["promising"])
        self.assertEqual(data["changes"]["flight"]["gain"], -0.03125)
        self.assertEqual(data["changes"]["early"]["low"], 0.25)
        self.assertAlmostEqual(data["changes"]["other"]["gain"], 0.05)
        end = data["trajectory"]["16384"]
        self.assertEqual(end["late"]["gain"], 0.46875)
        self.assertEqual(end["interaction"]["low"], 0.5)
        self.assertEqual(end["steady"]["gain"], -0.03125)
        self.assertEqual(data["recovery"][study.CONDITION][0]["switched"]["clear20"], 64)
        self.assertIn("64/64", results.results(data))
        self.ref["tracker"][1, 2, ..., 0] = 0.1
        self.assertFalse(results.summarize([row] * 8, [self.ref] * 8)["promising"])
        self.ref["tracker"][1, 2, ..., 0] = 0
        self.ref["flight"][1, 2, ..., 0] = 0.10
        self.assertFalse(results.summarize([row] * 8, [self.ref] * 8)["promising"])


class Schedule(TestCase):
    def test_control_files_and_treatment_are_not_interchangeable(self):
        self.assertEqual(study.FIT, 1240)
        self.assertEqual(study.STEPS, (1024, 2048, 4096, 8192, 16384))
        self.assertEqual(study.budget.schedule(study.FIT), batch_scale.schedule("long_run"))
        for k in batch_scale.TRAJECTORY:
            self.assertEqual(study.path(k), batch_scale.path(k))
        net, meta = policy.load(study.path("long_run"))
        with patch.object(policy, "load", return_value=(net, meta)):
            with self.assertRaisesRegex(ValueError, "Wrong pilot"):
                study.model(study.CONDITION)
            meta["source"]["coverage"] = coverage.setting("both_changes")
            self.assertIs(net, study.model(study.CONDITION))
            with self.assertRaises(ValueError):
                study.model(study.TREATMENT[1024])
            with self.assertRaises(ValueError):
                study.model("extended", saved=study.path("long_run"))
            meta["recipe"]["lr"] = 0.0007
            with self.assertRaises(ValueError):
                study.model(study.CONDITION)
        with self.assertRaises(ValueError):
            study.path("both_changes")
