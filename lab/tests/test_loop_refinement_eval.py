"""Verify the second registration on synthetic records, without running registered visits."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab.continual.loop import (
    anchors,
    archive,
    cohort,
    coverage,
    duration,
    flight,
    utility,
)
from lab.continual.loop import coverage_eval as native


class Local:
    map = staticmethod(map)


class RefinementPanelTest(unittest.TestCase):
    def test_registration_order_starts_and_paths(self):
        p = native.REFINEMENT
        learned = ("parent", "lag", "focus", "twin", "swing", "gentle", "extended", "preserve", "varied")
        self.assertEqual(p.cases, ("rank", *learned))
        self.assertEqual(flight.cases(plan=p), (*learned, "zero", "expert", "hover"))
        self.assertEqual(tuple(s for i in native.FITS for s in native.starts(i, p)), tuple(range(1400000, 1400096)))
        self.assertEqual(native.shapes(plan=p)["values"], (10, 11, 2, 8, 5))
        self.assertEqual(native.shapes(plan=p)["zero"], (11, 2, 8, 3))
        self.assertEqual(native.shapes()["zero"], (7, 2, 8, 3))
        self.assertEqual(flight.shapes(plan=p), {"values": (12, 2, 8, 2, 6), "events": (12, 2, 8, 3000)})
        for module, folder in ((native, "trials"), (flight, "flight")):
            self.assertEqual(module.path(1240), coverage.ROOT / folder / "1240.npz")
            self.assertEqual(module.path(1240, p), coverage.REFINEMENT / folder / "1240.npz")
        with self.assertRaises(ValueError):
            flight.measure("twin", object(), [9459011], 0)
        with self.assertRaises(ValueError):
            flight.measure("continuous", object(), [9459011], 0, p)

    def test_zero_on_each_additional_body(self):
        for body in archive.BODIES[7:]:
            runs = [anchors.references(body, [9459011], delay) for delay in (0, 40)]
            self.assertEqual(set(runs[0]), {"zero"})
            np.testing.assert_array_equal(runs[0]["zero"], runs[1]["zero"])
            np.testing.assert_array_equal(runs[0]["zero"][0, 1:], [0, 20])

    def test_cli_dispatches_both_registrations(self):
        for module in (native, flight):
            for args, plan in (([], native.PLAN), (["--refinement"], native.REFINEMENT)):
                with (
                    patch.object(
                        sys, "argv", ["test", "--evaluate", "--resume", "--jobs", "1", "--fits", "1240", *args]
                    ),
                    patch.object(module, "ProcessPoolExecutor") as pool,
                    patch.object(module, "collect") as collect,
                ):
                    module.main()
                    pool.assert_called_once_with(1)
                    collect.assert_called_once_with(
                        pool.return_value.__enter__.return_value, 1240, resume=True, replay=False, plan=plan
                    )

    def setup_panel(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cohort, "FOLDER", root))
        self.enterContext(patch.object(coverage, "ROOT", root / "coverage"))
        self.enterContext(patch.object(coverage, "REFINEMENT", root / "refinement"))
        for module in (duration, native, flight):
            self.enterContext(patch.object(module, "FITS", (1240,)))
        self.enterContext(patch.object(duration.spec, "rank", return_value=(None, "r" * 64)))
        self.enterContext(patch.object(flight, "same_sign", side_effect=lambda seed: bool(seed % 2)))
        self.enterContext(patch.object(coverage, "model", side_effect=lambda case, i: case))
        self.enterContext(patch.object(coverage, "path", side_effect=lambda case, i: root / f"{case}-{i}.npz"))
        for k in (*coverage.ALL, *coverage.FOLLOWUP, "gpu_lag", "gpu_focus"):
            coverage.path(k, 1240).write_bytes(k.encode())

        def fake_visit(job, *, load):
            case, _, body, d, plan = job
            if body is None:
                self.assertIn(d, native.starts(1240, plan))
                return tuple(np.zeros(native.shapes(plan)[k][2:]) for k in utility.RISK)
            row = np.zeros((8, 5))
            if d:
                row[:, 0] = plan.cases.index(case) / 100
            return row

        def fake_group(net, seeds):
            self.assertEqual(len(seeds), 8)
            return tuple(np.zeros(native.shapes()[k][1:]) for k in utility.RISK)

        def fake_refs(body, seeds, delay):
            rows = {"zero": np.tile([-0.5, 0, 20], (8, 1))}
            if body in anchors.EXPERTS:
                rows["expert"] = np.tile([0.6, 0, 20], (8, 1))
            return rows

        def fake_flight(case, net, seeds, delay, plan):
            self.assertEqual(seeds, native.starts(1240, plan))
            expected = "gpu_" + case if plan == native.REFINEMENT and case in ("lag", "focus") else case
            self.assertEqual(net, expected if case in plan.learned else None)
            rows = np.zeros((8, 2, 6))
            if net is not None:
                rows[..., 0] = plan.cases.index(case) / 100 if delay else 0
            else:
                rows[..., 0] = {"zero": -0.5, "expert": 0.6, "hover": -0.1}[case]
            rows[..., 2] = flight.WINDOWS
            rows[..., 3] = rows[..., 4] = flight.TICKS
            rows[..., 5] = [400, 1800]
            return rows, np.zeros((8, 3000), dtype=bool)

        self.enterContext(patch.object(duration, "measure", side_effect=fake_visit))
        self.enterContext(patch.object(native.guard_groups, "group", side_effect=fake_group))
        self.enterContext(patch.object(anchors, "references", side_effect=fake_refs))
        self.enterContext(patch.object(flight, "measure", side_effect=fake_flight))

    def test_paired_archives_stay_separate_on_replay_and_resume(self):
        self.setup_panel()
        original = {}
        for plan in (native.PLAN, native.REFINEMENT):
            for module in (native, flight):
                module.collect(Local, 1240, resume=False, replay=False, plan=plan)
                path = module.path(1240, plan)
                digest = archive.digest(path)
                module.collect(Local, 1240, resume=True, replay=False, plan=plan)
                module.collect(Local, 1240, resume=False, replay=True, plan=plan)
                self.assertEqual(module.validate(plan=plan), {str(path.relative_to(cohort.FOLDER)): digest})
                if plan == native.PLAN:
                    original[module] = digest
                else:
                    self.assertNotEqual(digest, original[module])
                    self.assertEqual(archive.digest(module.path(1240)), original[module])

        p = native.REFINEMENT
        data = flight.read(1240, plan=p)
        self.assertEqual(str(data["native"]), archive.digest(native.path(1240, p)))
        for module in (native, flight):
            with self.assertRaises(ValueError):
                module.check(1240, module.read(1240), plan=p)
        for case in p.learned:
            altered = data["values"].copy()
            altered[flight.cases(p).index(case), 1, 0, 0, 0] += 0.05
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "native panel"):
                flight.check(1240, data | {"values": altered}, p)
