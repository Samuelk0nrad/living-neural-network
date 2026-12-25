"""The scaling comparison changes the selected aspect of the same training recipe."""

from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cohort, post, pretraining, tables
from lab.continual.loop import capacity as c


class CapacityTraining(TestCase):
    def test_schedules_and_controlled_changes(self):
        for i in c.FITS:
            for stage in c.STAGES:
                a = c.schedule("baseline", i, stage)
                self.assertEqual(a, post.schedule(i) if stage == "online" else pretraining.schedule(i))
                longer = c.schedule("longer", i, stage)
                self.assertEqual(longer, replace(a, pretrain=4 * a.pretrain, updates=4 * a.updates))
                self.assertEqual(c.schedule("wider", i, stage), replace(a, width=256))
                self.assertEqual(c.schedule("expanded", i, stage), replace(longer, width=256))
                keep = replace(a, pretrain=0, compare=1, replay=1, local=4, auxiliary=0.065)
                self.assertEqual(c.schedule("retain", i, stage), keep if stage == "goals" else a)
                for case in c.CASES:
                    self.assertEqual(c.schedule(case, i, stage).batches(), a.batches())
            self.assertEqual(c.path("retain", i, "physics"), c.path("baseline", i, "physics"))
            self.assertEqual(c.path("baseline", i, "online"), post.path("physics", i))
            self.assertEqual([c.step("longer", i, s) for s in c.STAGES], [8192, 32768, 12288])
            self.assertEqual([c.step("expanded", i, s) for s in c.STAGES], [8192, 32768, 12288])
            self.assertEqual([c.step("retain", i, s) for s in c.STAGES], [2048, 6144, 3072])
        for bad in [("larger", 1240, "goals"), ("baseline", 1239, "online"), ("retain", 1248, "physics")]:
            with self.assertRaises(ValueError):
                c.schedule(*bad)

    def test_validation_export_and_resume_without_gpu(self):
        import json

        i = c.FITS[0]
        c.fit("baseline", i, resume=True)
        with (
            TemporaryDirectory() as work,
            patch.object(c, "ROOT", Path(work) / "portable"),
            patch.object(cohort, "TRAIN", Path(work) / "training"),
        ):
            # Synthesize the metadata only. The temporary files never enter
            # the real archive and never yield an experimental measurement.
            for case, stage in product(c.CASES[1:], c.STAGES):
                if case == "retain" and stage == "physics":
                    continue
                cfg = c.schedule(case, i, stage)
                width = cfg.width
                n = c.step(case, i, stage)
                rows = [[t, 0, 0, 0, 0, 0, 0] for t in range(512, n + 1, 512)]
                info = {"recipe": asdict(cfg), "step": n, "history": rows}
                prev = c.parent(case, stage)
                if prev:
                    info["source"] = {
                        "sha256": archive.digest(c.path(case, i, prev)),
                        "seed": i,
                        "step": c.step(case, i, prev),
                    }
                arrays = {
                    "mix.weight": (2 * width, 3 * width + 8),
                    "mix.bias": (2 * width,),
                    "read.weight": (8, width),
                    "read.bias": (8,),
                }
                phase = "online" if stage == "online" else "goals"
                src = cohort.TRAIN / f"capacity-{case}-{i}-{phase}" / f"step-{n}.npz"
                archive.output(
                    src, meta=json.dumps(info), **{k: np.zeros(shape, np.float32) for k, shape in arrays.items()}
                )
                if stage != "online":
                    c.development.copy_once(src, c.path(case, i, stage))
                else:
                    c.fit(case, i, resume=True)
                    self.assertEqual(archive.digest(src), archive.digest(c.path(case, i, stage)))
                    c.fit(case, i, resume=True)
                    with self.assertRaises(ValueError):
                        c.fit(case, i, resume=False)
                    info["source"]["sha256"] = "wrong"
                    archive.output(
                        src, meta=json.dumps(info), **{k: np.zeros(shape, np.float32) for k, shape in arrays.items()}
                    )
                    with self.assertRaises(ValueError):
                        c.model(case, i, stage, file=src)
                    self.assertEqual(c.model(case, i, stage).count, 399880 if case in ("wider", "expanded") else 101640)


class CapacityMeasurements(TestCase):
    def test_seed_ranges_and_no_change_to_primary_suite(self):
        starts, cables = set(), set()
        self.assertEqual(c.FITS, cohort.FITS[:8])
        for j, i in enumerate(c.FITS):
            self.assertEqual(c.seeds(i), list(range(470000 + 8 * j, 470008 + 8 * j)))
            starts.update(c.seeds(i))
            cables.update(range(c.cable_seed(i), c.cable_seed(i) + c.retention.N))
        self.assertEqual(len(starts), 64)
        self.assertEqual(len(cables), 1024)
        self.assertTrue(starts.isdisjoint(cables))
        self.assertTrue(starts.isdisjoint(s for i in cohort.FITS for s in post.seeds(i)))
        self.assertEqual(c.ROOT, cohort.FOLDER / "capacity")

    def test_paired_blocks_transfer_and_multiplicity(self):
        # The four supplementary bodies move against the primary effect.
        shape = (len(c.FITS), len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(c.streaming.FIELDS))
        scores = {"baseline": [0] * 8, "longer": [0.2] * 8, "wider": [0.1] * 7 + [-0.1], "retain": [0.1] * 4 + [0] * 4}
        records = {}
        for case, z in scores.items():
            row = np.zeros(shape)
            row[:, :7, :, :, 0] = np.asarray(z)[:, None, None, None]
            row[:, 7:, :, :, 0] = -np.asarray(z)[:, None, None, None]
            row[0, archive.BODIES.index("raw_drone"), 1, 0, 3] = 3
            records[case] = c.statistics.summary(row)
            self.assertAlmostEqual(records[case]["transfer"], -np.mean(z))
            self.assertEqual(records[case]["ordinary"]["raw_drone"], 0)
            self.assertEqual(records[case]["delayed_failures"]["raw_drone"], 3)
            np.testing.assert_allclose(records[case]["blocks"], z)
        tests = c.comparisons(records)
        self.assertEqual(tests["longer"]["adjusted"], 3 / 256)
        self.assertAlmostEqual(tests["longer"]["low"], 0.2)
        self.assertTrue(tests["longer"]["passed"])
        self.assertEqual(tests["wider"]["adjusted"], 18 / 256)
        self.assertFalse(tests["wider"]["passed"])
        self.assertEqual(tests["retain"]["p"], 1 / 16)
        self.assertEqual(tests["retain"]["negative"], 0)
        self.assertEqual(tests["retain"]["adjusted"], 18 / 256)
        records["expanded"] = {"blocks": [0.4] * 8}
        self.assertEqual(c.comparisons(records), tests)
        records["wider"]["blocks"].pop()
        with self.assertRaises(ValueError):
            c.comparisons(records)

    def test_width_by_training_interaction_uses_paired_runs_and_a_separate_family(self):
        x = np.arange(8) / 64
        b, d = x + 0.125, x + 0.25
        extra = np.array([0.125] * 7 + [-0.125])
        rows = {"baseline": x, "longer": b, "wider": d, "expanded": d + 0.125 + extra}
        records = {k: {"blocks": v.tolist()} for k, v in rows.items()}
        changes = c.interactions(records)
        np.testing.assert_array_equal(changes["experience"]["blocks"], 0.125 + extra)
        np.testing.assert_array_equal(changes["width"]["blocks"], 0.25 + extra)
        np.testing.assert_array_equal(changes["interaction"]["blocks"], extra)
        self.assertEqual(changes["experience"]["negative"], 0)
        self.assertEqual(changes["interaction"]["negative"], 1)
        self.assertEqual(changes["interaction"]["adjusted"], 9 / 256)
        records["expanded"]["blocks"] = [0.9]
        with self.assertRaises(ValueError):
            c.interactions(records)
        records["expanded"]["blocks"] = [np.nan] * 8
        with self.assertRaises(ValueError):
            c.interactions(records)

    def test_scaling_names_are_distinct_from_the_earlier_goal_budget(self):
        labels = [tables.capacity_label(k) for k in c.CASES]
        self.assertEqual(len(set(labels)), len(c.CASES))
        self.assertIn("4× training", tables.capacity_label("longer"))
        self.assertNotIn(tables.label("longer"), labels)
        self.assertIn("Wider + longer", labels)

    def test_motion_uses_observations_and_matched_commands(self):
        raw = np.zeros((len(c.FITS), *c.shapes()["motion"]))
        raw[:, 0, 0, ..., 0] = 1
        raw[:, 1, 2, ..., 0] = 1
        r = c.prediction(raw)
        self.assertAlmostEqual(r["physics"]["motion"], 1 / 48)
        np.testing.assert_allclose(r["goals"]["blocks"], np.full(len(c.FITS), 40 / 48))

    def test_history_replacement_and_delayed_action_order(self):
        shape = c.shapes()
        data = {k: np.zeros((2, *s)) for k, s in shape.items()}
        y = np.linspace(-0.9, 0.9, c.effects.ACTIONS)
        data["forecast"][:] = y
        data["common"][:] = -y
        data["trace"][:, :, :, ..., 1:] = y[:, None]
        data["trace"][:, :, 0, ..., 0] = y
        data["common_trace"][:] = data["trace"]
        data["sensor"][..., 0] = 0.5
        data["common_sensor"][..., 0] = 0.2
        d = c.interventions(data, data)
        self.assertAlmostEqual(d["0"]["common_sensor"]["error"], 0.2)
        self.assertAlmostEqual(d["40"]["sensor"]["error"], 0.5)
        self.assertEqual(d["0"]["tests"]["40"]["ordering"]["weighted"], 1)
        self.assertIsNone(d["40"]["tests"]["40"]["ordering"]["weighted"])
        self.assertEqual(d["40"]["tests"]["40"]["ties"], 1.0)
        for lag in ("0", "40"):
            later = d[lag]["tests"]["160"]
            self.assertEqual(later["ordering"]["weighted"], 1.0)
            self.assertEqual(later["common"]["ordering"]["weighted"], 0.0)
            self.assertEqual(later["weighted_by_fit"], [1, 1])
            self.assertEqual(later["common"]["weighted_by_fit"], [0, 0])
            np.testing.assert_allclose(d[lag]["error_by_fit"]["common_sensor"], [0.2, 0.2])
            self.assertAlmostEqual(later["effect"], later["common"]["effect"])
            self.assertAlmostEqual(later["estimate"], -later["common"]["estimate"])

    def test_corruption_and_trial_identities(self):
        with TemporaryDirectory() as tmp, patch.object(c, "ROOT", Path(tmp)):
            case, i = "baseline", c.FITS[0]
            raw = c.metadata(case, i)
            raw.update(
                {
                    k: np.zeros(s, np.float32 if k in ("forecast", "common") else np.float64)
                    for k, s in c.shapes().items()
                }
            )
            raw["online"][..., 5] = 2
            c.check(case, i, raw)
            archive.output(c.trial(case, i), **raw)
            self.assertEqual(set(c.read(case, i)), set(c.shapes()))
            for field, index, value in (
                ("online", (0, 0, 0, 5), 1),
                ("goals", (0, 0, 0, 3), 0.5),
                ("motion", (0, 0, 0, 6), 0.1),
                ("trace", (0, 1, 0, 0, 1, 0), 0.05),
                ("common", (0, 0, 0, 0, 0), 0.001),
                ("common_sensor", (1, 0, 0, 0, 0), 0.05),
                ("sensor", (0, 0, 0, 0, 0), np.nan),
                ("belief", (0, 0, 0, 0, 0), 2),
            ):
                old = raw[field][index]
                raw[field][index] = value
                with self.assertRaises(ValueError):
                    c.check(case, i, raw)
                raw[field][index] = old
            with self.assertRaises(ValueError):
                c.check(case, i, {**raw, "extra": 1})
            with self.assertRaises(ValueError):
                c.check(case, i, {**raw, "trace": raw["trace"].astype(np.float32)})
            raw["starts"][0] += 1
            with self.assertRaises(ValueError):
                c.check(case, i, raw)

    def test_fresh_comparison_uses_baseline_history(self):
        # One off-study trajectory. No recorded trials or GPU are needed.
        with patch.object(c, "seeds", return_value=[880000, 880001]):
            r = c._visit((["baseline"], c.FITS[0], "polar", 40))["baseline"]
        np.testing.assert_array_equal(r["forecast"], r["common"])
        np.testing.assert_array_equal(r["trace"], r["common_trace"])
        np.testing.assert_array_equal(r["sensor"][..., [0, 2]], r["common_sensor"])
        self.assertTrue((r["online"][:, 5] == 2).all())
        self.assertTrue((r["trace"][..., 0] == r["trace"][..., :1, 0]).all())
