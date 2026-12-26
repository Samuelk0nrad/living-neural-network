"""Public hand forecasts, physical branches, paired scoring and portable replay."""

import io
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import hand_response as study


def _cli(*args):
    with redirect_stdout(io.StringIO()) as out:
        study.main(list(map(str, args)))
    return out.getvalue()


def _constant(bias):
    return study.policy.Weights(
        np.zeros((2, 11), np.float32),
        np.zeros(2, np.float32),
        np.zeros((8, 1), np.float32),
        np.array([bias] + [0] * 7, np.float32),
    )


class HandResponseTests(TestCase):
    def test_public_lineage_and_extra(self):
        extra = study.ROOT / "students" / "course-hard-a-rattle.npz"
        nets, meta = study._models({"hard": extra})
        self.assertEqual(list(nets), [*study.DEFAULTS, "hard"])
        self.assertTrue(meta["same_head"][2:].all())
        ids = dict(zip(meta["names"], meta["sha256"], strict=True))
        self.assertEqual(meta["parents"][-1], ids["long_run"])
        for name, parent in study.STUDENTS.items():
            self.assertEqual(meta["parents"][list(nets).index(name)], ids[parent])
        with self.assertRaisesRegex(ValueError, "screen weights"):
            study._student(study.FLIGHT, ids["long_run"], {})
        with self.assertRaisesRegex(ValueError, "screen lineage"):
            study._student(study.FLIGHT, ids[study.FLIGHT], {"source": {}})

    def test_physical_motor_signs_and_anonymous_hand_readings(self):
        seeds, targets = study._panel()
        for m in study.ARMS:
            world = study._world(m, seeds[:4], targets[:4])
            before = world.sense()

            class Exact:
                h = np.zeros(1)

                def forecast(self, command, world=world):
                    branch = deepcopy(world)
                    branch.step(command)
                    return (branch.observe("full") - world.observe("full"),)

            predicted, actual = study._branch(world, [Exact()])
            np.testing.assert_array_equal(world.sense(), before)
            np.testing.assert_allclose(predicted[0], actual, atol=1e-14, rtol=0)
            self.assertTrue((abs(actual[..., -2:]).sum(-1) > 0).all())

            class BadMemory(Exact):
                def forecast(self, command):
                    self.h += 1
                    return super().forecast(command)

            with self.assertRaisesRegex(ValueError, "mutated memory"):
                study._branch(world, [BadMemory()])

    def test_effect_weighting_sign_and_magnitude_are_distinct(self):
        y = np.array([[[1.0, 0.0]], [[-3.0, 0.0]]])
        p = np.stack((y, -y, np.zeros_like(y), y / 2, abs(y)))
        # First column pools starts. The other columns sample just one start twice.
        weights = np.array([[1, 2, 0], [1, 0, 2]])
        scores = study._scores(study._totals(p, y), weights)
        np.testing.assert_allclose(scores["direction"][:, 0], [100, 0, 50, 100, 25])
        np.testing.assert_allclose(scores["direction"][-1], [25, 100, 0])
        np.testing.assert_allclose(scores["skill"][:4, 0], [1, -3, 0, 0.75])
        np.testing.assert_allclose(scores["gain"][:, 0], [1, 1, 0, 0.5, 1])
        np.testing.assert_allclose(scores["magnitude"][:, 0], [0, 0, 1, 0.5, 0])
        counts = study._weights()
        np.testing.assert_array_equal(counts, study._weights())
        self.assertTrue((counts.sum(0) == study.N).all())
        self.assertEqual(study._interval(counts, 0, 0, 1), "+0.0 [+0.0, +0.0]")

    def test_measure_offline_rescore_replay_and_corruption(self):
        # A tiny deterministic simulation exercises the actual writer and replay.
        seeds, targets = study._panel()
        panel = {"seeds": seeds[:2], "targets": targets[:2]}
        start_sha = study.arm_keep._digest(panel)
        label = "more"
        nets = {k: _constant(0 if k == "long_run" else 0.25) for k in (*study.DEFAULTS, label)}
        ids = {k: f"{i:064x}" for i, k in enumerate(nets, 1)}
        parents = {"extended": "parent", "long_run": "parent", **study.STUDENTS}
        meta = {
            "names": np.array(list(nets)),
            "sha256": np.array(list(ids.values())),
            "parents": np.array([ids.get(parents.get(k), "") for k in nets]),
            "same_head": np.ones(len(nets), bool),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.multiple(study, N=2, START_SHA=start_sha),
            patch.object(study, "_models", return_value=(nets, meta)) as models,
        ):
            path = Path(tmp) / "panel.npz"
            extra = ("--extra", f"{label}={tmp}/private.npz")
            report = _cli(path, "--measure", *extra)
            models.assert_called_once_with({label: Path(tmp) / "private.npz"})
            with self.assertRaises(FileExistsError):
                study.measure(path)
            self.assertNotIn(tmp, report)
            for value in ("Speed abs %", "Hand magnitude error", "| more |", "long_run 64", "Hand pp [95%]"):
                self.assertIn(value, report)
            self.assertEqual(report, _cli(path, "--replay", *extra))
            with (
                patch.object(study, "_models", side_effect=AssertionError),
                patch.object(study, "_panel", side_effect=AssertionError),
                patch.object(study.policy, "load", side_effect=AssertionError),
            ):
                self.assertEqual(report, _cli(path))
            data = study.read(path)
            self.assertFalse(data["predicted3"].any())
            self.assertTrue((data["actual5"][..., -2:] != 0).any())
            self.assertFalse(study.arm_keep._column(data["visits3"], "power")[2].any())
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                study.read(path, meta | {"sha256": meta["sha256"][:-1]})
            for key, index, error in (
                ("targets", (0, 0), "starts"),
                ("seeds", 0, "starts"),
                ("amplitude", (), "amplitude"),
                ("predicted5", (1, 2, 0, 0, 0), "checksum"),
                ("actual3", (0, 0, 0, 0), "checksum"),
            ):
                with self.subTest(key=key):
                    changed = data[key].copy()
                    changed[index] += 1
                    with self.assertRaisesRegex(ValueError, error):
                        study._validate(data | {key: changed})
            with self.assertRaisesRegex(ValueError, "ancestry"):
                study._validate(data | {"parents": data["parents"][::-1]})
            with self.assertRaisesRegex(ValueError, "inventory"):
                study._validate(data | {"path": "unexpected"})
            with (
                patch.object(study, "_collect", return_value=data | {"actual3": data["actual3"][::-1]}),
                self.assertRaisesRegex(ValueError, "replay mismatch"),
            ):
                study.replay(path)

    def test_malformed_options_before_io(self):
        for args in (
            ("--extra", "other=missing.npz"),
            ("--measure", "--replay"),
            ("--measure", "--extra", "bad"),
            ("--measure", "--extra", "x=file", "--extra", "x=other"),
            ("--replay", "--extra", "../x=file"),
            ("--replay", "--extra", "long_run=file"),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _cli("missing.npz", *args)
