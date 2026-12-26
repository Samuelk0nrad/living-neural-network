"""Portable matched arm scoring, checkpoint verification and replay."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual.loop import arm_keep as study


def _weight(bias):
    """A width-one recurrent policy sending a constant motor command."""
    buffer = io.BytesIO()
    np.savez(
        buffer,
        **{
            "meta": json.dumps({"recipe": {"width": 1}}),
            "mix.weight": np.zeros((2, 11), np.float32),
            "mix.bias": np.zeros(2, np.float32),
            "read.weight": np.zeros((8, 1), np.float32),
            "read.bias": np.array([bias] + [0] * 7, np.float32),
        },
    )
    return buffer.getvalue()


def _cli(*args):
    with redirect_stdout(io.StringIO()) as out:
        study.main(list(map(str, args)))
    return out.getvalue()


class ArmKeepTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = {"still": _weight(0), "move-1": _weight(0.25)}
        cls.doc = study._collect(cls.weights)

    def test_constant_commands_and_paired_reports(self):
        data = study._validate(self.doc, self.weights)
        np.testing.assert_array_equal(data["full"][0], data["baseline"][:, 0])
        np.testing.assert_array_equal(data["full"][0], data["rotated"][0])
        self.assertFalse(study._hits(data)[0].any())
        self.assertTrue((study._column(data["full"][1], "power") > 0).all())
        report = study.results(data, ["move-1", "still"])
        self.assertIn("Changes subtract move-1", report)
        self.assertIn("| still | 0 | 0 |", report)
        self.assertIn("Changes subtract still", study.results(data, reference="still"))
        self.assertNotIn("move-1", study.results(data, ["still"]))
        delta = np.stack([np.ones(3), -np.ones(3)])
        draws = np.array([[0, 0, 1], [1, 2, 2]])
        self.assertEqual(study._interval(delta, draws), "+0.000 [+0.000, +0.000]")

    def test_portable_offline_read_exact_replay_and_weight_validation(self):
        with TemporaryDirectory() as tmp, patch.object(study, "_collect", return_value=self.doc) as collect:
            out = Path(tmp) / "panel.npz"
            args = []
            for name, raw in self.weights.items():
                path = Path(tmp) / f"private-{name}.npz"
                path.write_bytes(raw)
                args.extend(["--weight", f"{name}={path}"])
            report = _cli(out, *args)
            with self.assertRaises(FileExistsError):
                _cli(out, *args)
            self.assertEqual(report, _cli(out, "--verify", *args))
            self.assertEqual(report, _cli(out, "--replay", *args[2:], *args[:2]))
            self.assertEqual(list(collect.call_args.args[0]), list(self.weights))
            self.assertEqual(collect.call_count, 2)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                _cli(out, "--replay", *args)
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                _cli(out, "--verify", *args[:2])
            self.assertEqual(collect.call_count, 2)
            for file in Path(tmp).glob("private-*"):
                file.unlink()
            with (
                patch.object(study.matched, "read", side_effect=AssertionError),
                patch.object(study.policy, "load", side_effect=AssertionError),
            ):
                self.assertEqual(report, _cli(out))
                self.assertNotIn("move-1", _cli(out, "--label", "still"))
            self.assertNotIn(tmp, report)
            self.assertNotIn("private", report)
            collect.return_value = self.doc | {"full": self.doc["full"][::-1]}
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                study.replay(out, self.weights)

    def test_changed_records_and_inconsistent_histories(self):
        for key, index, error in (
            ("seeds", 0, "matched starts"),
            ("targets", (0, 1), "matched starts"),
            ("late_ticks", (), "late_ticks"),
            ("inside", (0, 0, 0, 0), "touch"),
            ("rotated", (0, 0, 0, study.reach.FIELDS.index("power")), "rotated power"),
            ("full", (0, 0, 0, study.reach.FIELDS.index("joint_path")), "checksum"),
        ):
            with self.subTest(key=key):
                changed = self.doc[key].copy()
                changed[index] += 1
                with self.assertRaisesRegex(ValueError, error):
                    study._validate(self.doc | {key: changed})
        with self.assertRaisesRegex(ValueError, "inventory"):
            study._validate(self.doc | {"path": "private"})

    def test_reject_bad_names_and_incomplete_options_before_io(self):
        for args in (
            ("--weight", "one=a", "--weight", "one=b"),
            ("--weight", "private/path=a"),
            ("--weight", "bad"),
            ("--weight", "one=a", "--label", "two"),
            ("--weight", "one=a", "--reference", "two"),
            ("--replay",),
            ("--verify",),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _cli("missing", *args)
