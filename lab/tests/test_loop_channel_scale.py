"""Offline checks for the channel grid, CPU measurements and reported table."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lab.continual.loop import channel_scale as scale


class ChannelScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = scale.validate()

    def test_table_and_scaling(self):
        rows = self.report["rows"]
        text = scale.FILE.with_suffix(".md").read_text(encoding="utf-8")
        self.assertEqual([line for line in text.splitlines() if line.startswith("|")], list(scale.table(rows)))
        self.assertEqual(len(rows), 12)
        layouts = [(4, 2), (8, 2), (38, 4), (38, 8), (76, 16), (128, 24)]
        for d, count, factor in ((128, 101640, 316.5), (256, 399880, 318.6)):
            group = [r for r in rows if r["width"] == d]
            self.assertEqual([(r["sensors"], r["motors"]) for r in group], layouts)
            self.assertEqual({r["parameters"] for r in group}, {count})
            self.assertEqual(group[-1]["state_bytes"], 384 * group[0]["state_bytes"])
            saved = [r["saved_bytes"] for r in group]
            self.assertAlmostEqual(saved[-1] / saved[0], factor, places=1)
            self.assertAlmostEqual(saved[1] / saved[0], 1.93, places=2)
            self.assertAlmostEqual(saved[3] / saved[2], 1.93, places=2)
            self.assertAlmostEqual(saved[4] / saved[3], 3.9, places=1)

    def test_incomplete_or_duplicate_grid_and_wrong_protocol(self):
        changes = {
            "batch": 1,
            "steps": 4,
            "repeats": 1,
            "threads": True,
            "clock": "wall",
            "checkpoints": {},
            "cpu_seconds": 0,
            "peak_rss_bytes": -1,
        }
        for key, value in changes.items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                scale.check({**self.report, key: value})
        rows = self.report["rows"]
        for altered in (rows[:-1], [rows[1], *rows[1:]], rows[::-1]):
            with self.assertRaises(ValueError):
                scale.check({**self.report, "rows": altered})

    def test_derived_counts_storage_and_agreement(self):
        row = self.report["rows"][3]
        changes = {key: row[key] + 1 for key in ("seed", "parameters", "state_bytes", "projections", "projection_macs")}
        changes.update(
            saved_bytes=4 * row["state_bytes"] - 1,
            logical_bytes=row["saved_bytes"],
            max_command_delta=2.1e-5,
            loss=float("inf"),
        )
        for key, value in changes.items():
            data = deepcopy(self.report)
            data["rows"][3][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                scale.check(data)

    def test_storage_must_increase_along_both_axes(self):
        for index, other in ((1, 0), (6, 0)):
            data = deepcopy(self.report)
            data["rows"][index]["saved_bytes"] = data["rows"][other]["saved_bytes"]
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "storage"):
                scale.check(data)

    def test_timing_samples(self):
        invalid = [[], [1.0] * 6, [1.0] * 8]
        invalid.extend([v] * 7 for v in (0, -1, True, float("nan"), float("inf")))
        for key in ("policy_cpu_ms", "train_cpu_ms"):
            for bad in invalid:
                data = deepcopy(self.report)
                data["rows"][-1][key] = bad
                with self.subTest(field=key, samples=bad), self.assertRaises(ValueError):
                    scale.check(data)

    def test_archive_pins_even_plausible_measurements_and_never_overwrites(self):
        with TemporaryDirectory() as temp, patch("builtins.print"):
            file = Path(temp) / "copy.json"
            with patch.object(scale, "generate", return_value=self.report) as generate:
                scale.main(["generate", str(file)])
                scale.main(["validate", str(file)])
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    scale.main(["generate", str(file)])
                generate.assert_called_once()
            for before, after in ((b"72186,", b"72187,"), (b"0.714912,", b"0.714913,")):
                changed = scale.FILE.read_bytes().replace(before, after, 1)
                file.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "published"):
                    scale.validate(file)
                scale.main(["validate", "--rerun", str(file)])
                self.assertEqual(file.read_bytes(), changed)
            data = json.loads(file.read_bytes())
            data["rows"][0]["seed"] += 1
            file.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed"):
                scale.main(["validate", "--rerun", str(file)])

    def test_changed_checkpoint_is_rejected_offline(self):
        with TemporaryDirectory() as temp, patch.object(scale, "ROOT", Path(temp)):
            path = Path(temp) / scale.MODELS[128][0]
            path.parent.mkdir()
            path.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                scale.validate()


if __name__ == "__main__":
    unittest.main()
