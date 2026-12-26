"""Synthetic public archive checks. No simulator or trained weights required."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import change_flight as change

if Path(__file__).with_name("change_compare.py").is_file():
    import change_compare as compare
else:
    from lab.continual.loop import change_compare as compare


class ChangeCompare(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weights = {name: self.root / (name + ".npz") for name in ("plain", "trial")}
        for name, path in self.weights.items():
            path.write_bytes(name.encode())

    def archive(self, names=("trial", "plain"), widths=(12, 38)):
        meta = dict(
            change.PROTOCOL,
            seed=2641000,
            batch=128,
            seconds=8,
            at=75,
            channels=list(widths),
            modes=["steady", "single", "double"],
            torch="synthetic",
            device="cpu",
            pack=len(names),
            models=list(names),
            weights=[hashlib.sha256(self.weights[n].read_bytes()).hexdigest() for n in names],
        )
        y = np.ones((len(names), len(widths), 3, 128, 400), dtype=np.uint8)
        for name, trace in zip(names, y, strict=True):
            for width, branch in zip(widths, trace, strict=True):
                if width == 38:
                    branch[:, ::2] = 0  # matching heterogeneous starts give a zero-width paired interval
                elif name == "trial":
                    branch[:] = 0
                    branch[:, :24:2] = 1
                    branch[:, 0, 0:50], branch[:, 0, 50] = 2, 3  # pre-contact and then a full hold
                    branch[:, 2, 149:199], branch[:, 2, 199] = 2, 3
                    branch[:, 14, 149] = 0  # no prior hold
                    single = branch[1]
                    for i, t in ((4, 150), (6, 250), (8, 201)):
                        single[i, t : t + 50], single[i, t + 50] = 2, 3
                    single[8, 150] = 0  # regain exactly 50 ticks before crashing
                    single[10, 349] = 0  # 50 ticks left
                    single[12, 350] = 0  # 49 ticks left
                    single[18, 150:] = 0
                    single[18, 250] = 1  # immediately outside first two seconds
                    single[20, 399] = 2
                    single[22, 249] = 0
                    branch[2, :, 150:] = np.where(branch[2, :, 150:] == 1, 0, branch[2, :, 150:])
        return {
            "panel": np.array(json.dumps(meta)),
            "ports": change._ports(2641000, 128),
            "lag": np.arange(128) % 2 == 1,
            "trace": y,
        }

    def test_all_launches_first_contact_and_conditional_recovery(self):
        result = compare.summary(self.archive(), self.weights)
        self.assertEqual(len(result["scores"]), 12)
        self.assertEqual(len(result["contrasts"]), 6)
        row = next(r for r in result["scores"] if (r["name"], r["channels"], r["mode"]) == ("trial", 12, "single"))
        self.assertEqual((row["launches"], row["pre_contact"], row["clear"], row["final_hold"]), (128, 2, 122, 4))
        self.assertEqual(
            (row["prior_hold"], row["prior_lost"], row["prior_regained"], row["recovery"]), (9, 8, 3, 3 / 8)
        )
        self.assertAlmostEqual(row["stable_2s"], 749 / 50 / 128)
        self.assertAlmostEqual(row["stable_5s"], 1647 / 50 / 128)
        self.assertIn("3/8", compare.results(result))
        self.assertIsNone(next(r for r in result["scores"] if r["name"] == "plain")["recovery"])
        json.dumps(result, allow_nan=False)

    def test_paired_intervals_and_files_split_by_models_and_widths(self):
        expected = compare.summary(self.archive(), self.weights, reference="trial")
        a, b = self.root / "a.npz", self.root / "b.npz"
        np.savez(a, **self.archive(("plain",)))
        np.savez(b, **self.archive(("trial",), (38,)))
        parts = [b, self.archive(("trial",), (12,)), a]
        self.assertEqual(expected, compare.summary(parts, self.weights, reference="trial"))
        for r in expected["contrasts"]:
            if r["channels"] == 38:
                for metric in compare.METRICS:
                    self.assertEqual(r[metric], [0.0, 0.0, 0.0])
            elif r["mode"] == "double":
                self.assertEqual(r["stable_2s"], [2.0] * 3)
                self.assertEqual(r["stable_5s"], [5.0] * 3)
                self.assertEqual(r["final_hold_pp"], [100.0] * 3)
            elif r["mode"] == "single":
                point, lo, hi = r["stable_5s"]
                self.assertAlmostEqual(point, 5 - 1647 / 50 / 128)
                self.assertLess(lo, point)
                self.assertLess(point, hi)

    def test_no_survivors_and_no_relaunch_credit(self):
        data = self.archive(("plain",))
        data["trace"][..., :50] = 2
        data["trace"][..., 50] = 3
        result = compare.summary(data, {"plain": self.weights["plain"]})
        for row in result["scores"]:
            self.assertEqual((row["pre_contact"], row["prior_hold"], row["final_hold"]), (128, 0, 0))
            self.assertEqual((row["stable_2s"], row["stable_5s"], row["recovery"]), (0.0, 0.0, None))

    def test_cli_and_archive_mapping(self):
        path = self.root / "both.npz"
        np.savez_compressed(path, **self.archive())
        with np.load(path, allow_pickle=False) as archive:
            expected = compare.summary(archive, self.weights, reference="trial")
        args = ["change_compare", str(path), "--reference", "trial"]
        for name, weight in self.weights.items():
            args.extend(["--weight", f"{name}={weight}"])
        for flags, result in (([], compare.results(expected)), (["--json"], json.dumps(expected))):
            with patch("sys.argv", args + flags), patch("sys.stdout", new_callable=io.StringIO) as captured:
                compare.main()
            self.assertEqual(captured.getvalue(), result + "\n")

    def test_reject_bad_evidence(self):
        for fault in ("lag", "ports", "prefix", "queue", "downtime", "seed", "models", "torch", "version", "extra"):
            a, b = self.archive(("plain",)), self.archive(("trial",))
            if fault == "lag":
                a["lag"][0] = True
            elif fault == "ports":
                a["ports"][0] = a["ports"][0, ::-1]
            elif fault == "prefix":
                a["trace"][0, 0, 1, 0, 149] = 0
            elif fault == "queue":
                a["trace"][0, 0, 1, 1, 151] = 0
            elif fault == "downtime":
                a["trace"][0, 0, 1, 0, 220] = 3
            else:
                meta = json.loads(str(a["panel"]))
                meta[fault] = {"seed": 2641001, "models": ["trial"], "torch": "other", "version": True, "extra": 0}[
                    fault
                ]
                a["ports"] = change._ports(meta["seed"], 128)
                a["panel"] = np.array(json.dumps(meta))
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                compare.summary([a, b], self.weights)

    def test_reject_incomplete_or_duplicate_joins_and_wrong_weights(self):
        full = self.archive()
        for files in ([full, full], self.archive(widths=(12,)), self.archive(("plain",)), []):
            with self.assertRaises(ValueError):
                compare.summary(files, self.weights)
        with self.assertRaises(ValueError):
            compare.summary(full, self.weights, reference="missing")
        self.weights["trial"].write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            compare.summary(full, self.weights)


if __name__ == "__main__":
    unittest.main()
