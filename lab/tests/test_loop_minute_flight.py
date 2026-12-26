"""Public plug fixtures and synthetic trajectories only. No controller rollouts."""

import gzip
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from lab.continual.loop import flight_transfer as flight
from lab.continual.loop import hover_check, motor_diversity, policy
from lab.continual.loop import minute_flight as study
from lab.tests.test_loop_flight_transfer import _launch

STEADY = (0, 0, 1.5, 0, 0, 0.5, 1)
AWAY = (0.4, 0, 1.5, 0, 0, 0.5, 1)


def _body(n=3000, changes=None):
    before = [STEADY] * n
    for index, state in (changes or {}).items():
        before[index] = state
    return SimpleNamespace(
        before=before,
        crashes=int(n < 3000),
        rewards=[0.0] * 500 + [-0.75] * 1000,
        _wiring=SimpleNamespace(faults=0),
    )


def _cli(*args):
    with redirect_stdout(io.StringIO()) as output:
        study.main(list(map(str, args)))
    return output.getvalue()


class MinuteFlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = {"alpha": b"private-a", "beta": b"private-b"}
        cls.cables = [flight._cable(_launch(s, 38)) for s in study.SEEDS]
        cls.manifest = study._manifest(
            dict(weights=study._ids(cls.weights), protocol=study.PROTOCOL, cables=cls.cables, **study._lineage())
        )
        cls.key = next(study._keys(cls.manifest))
        cls.clear = study._measure(_body())
        cls.recovered = study._measure(_body(1000, {260: AWAY, 261: AWAY}))

    def test_scoring_on_contact_tick_and_native_windows(self):
        for n in (0, 1, 49, 50, 51, 249, 250, 999, 1000, 2999, 3000):
            with self.subTest(before=n):
                body = _body(n)
                row = study._measure(body)
                metrics = study._check({**self.key, **row}, self.key)
                self.assertEqual(metrics["first_s"], min(n + 1, 3000) / 50)
                self.assertEqual(row["reward"], -0.5)
                for seconds in (5, 20, 60):
                    end = 50 * seconds
                    self.assertIs(metrics[f"clear_{seconds}s"], n >= end)
                    self.assertIs(metrics[f"sustained_{seconds}s"], n >= end)
                    self.assertEqual(metrics[f"stable_{seconds}s"], min(n, end) / 50)
                    self.assertEqual(metrics[f"held_{seconds}s"], max(0, min(n, end) - 50) / 50)
                self.assertEqual(row["peak_tick"], 1 if n else None)
                self.assertIsNone(metrics["recovery_s"])

    def test_boundaries_and_first_return_censoring(self):
        fast = (0, 0, 1.5, 0, 0, 0.50001, 1)
        high = (0, 0, 1.7001, 0, 0, 0, 1)
        tilted = (0, 0, 1.5, 0, 0, 0, 0.96)
        row = study._measure(_body(changes={1: high, 50: AWAY, 51: fast, 200: tilted}))
        metrics = study._metrics(row)
        self.assertEqual(metrics["stable_5s"], 246 / 50)
        self.assertEqual(metrics["held_5s"], 197 / 50)
        self.assertFalse(metrics["sustained_5s"])
        self.assertEqual(metrics["deviation_s"], 1.02)
        self.assertEqual(metrics["recovery_s"], 0.04)
        self.assertEqual((row["peak_m"], row["peak_tick"]), (0.4, 51))
        self.assertTrue(study._metrics(study._measure(_body(changes={49: fast})))["sustained_60s"])
        for n in (51, 3000):
            lost = study._metrics(study._measure(_body(n, {n - 1: fast})))
            self.assertEqual(lost["deviation_s"], n / 50)
            self.assertIsNone(lost["recovery_s"])
        self.assertIsNone(study._metrics(study._measure(_body(52, {49: fast, 50: fast})))["deviation_s"])

    def test_ordinary_native_driver_and_projected_wiring(self):
        self.assertEqual(study.SEEDS, tuple(range(3187000, 3187064)))
        self.assertEqual(study._digest(self.cables), study.CABLE_SHA)
        keys = list(study._keys(self.manifest))
        self.assertEqual(len(keys), 512)
        for key in keys:
            expected = flight._cable(_launch(key["seed"], key["sensors"]))
            self.assertEqual(key["cable_sha256"], study._digest(expected))
        for sensors, delay in product((12, 38), (0, 40)):
            key = next(k for k in keys if k["sensors"] == sensors and k["delay_ms"] == delay)
            raw = self.weights[key["name"]]
            with (
                patch.object(policy, "load", return_value=(object(), {})) as load,
                patch.object(motor_diversity, "_Launch", side_effect=_launch) as launch,
                patch.object(hover_check, "_run") as run,
                patch.object(study, "_measure", return_value=self.clear) as measure,
            ):
                self.assertEqual(study._fly(raw, key), self.clear)
                launch.assert_called_once_with(key["seed"], sensors)
                self.assertEqual(load.call_args.args[0].getvalue(), raw)
                run.assert_called_once_with(
                    load.return_value[0], [measure.call_args.args[0]], (key["seed"],), delay, 1500
                )
                with self.assertRaisesRegex(ValueError, "unpaired wiring"):
                    study._fly(raw, dict(key, cable_sha256="0" * 64))
                with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                    study._fly(b"wrong", key)
                self.assertEqual(run.call_count, 1)

    def test_summary_separates_lost_unrecovered_and_never_deviated(self):
        broken = study._measure(_body(51, {50: AWAY}))
        rows = [self.key | item for item in (self.clear, self.recovered, broken, study._measure(_body(0)))]
        cell = study._cell("alpha", 38, 0, rows)
        self.assertEqual((cell["visits"], cell["deviations"], cell["recovered"]), (4, 2, 1))
        self.assertEqual(cell["recovery_s"], 0.04)
        empty = study._cell("alpha", 38, 0, rows[-1:])
        self.assertIsNone(empty["worst"])
        self.assertIsNone(empty["recovery_s"])
        self.assertEqual(empty["stable_60s"], 0)

    def test_reject_inconsistent_physical_measurements(self):
        for change in (
            {"seed": 1},
            {"delay_ms": False},
            {"sensors": 38.0},
            {"crashes": 1},
            {"before": 3001},
            {"peak_tick": 0},
            {"peak_m": 0.4},
            {"reward": float("nan")},
            {"stable_bits": "ff"},
            {"extra": "private path"},
            {"cable_sha256": "1" * 64},
            {"sha256": "b" * 64},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study._check(self.key | self.clear | change, self.key)
        last = study._measure(_body(2999))
        with self.assertRaisesRegex(ValueError, "padding"):
            study._check(self.key | last | {"stable_bits": self.clear["stable_bits"]}, self.key)
        bad = _body()
        bad._wiring.faults = 1
        with self.assertRaisesRegex(ValueError, "visit"):
            study._measure(bad)
        with (
            patch.object(hover_check, "_physical", return_value={"clear": False}),
            self.assertRaisesRegex(ValueError, "native hover agreement"),
        ):
            study._measure(_body())

    def test_interrupt_resume_refuse_stale_or_corrupt_shard_and_report_offline(self):
        calls = []

        def fake(raw, key):
            self.assertEqual(raw, self.weights[key["name"]])
            calls.append(key)
            if len(calls) == 6:
                raise InterruptedError
            return self.recovered if key["delay_ms"] else self.clear

        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "_cables", return_value=self.cables),
            patch.object(study, "_fly", side_effect=fake),
        ):
            out = Path(tmp) / "results"
            args = []
            for name, raw in self.weights.items():
                path = Path(tmp) / f"private-{name}.npz"
                path.write_bytes(raw)
                args.extend(["--weight", f"{name}={path}"])
            with self.assertRaises(InterruptedError):
                _cli(out, *args)
            self.assertFalse((out / study.FILE).exists())
            self.assertEqual(len(list(out.rglob("*-*.json.gz"))), 5)
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                study.write(out, dict(self.weights, alpha=b"changed"))
            with (
                patch.object(study, "_lineage", return_value={"numpy": "0.0"}),
                self.assertRaisesRegex(ValueError, "source or NumPy"),
            ):
                study.write(out, self.weights)
            shard = study._shard_path(out, self.key)
            original = shard.read_bytes()
            data = study._read(shard)
            shard.unlink()
            study._save(shard, dict(data, manifest_sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "shard lineage"):
                study.write(out, self.weights)
            shard.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "archive"):
                study.write(out, self.weights)
            self.assertEqual(len(calls), 6)
            shard.write_bytes(original)
            table = _cli(out, *args)
            self.assertEqual(calls[:5] + calls[6:], list(study._keys(self.manifest)))
            self.assertEqual(calls[5], calls[6])
            self.assertEqual(_cli(out, *args), table)
            self.assertEqual(len(calls), 513)
            archive = Path(tmp) / "standalone.gz"
            archive.write_bytes((out / study.FILE).read_bytes())
            self.assertNotIn(b"private", gzip.decompress(archive.read_bytes()))
            self.assertEqual(_cli(archive, "--verify", *args), table)
            for path in Path(tmp).glob("*.npz"):
                path.unlink()
            with patch.object(study, "_lineage", side_effect=AssertionError):
                summary = json.loads(_cli(archive, "--json"))
            self.assertEqual(summary["weights"], study._ids(self.weights))
            self.assertEqual(len(summary["cells"]), 12)
            both = next(r for r in summary["cells"] if r["delay_ms"] == "both")
            self.assertEqual(both["visits"], 128)
            self.assertEqual([both[f"clear_{s}s"] for s in study.WINDOWS], [128, 128, 64])
            self.assertEqual([both[f"sustained_{s}s"] for s in study.WINDOWS], [128, 64, 64])
            self.assertEqual(both["stable_60s"], (60 + 998 / 50) / 2)
            self.assertEqual((both["recovered"], both["deviations"], both["recovery_s"]), (64, 64, 0.04))
            self.assertEqual(both["worst"], {"seed": 3187000, "delay_ms": 40, "distance_m": 0.4, "at_s": 5.22})
            bad = json.loads(gzip.decompress(archive.read_bytes()))
            bad["data"]["rows"].pop()
            archive.write_bytes(gzip.compress(study._json(bad)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.validate(archive)
            with self.assertRaises(ValueError):
                study._validate(bad["data"])

    def test_inventory_and_cli_reject_invalid_entries(self):
        for change in (
            {"protocol": dict(study.PROTOCOL, hz=25)},
            {"cables": self.cables[::-1]},
            {"sources": {}},
            {"weights": {"../bad": "a" * 64}},
            {"weights": {"x": "bad"}},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                study._manifest(self.manifest | change)
        for args in (("--weight", "a=a", "--weight", "a=b"), ("--weight", "../a=x"), ("--verify",), ("--jobs", "0")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _cli("missing", *args)


if __name__ == "__main__":
    unittest.main()
