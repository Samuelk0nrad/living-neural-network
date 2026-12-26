"""Synthetic public quad visits. No simulation, checkpoint files or original archive required."""

import gzip
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lab.continual.loop import flight_transfer as flight
from lab.continual.loop import student_flight as study
from lab.tests.test_loop_flight_transfer import _launch, _row


def _cli(*args):
    with redirect_stdout(io.StringIO()) as out:
        study.main(list(map(str, args)))
    return out.getvalue()


class StudentFlightTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = {"two": b"private-b", "one": b"private-a"}
        cls.maps = {(s, n): flight._cable(_launch(s, n)) for s in flight.SEEDS for n in flight.SENSORS}
        clear, contact = _row(), _row(249)
        cls.tasks = []

        def batch(task):
            raw, n, delay, seeds = task
            cls.tasks.append(task)
            reward = 0.5 if raw == cls.weights["one"] else -0.5
            rows = [dict(contact if delay else clear, seed=s, delay_ms=delay, reward=reward) for s in seeds]
            return [cls.maps[s, n] for s in seeds], rows

        with (
            patch.object(study, "_batch", batch),
            patch.object(study, "ProcessPoolExecutor") as pool,
        ):
            pool.return_value.__enter__.return_value.map.side_effect = map
            cls.doc = study._collect(cls.weights, 3)
            pool.assert_called_once_with(max_workers=3)

    def test_worker_uses_frozen_bytes_and_ordinary_public_launches(self):
        from lab.continual.loop import hover_check, motor_diversity, policy

        seeds = flight.SEEDS[:8]
        for n, delay in product(flight.SENSORS, flight.DELAYS):
            with (
                patch.object(policy, "load", return_value=(object(), {})) as load,
                patch.object(motor_diversity, "_Launch", side_effect=_launch),
                patch.object(hover_check, "_run") as run,
                patch.object(flight, "_measure", side_effect=lambda b, s, d: (s, d)),
            ):
                cables, rows = study._batch((b"portable", n, delay, seeds))
                self.assertEqual(load.call_args.args[0].getvalue(), b"portable")
                net, bodies, *args = run.call_args.args
                self.assertIs(net, load.return_value[0])
                self.assertEqual(len(bodies), 8)
                self.assertEqual(args, [seeds, delay, 500])
                self.assertEqual(cables, [self.maps[s, n] for s in seeds])
                self.assertEqual(rows, [(s, delay) for s in seeds])

    def test_matched_chunks_and_first_flight_counts(self):
        chunks = [flight.SEEDS[i : i + 8] for i in range(0, 32, 8)]
        self.assertEqual(
            self.tasks,
            list(product((b"private-a", b"private-b"), (38, 12), (0, 40), chunks)),
        )
        with patch.object(flight, "validate") as original:
            data = study.summary(self.doc)
            original.assert_not_called()
        self.assertNotIn("controls", data)
        self.assertEqual(data["starts"]["uniform"], [2525000, 2525001, 2525031])
        cells = {(r["name"], r["sensors"], r["delay_ms"], r["wiring"]): r for r in data["cells"]}
        self.assertEqual(len(cells), 2 * 2 * 3 * 3)
        self.assertEqual(cells["one", 38, 0, "uniform"]["visits"], 3)
        self.assertEqual(cells["one", 38, 40, "mixed"]["visits"], 29)
        self.assertEqual(cells["two", 12, 40, "all"]["clear_5s"], 0)
        both = cells["two", 12, "both", "all"]
        self.assertEqual([both[k] for k in study.FIELDS[:4]], [32] * 4)
        self.assertEqual(both["stable_s"], (20 + 249 / 50) / 2)
        self.assertAlmostEqual(both["held_s"], both["stable_s"] - 1)
        self.assertEqual(both["reward"], -0.5)

    def test_reject_changed_protocol_identity_cables_and_rows(self):
        doc, trial = self.doc, self.doc["trials"][0]
        p, rows = doc["protocol"], trial["rows"]
        for bad in (
            dict(doc, protocol=dict(p, batch=16)),
            dict(doc, protocol=dict(p, sha256=dict(p["sha256"], one="0" * 64))),
            dict(doc, protocol=dict(p, sha256={"../private": "a" * 64})),
            dict(doc, cables=doc["cables"][::-1]),
            dict(doc, trials=doc["trials"][:-1]),
            dict(doc, trials=doc["trials"][::-1]),
        ):
            with self.assertRaises(ValueError):
                study._validate(bad)
        for change in (
            {"sha256": study._sha(b"wrong")},
            {"name": "two"},
            {"delay_ms": False},
            {"sensors": 38.0},
            {"rows": rows[:-1]},
            {"rows": rows[::-1]},
            {"rows": [dict(rows[0], stable_s=19.99), *rows[1:]]},
            {"rows": [dict(rows[0], clear_2s=False), *rows[1:]]},
            {"path": "/private"},
        ):
            with self.assertRaises(ValueError):
                study._validate(dict(doc, trials=[trial | change, *doc["trials"][1:]]))

    def test_cli_portable_exact_replay_and_sha_before_launch(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "_collect", return_value=self.doc) as collect,
        ):
            out = Path(tmp) / "panel.json.gz"
            paths = {k: Path(tmp) / f"private-{k}.npz" for k in self.weights}
            for k, path in paths.items():
                path.write_bytes(self.weights[k])
            args = [
                "--weight",
                f"two={paths['two']}",
                "--weight",
                f"one={paths['one']}",
            ]
            table = _cli(out, *args, "--jobs", "2")
            self.assertIn("Clear 5 / 20", table)
            collect.assert_called_once_with(self.weights, 2)
            raw = gzip.decompress(out.read_bytes())
            self.assertNotIn(b"private", raw)
            self.assertNotIn(tmp.encode(), raw)
            with self.assertRaises(FileExistsError):
                _cli(out, *args)
            self.assertEqual(table, _cli(out, "--verify", *args))
            self.assertEqual(table, _cli(out, "--replay", *args[2:], *args[:2]))
            self.assertEqual(collect.call_count, 2)
            paths["one"].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                _cli(out, "--replay", *args)
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                _cli(out, "--verify", *args[:2])
            for path in paths.values():
                path.unlink()
            self.assertEqual(json.loads(_cli(out, "--json"))["weights"], study._digests(self.weights))
            self.assertEqual(collect.call_count, 2)
            collect.return_value = dict(self.doc, trials=[])
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                study.replay(out, self.weights)
            archive = json.loads(raw)
            archive["panel"]["trials"][0]["rows"][0]["reward"] = 0.0
            out.write_bytes(gzip.compress(study._json(archive)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.validate(out)
            out.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "archive"):
                study.validate(out)

    def test_explicit_original_comparison_pairs_each_fit_with_the_same_launch(self):
        trials = []
        for name in flight.CASES:
            source = "one" if name in flight.ORIGINAL[:4] else "two"
            for t in self.doc["trials"]:
                if t["name"] == source:
                    trials.append(
                        {
                            "name": name,
                            "sensors": t["sensors"],
                            "delay_ms": t["delay_ms"],
                            "rows": t["rows"],
                        }
                    )
        ref = dict(self.doc, protocol=flight._protocol(), trials=trials)
        with (
            TemporaryDirectory() as tmp,
            patch.object(flight, "_weights") as checkpoint,
        ):
            path = Path(tmp) / flight.FILE
            path.write_bytes(gzip.compress(study._json({"panel": ref, "sha256": study._sha(study._json(ref))})))
            data = study.summary(self.doc, path)
            self.assertEqual(checkpoint.call_count, len(flight.CASES))
            self.assertIn("Student minus control", study.results(data))
            pairs = {(r["name"], r["sensors"], r["control"]): r for r in data["paired"]}
            self.assertEqual(pairs["one", 38, "original"]["reward"], 0.5)
            self.assertEqual(pairs["two", 12, "original"]["clear"], 0.0)
            self.assertEqual(pairs["one", 12, flight.CONTROLS[0]]["reward"], 1.0)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                study.summary(self.doc, tmp)

    def test_bad_arguments_rejected_before_io(self):
        for args in (
            ("--weight", "one=a", "--weight", "one=b"),
            ("--weight", "private/path=a"),
            ("--weight", "bad"),
            ("--jobs", "0"),
            ("--replay",),
            ("--verify",),
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                _cli("missing", *args)
