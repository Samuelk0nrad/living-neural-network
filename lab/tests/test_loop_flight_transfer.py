"""Public cable checks and synthetic paired flights. No controller rollouts."""

import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.api import Port
from lab.continual.loop import flight_transfer as study
from lab.life import Wiring


def _launch(seed, sensors):
    """Recreate only the public plugs. Physical IDs detect both permutations and signs."""
    wiring = Wiring(seed, "#0")
    ports = [Port(k, "sensor", 3) for k in ("gyro", "level", "flow", "beacon")]
    ports.extend((Port("lidar", "sensor", 24, "image", (3, 8, 1)), Port("updown", "sensor", 2)))
    aliases = [wiring.outside(p).name for p in ports]
    order = np.random.default_rng([seed, 87]).permutation(38)
    rotor = Port("rotors", "actuator", 4)
    commands = {wiring.outside(rotor).name: np.random.default_rng([seed, 88]).permutation(4).argsort()}
    return SimpleNamespace(
        _wiring=wiring, _sensors=aliases, _order=order[order < sensors], _commands=commands, _actuators=[rotor]
    )


def _row(before=1000, *, unstable=()):
    steady = (0, 0, 1.5, 0, 0, 0.5, 1)
    moving = (0, 0, 1.5, 0, 0, 0.501, 1)
    body = SimpleNamespace(
        _wiring=SimpleNamespace(faults=0),
        before=[moving if i in unstable else steady for i in range(before)],
        crashes=int(before != 1000),
        rewards=[0.0] * 500,
    )
    return study._measure(body, study.SEEDS[0], 0)


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps = {(s, n): study._cable(_launch(s, n)) for s in study.SEEDS for n in study.SENSORS}
        clear, contact = _row(unstable=(60,)), _row(99)

        def batch(task):
            name, n, d, seeds = task
            rows = []
            for s in seeds:
                j = study.SEEDS.index(s)
                reward = j / 256 + d / 128
                if name in study.ORIGINAL:
                    reward += 1 / 8 if j < 16 else -1 / 8
                    reward += 1 / 16 if study.ORIGINAL.index(name) < 4 else -1 / 16
                    reward += 1 / 32 if d else -1 / 32
                    reward += 1 / 64 if n == 12 else 0
                elif name == study.DEMO:
                    reward -= 1 / 4
                rows.append(dict(clear if j < 16 else contact, seed=s, delay_ms=d, reward=reward))
            return [cls.maps[s, n] for s in seeds], rows

        with patch.object(study, "_batch", batch), patch.object(study, "ProcessPoolExecutor") as pool:
            pool.return_value.__enter__.return_value.map.side_effect = map
            cls.doc = study._collect(1)

    def test_signed_cable_matches_public_plugs(self):
        for s in study.SEEDS:
            full, short = self.maps[s, 38], self.maps[s, 12]
            self.assertEqual(short, dict(full, inputs=[k for k in full["inputs"] if abs(k) <= 12]))
            body = _launch(s, 38)
            for k, unit in enumerate(np.eye(4)):
                message = {alias: unit[order] for alias, order in body._commands.items()}
                applied = body._wiring.to_body(message, body._actuators)["rotors"]
                self.assertEqual(applied @ np.arange(1, 5), full["motors"][k])

    def test_contact_tick_excluded_even_at_horizon(self):
        for before in (0, 99, 100, 249, 250, 999, 1000):
            row = _row(before)
            study._check_row(row, study.SEEDS[0], 0)
            self.assertEqual(row["first_s"], min(before + 1, 1000) / 50)
            self.assertEqual(row["stable_s"], before / 50)
            self.assertEqual(row["held_2s"], min(50, max(0, before - 50)))
            for key, threshold in (("_2s", 100), ("_5s", 250), ("", 1000)):
                self.assertEqual(row["clear" + key], before >= threshold)
                self.assertEqual(row["sustained" + key], before >= threshold)
        row = _row(unstable=(50,))
        self.assertTrue(row["clear_2s"] and row["clear_5s"] and row["clear"])
        self.assertFalse(row["sustained_2s"] or row["sustained_5s"] or row["sustained"])
        self.assertEqual(row["stable_streak_s"], 949 / 50)
        self.assertEqual(row["score"], 949 / 950)

    def test_identity_order_and_tick_validation(self):
        doc = self.doc
        trial = doc["trials"][0]
        changed = (
            dict(doc, protocol=dict(doc["protocol"], batch=16)),
            dict(doc, protocol=dict(doc["protocol"], sha256={})),
            dict(doc, cables=doc["cables"][::-1]),
            dict(doc, trials=doc["trials"][:-1]),
            dict(doc, trials=doc["trials"][::-1]),
            dict(doc, trials=[dict(trial, sensors=12), *doc["trials"][1:]]),
            dict(doc, trials=[dict(trial, rows=trial["rows"][::-1]), *doc["trials"][1:]]),
        )
        for bad in changed:
            with self.assertRaises(ValueError):
                study._validate(bad)
        for k, v in (
            ("clear_2s", False),
            ("held_2s", 49.0),
            ("held_2s", 45),
            ("sustained_2s", True),
            ("score", 1.0),
            ("stable_s", 19.981),
            ("reward", float("nan")),
            ("delay_ms", False),
        ):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                study._check_row(trial["rows"][0] | {k: v}, study.SEEDS[0], 0)

    def test_pair_before_resampling_and_keep_axes_separate(self):
        report = study.summary(self.doc)
        self.assertEqual(report["starts"]["uniform"], [2525000, 2525001, 2525031])
        cell = report["cells"]["original"]["38"]
        self.assertEqual(cell["all"]["visits"], 8 * 2 * 32)
        self.assertEqual(cell["all"]["clear"], 256)
        self.assertEqual(cell["all"]["sustained"], 0)
        self.assertEqual(cell["wiring"]["uniform"]["visits"], 8 * 2 * 3)
        self.assertEqual(cell["delay"]["0"]["visits"], 8 * 32)
        paired = report["paired"]
        result = paired["38 | original − longer-1240-physics"]
        self.assertEqual(result["starts"]["reward"]["blocks"], [0.125] * 16 + [-0.125] * 16)
        self.assertEqual(result["fits"]["reward"]["blocks"], [0.0625] * 4 + [-0.0625] * 4)
        for axis in result.values():
            self.assertLess(axis["reward"]["low"], 0)
            self.assertGreater(axis["reward"]["high"], 0)
            self.assertEqual(axis["reward"]["gain"], 0)
            self.assertEqual(axis["clear_2s"]["gain"], 0)
        self.assertNotIn("fits", paired["38 | long_1241 − longer-1240-physics"])
        for axis in paired["original | 12 − 38"].values():
            self.assertEqual(axis["reward"]["low"], 1 / 64)
            self.assertEqual(axis["reward"]["high"], 1 / 64)
        self.assertIn("Hold 2 / 5 / 20", study.results(json.loads(json.dumps(report, allow_nan=False))))

    def test_cli_writes_and_replays_but_reads_offline_by_default(self):
        with TemporaryDirectory() as out, patch.object(study, "_collect", return_value=self.doc) as collect:
            with redirect_stdout(io.StringIO()) as write:
                study.main(["--out", out, "--write", "--jobs", "3"])
            collect.assert_called_once_with(3)
            with redirect_stdout(io.StringIO()) as offline:
                study.main(["--out", out, "--json"])
            self.assertEqual(json.loads(offline.getvalue())["sha256"], study._sha(study._json(self.doc)))
            collect.assert_called_once_with(3)
            with redirect_stdout(io.StringIO()) as replay:
                study.main(["--out", out, "--replay", "--jobs", "2"])
            collect.assert_called_with(2)
            self.assertEqual(write.getvalue(), replay.getvalue())

    def test_portable_archive_and_exact_replay(self):
        with TemporaryDirectory() as out, patch.object(study, "_collect", return_value=self.doc) as collect:
            written = study.write(out, 1)
            with self.assertRaises(FileExistsError):
                study.write(out, 1)
            self.assertEqual(study.validate(out), written)
            collect.assert_called_once_with(1)
            self.assertEqual(study.replay(out, 2), written)
            collect.return_value = dict(self.doc, cables=[])
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                study.replay(out, 1)
            path = Path(out) / study.FILE
            archive = json.loads(gzip.decompress(path.read_bytes()))
            archive["panel"]["trials"][0]["rows"][0]["reward"] = 0.1
            path.write_bytes(gzip.compress(study._json(archive)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.validate(out)
