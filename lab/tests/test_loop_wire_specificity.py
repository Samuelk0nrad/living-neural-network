"""Small public fixtures for wire, donor, survival, eligibility and replay checks."""

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import history_switch as hs
from lab.continual.loop import wire_specificity as ws


def _header(case, base, version):
    digest = hashlib.sha256(b"".join(base[k].tobytes() for k in ("port", "lag", "flip"))).hexdigest()
    case.enterContext(patch.object(hs, "WIRING", digest))
    base["panel"] = hs._header(version)
    hs.validate(base)


def _example(case):
    case.enterContext(patch.object(hs, "SEEDS", hs.SEEDS[:1]))
    case.enterContext(patch.object(hs, "BATCH", 4))
    n = hs.BATCH
    ports = hs.change._ports(hs.SEEDS[0], n).astype(np.int8)
    shape = n, 2, len(hs.MARKS), 2, 2, 2
    anchors = np.empty((1, len(hs.MARKS), 2, 2, 32), np.uint8)
    anchors[:, :, 0] = 1
    anchors[:, :, 1] = 2
    sources = np.empty((1, *shape[2:], 2, 32), np.uint8)
    sources[..., 0, :] = anchors[:, :, :, None, None, 0, :]
    sources[..., 1, :] = anchors[:, :, None, :, None, 1, :]
    base = {
        "port": ports[:, 0],
        "lag": np.array([False, True, False, False]),
        "flip": -np.ones((n, 4), np.int8),
        "natural": np.ones((n, 2, 2, 400), np.uint8),
        "branch": np.ones((*shape, 50), np.uint8),
        "issued": np.zeros((*shape, 4), np.float32),
        "anchors": anchors,
        "sources": sources,
    }
    # Exclude one launch on both fits. Give only the first fit a benefit on the changed body.
    base["natural"][0, 1, :, 10:60] = 2
    base["natural"][0, 1, :, 60] = 3
    base["branch"][:, 0, 1, ws.A, ws.S, ws.A, -10:] = 0
    base["branch"][1, 0, 1, ws.A, ws.S, ws.A, -10:] = 2
    # The second fit has a positive match score solely from a loss on steady flight.
    base["branch"][:, 1, 1, ws.S, ws.A, ws.S, -20:] = 0
    for i, p in enumerate(ports[:, 0]):
        base["issued"][i, 0, 1, ws.A, ws.A, :, p] = -0.75
    base["sent"] = base["issued"].copy()
    base["sent"][..., 1, :] *= -1
    _header(case, base, "test")
    shape = n, 2, len(ws.ARMS)
    data = {
        "panel": ws._header(base),
        "port_b": ports[:, 1],
        "natural_b": np.ones((n, 2, 24), np.uint8),
        "donor_b": np.full((1, 2, 32), 3, np.uint8),
        "frozen": np.full((1, 32), 4, np.uint8),
        "sources": np.empty((1, len(ws.ARMS), 2, 32), np.uint8),
        "branch": np.ones((*shape, 50), np.uint8),
        "issued": np.zeros((*shape, 4), np.float32),
        "sent": np.zeros((*shape, 4), np.float32),
    }
    # A contact only on B excludes one additional launch at the second wire comparison.
    data["natural_b"][2, 1, -1] = 2
    for i, (k, r, d, f) in enumerate(ws.ARMS):
        data["sources"][:, i, 0] = r + 1
        data["sources"][:, i, 1] = d + 1
        cost = {(ws.B, ws.A): 20, (ws.A, ws.B): 10, (ws.S, ws.B): 5}.get((d, f))
        if cost:
            data["branch"][:, 0, i, -cost:] = 0
    return base, data


class WireSpecificity(unittest.TestCase):
    def setUp(self):
        self.base, self.data = _example(self)

    def test_paired_effects_and_false_positives(self):
        report = ws.summary(self.data, self.base)
        self.assertEqual(report["survival"]["all"]["paired_by_ms"][0], 3)
        first, second = [m["by_delay"]["all"] for m in report["marks"]]
        actual = first["changed_recipient"]
        rev, std = hs.MODELS
        self.assertEqual(actual["eligible"], 3)
        self.assertEqual(actual["changed_gain_ms"][rev]["mean"], 200)
        self.assertEqual(actual["changed_gain_ms"]["paired_gap"]["per_launch"], 150)
        self.assertEqual(actual["match_ms"][std]["mean"], 100)
        self.assertEqual(actual["checks"][std]["positive_match_without_gain"], 3)
        self.assertEqual(actual["checks"][rev]["survive_steady_donor"], 2)
        self.assertAlmostEqual(actual["survival_gain_pp"][rev]["mean"], 100 / 3)
        delay = report["marks"][0]["by_delay"]["40ms"]["changed_recipient"]
        self.assertEqual(delay["survival_gain_pp"][rev]["low"], 100)
        self.assertEqual(first["first_command"]["natural"][rev]["mean"], 0.75)
        wires = first["steady_recipient"]
        self.assertEqual(wires["vs_wrong_ms"][rev]["mean"], 300)
        self.assertEqual(wires["vs_steady_ms"][rev]["mean"], 50)
        self.assertEqual(wires["eligible"], 3)
        self.assertEqual(second["steady_recipient"]["eligible"], 2)
        self.assertEqual(second["changed_recipient"]["eligible"], 3)
        self.assertEqual(second["changed_recipient"]["frozen_match_ms"][rev]["mean"], 0)

    def test_offline_round_trip_and_empty_delay_stratum(self):
        self.base["natural"][1, 0, :, 10:60] = 2
        self.base["natural"][1, 0, :, 60] = 3
        self.data["panel"] = ws._header(self.base)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "supplement.npz"
        np.savez_compressed(path, **self.data)
        loaded = ws.read(path, self.base)
        hs._compare(self.data, loaded)
        report = ws.summary(loaded, self.base)
        json.dumps(report, allow_nan=False)
        row = report["marks"][0]["by_delay"]["40ms"]["changed_recipient"]
        self.assertEqual(row["eligible"], 0)
        self.assertIsNone(row["changed_gain_ms"]["paired_gap"])
        # A plausible altered endpoint passes structural checks. Replay still catches it.
        loaded["branch"][0, 0, 0, -1] = 1
        ws.validate(loaded, self.base)
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            hs._compare(self.data, loaded)

    def test_rejects_bad_wiring_sources_commands_and_ticks(self):
        for key, index, value, reason in (
            ("port_b", 0, self.base["port"][0], "wiring"),
            ("donor_b", (0, 0, 0), 9, "donor boundary"),
            ("frozen", (0, 0), 9, "donor boundary"),
            ("sources", (0, 0, 0, 0), 2, "recipient boundary"),
            ("sources", (0, 0, 1, 0), 2, "donor boundary"),
            ("issued", (0, 0, 0, 0), np.nan, "command"),
            ("issued", (0, 0, 0, 0), 0.5, "intervention"),
            ("issued", (0, 0, 1, 0), 0.5, "future leaked"),
            ("sent", (0, 0, 0, 0), 0.5, "intervention"),
            ("natural_b", (1, 0, 0), 0, "initial queue"),
            ("branch", (1, 0, 2, 0), 0, "future queue"),
            ("branch", (0, 0, 0, 3), 9, "tick code"),
            ("branch", (0, 0, 0, 3), 2, "downtime"),
        ):
            with self.subTest(key=key, reason=reason), self.assertRaisesRegex(ValueError, reason):
                bad = self.data[key].copy()
                bad[index] = value
                ws.validate({**self.data, key: bad}, self.base)

    def test_bound_to_exact_history_panel(self):
        with self.assertRaisesRegex(ValueError, "inventory"):
            ws.validate(dict(self.data, extra=np.array(1)), self.base)
        with self.assertRaisesRegex(ValueError, "axes"):
            ws.validate(dict(self.data, issued=self.data["issued"].astype(float)), self.base)
        self.base["branch"][0, 0, 1, 0, 1, 0, -1] = 0
        hs.validate(self.base)
        with self.assertRaisesRegex(ValueError, "protocol or history"):
            ws.validate(self.data, self.base)


@unittest.skipUnless(find_spec("torch"), "Simulation requires torch")
class WireSimulation(unittest.TestCase):
    def test_measure_and_offline_cli(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.pulse import Packed

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(torch.inference_mode())
        torch.random.default_generator.manual_seed(6017800)
        for key, value in (("SEEDS", hs.SEEDS[:1]), ("BATCH", 6), ("AT", 25), ("STEPS", 75)):
            self.enterContext(patch.object(hs, key, value))
        models = [Loop(8), Loop(8)]
        base = hs._batch(Packed(models).eval(), hs.SEEDS[0])
        _header(self, base, str(torch.__version__))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        history, out = folder / "history.npz", folder / "supplement.npz"
        np.savez_compressed(history, **base)
        self.enterContext(patch.object(hs, "_paths", return_value=hs.MODELS))
        self.enterContext(patch.object(hs.cold_scan, "_loop", side_effect=models))
        args = ["wire_specificity", "--history", str(history), "--out", str(out)]
        with patch("sys.argv", [*args, "--measure"]), redirect_stdout(StringIO()) as measured:
            ws.main()
        with patch("sys.argv", args), redirect_stdout(StringIO()) as offline:
            ws.main()
        self.assertEqual(json.loads(measured.getvalue()), json.loads(offline.getvalue()))
        self.assertEqual(json.loads(offline.getvalue())["launches"], 6)


if __name__ == "__main__":
    unittest.main()
