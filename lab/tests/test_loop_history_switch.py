"""Offline crossover arithmetic, archive constraints and an optional tiny CPU replay."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import history_switch as hs


def _wiring(data):
    return hashlib.sha256(b"".join(data[k].tobytes() for k in ("port", "lag", "flip"))).hexdigest()


def _example():
    n = len(hs.SEEDS) * hs.BATCH
    shape = n, 2, len(hs.MARKS), 2, 2, 2
    # Give the selected port a negative original polarity to exercise sign normalization.
    port = np.arange(n, dtype=np.int8) % 4
    flip = np.ones((n, 4), np.int8)
    flip[np.arange(n), port] = -1
    issued = np.zeros((*shape, 4), np.float32)
    for i, p in enumerate(port):
        issued[i, 0, 1, :, 1, :, p] = -0.5
    sent = issued.copy()
    sent[..., 1, :] *= flip[:, None, None, None, None, :]
    natural = np.ones((n, 2, 2, 400), np.uint8)
    # A prior contact on one model excludes this launch from both models' contrasts.
    natural[0, 1, :, 10:60] = 2
    natural[0, 1, :, 60] = 3
    branch = np.ones((*shape, 50), np.uint8)
    # On model 0 only, the mismatched history loses either 400 or 200 ms.
    branch[:, 0, 1, :, 1, 0, -20:] = 0
    branch[:, 0, 1, :, 0, 1, -10:] = 0
    anchors = np.empty((len(hs.SEEDS), len(hs.MARKS), 2, 2, 32), np.uint8)
    anchors[:, :, 0] = 1
    anchors[:, :, 1] = 2
    sources = np.empty((len(hs.SEEDS), *shape[2:], 2, 32), np.uint8)
    sources[..., 0, :] = anchors[:, :, :, None, None, 0, :]
    sources[..., 1, :] = anchors[:, :, None, :, None, 1, :]
    return {
        "port": port,
        "flip": flip,
        "lag": port == 1,
        "natural": natural,
        "branch": branch,
        "issued": issued,
        "sent": sent,
        "anchors": anchors,
        "sources": sources,
    }


class HistorySwitch(unittest.TestCase):
    def setUp(self):
        self.data = _example()
        self.enterContext(patch.object(hs, "WIRING", _wiring(self.data)))
        self.data["panel"] = hs._header("test")

    def test_paired_contrast_and_archive_round_trip(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "panel.npz"
        np.savez_compressed(path, **self.data)
        loaded = hs.read(path)
        hs._compare(self.data, loaded)
        result = hs.summary(loaded)
        self.assertEqual((result["launches"], result["both_clear"]), (112, 111))
        self.assertEqual(result["natural"][hs.MODELS[0]]["single"]["late_hold"], 112)
        mark = result["marks"][1]
        self.assertEqual((mark["ms"], mark["paired"], mark["delayed"]), (240, 111, 28))
        for value in mark["paired_gap_s"].values():
            self.assertAlmostEqual(value, 0.3)
        for recipient in mark["models"][hs.MODELS[0]]["recipients"].values():
            self.assertAlmostEqual(recipient["single_effect_s"]["mean"], 0.2)
            self.assertAlmostEqual(recipient["steady_effect_s"]["mean"], -0.4)
            self.assertEqual(recipient["target_shift"], 0.5)
            self.assertEqual(recipient["other_shift"], 0)
            self.assertEqual(recipient["target_largest"], 111)
        # A plausible off-diagonal result passes structural checks. Replay still catches it.
        loaded["branch"][0, 0, 1, 0, 1, 0, -1] = 1
        hs.validate(loaded)
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            hs._compare(self.data, loaded)

    def test_empty_paired_sample(self):
        self.data["natural"][..., 10:60] = 2
        self.data["natural"][..., 60] = 3
        report = hs.summary(self.data)
        self.assertIsNone(report["marks"][0]["paired_gap_s"])
        self.assertIsNone(report["natural"][hs.MODELS[0]]["single"]["stable_s"])
        json.dumps(report, allow_nan=False)

    def test_rejects_bad_boundaries_wiring_and_ticks(self):
        for key, index, value, reason in (
            ("lag", 0, True, "wiring"),
            ("port", 0, 1, "wiring"),
            ("flip", (0, 0), 1, "wiring"),
            ("anchors", (0, 0, 1, 0, 0), 0, "recipient boundary"),
            ("sources", (0, 0, 1, 0, 0, 1, 0), 2, "donor boundary"),
            ("issued", (0, 0, 1, 0, 0, 0, 0), 0.25, "future sign"),
            ("issued", (0, 0, 1, 0, 0, 0, 0), np.nan, "command"),
            ("sent", (0, 0, 1, 0, 1, 1, 0), -0.5, "intervention"),
            ("natural", (0, 0, 0, 1), 0, "natural prefix"),
            ("natural", (1, 0, 1, 150), 0, "initial queue"),
            ("branch", (0, 0, 1, 0, 1, 1, 3), 9, "tick code"),
            ("branch", (1, 0, 1, 0, 1, 1, 0), 0, "future queue"),
            ("branch", (1, 0, 0, 0, 1, 1, 3), 0, "early delayed"),
            ("branch", (0, 0, 1, 0, 0, 0, 3), 0, "natural replay"),
            ("branch", (0, 0, 1, 0, 1, 1, 3), 2, "downtime"),
        ):
            with self.subTest(key=key, reason=reason), self.assertRaisesRegex(ValueError, reason):
                bad = self.data[key].copy()
                bad[index] = value
                hs.validate({**self.data, key: bad})

    def test_rejects_other_sources_or_protocols(self):
        data = self.data
        for key, value in (
            ("marks", [2, 6]),
            ("weights", hs.WEIGHTS[::-1]),
            ("seeds", hs.SEEDS[::-1]),
            ("at", 75.0),
            ("intervention", "swap commands"),
            ("torch", ""),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "protocol"):
                panel = dict(json.loads(str(data["panel"])), **{key: value})
                hs.validate(dict(data, panel=np.array(json.dumps(panel, sort_keys=True))))
        with self.assertRaisesRegex(ValueError, "inventory"):
            hs.validate(dict(data, extra=np.array(1)))
        with self.assertRaisesRegex(ValueError, "axes"):
            hs.validate(dict(data, natural=data["natural"].astype(float)))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / f"{hs.MODELS[0]}.npz").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            hs._paths(folder)


@unittest.skipUnless(find_spec("torch"), "Simulation requires torch")
class HistorySimulation(unittest.TestCase):
    def test_natural_arms_match_change_flight(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.pulse import Packed

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(torch.inference_mode())
        self.assertTrue(torch.is_inference_mode_enabled())
        torch.random.default_generator.manual_seed(6017098)
        self.enterContext(patch.object(hs, "BATCH", 6))
        self.enterContext(patch.object(hs, "AT", 25))
        self.enterContext(patch.object(hs, "STEPS", 75))
        self.enterContext(patch.object(hs, "SEEDS", hs.SEEDS[:1]))
        seed = hs.SEEDS[0]
        net = Packed([Loop(8), Loop(8)]).eval()
        data = hs._batch(net, seed)
        self.enterContext(patch.object(hs, "WIRING", _wiring(data)))
        data["panel"] = hs._header(str(torch.__version__))
        hs.validate(data)
        src = hs.cold_scan._make(seed, hs.BATCH, hs.STEPS, 12, "cpu")
        ports = hs.change._ports(seed, hs.BATCH)
        ref = hs.change._measure(net, src, hs.AT, ports, hs.MODES)
        np.testing.assert_array_equal(data["natural"], ref.transpose(2, 0, 1, 3))


if __name__ == "__main__":
    unittest.main()
