"""Small public generated flights and hand-checked recovery traces."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab.continual.loop import change_flight as change
from lab.continual.loop import cold_scan


class ChangeFlight(unittest.TestCase):
    def test_paired_counts_downtime_and_recovery_boundaries(self):
        meta = dict(
            change.PROTOCOL,
            seed=6015301,
            batch=4,
            seconds=5,
            at=25,
            channels=[12],
            modes=["steady", "single"],
            models=["test"],
            weights=["0" * 64],
            device="cpu",
            pack=1,
            torch="test",
        )
        trace = np.ones((1, 1, 2, 4, 250), dtype=np.uint8)
        archive = {
            "panel": np.array(json.dumps(meta)),
            "ports": change._ports(meta["seed"], 4),
            "trace": trace,
            "lag": np.array([True, False, False, False]),
        }
        # One prior contact excludes both sides even after a successful relaunch.
        trace[0, 0, :, 3, 10:60] = 2
        trace[0, 0, :, 3, 60] = 3
        single = trace[0, 0, 1]
        single[0, 52] = 0  # one lost tick, then a 50-tick recovery
        single[1, 50:100] = 2
        single[1, 100] = 3  # successful recovery only after relaunch
        single[2, 99:] = 0  # 49 ticks do not count as a hold
        row, direct, delayed = change.summary(archive)
        self.assertEqual((row["launches"], row["survived"], direct["survived"], delayed["survived"]), (4, 3, 2, 1))
        s = row["single"]
        self.assertEqual((s["prior_lost"], s["prior_regained"], s["late_hold"], s["regain_s"]), (3, 1, 1, 1.06))
        self.assertEqual((s["added"], s["avoided"], s["relaunch_hold"], s["relaunch_hold_s"]), (1, 0, 1, 2.02))
        self.assertEqual((s["lost_hold"], s["final_hold"]), (2, 1))
        for tick, life in ((10, 0), (50, 0), (100, 1)):
            with self.subTest(tick=tick), self.assertRaises(ValueError):
                bad = trace.copy()
                bad[0, 0, 1, life, tick] = 0
                change.validate(dict(archive, trace=bad))
        empty, _ = change._row(single[:0], None, 50)
        self.assertIsNone(empty["stable_s"])

    @unittest.skipUnless(find_spec("torch"), "Simulation requires torch")
    def test_matches_cold_scan_and_preserves_queued_signal(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.cold_lesson import ColdLesson
        from lab.continual.loop.pulse import Packed

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(6015302)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tiny.npz"
        arrays = {k: v.numpy() for k, v in Loop(8).state_dict().items()}
        np.savez(path, **arrays, meta=json.dumps({"recipe": {"width": 8}}))
        seed, batch, at = 6015303, 3, 25
        sent = []
        step = ColdLesson.step

        def watch(env, state, u, t):
            if t == at:
                sent.append((state[7].clone(), u.clone()))
            return step(env, state, u, t)

        rng = torch.random.get_rng_state()
        with patch.object(ColdLesson, "step", watch):
            data = change.score({"tiny": path}, seed=seed, batch=batch, at=at, seconds=3, channels=(12, 38), pair=True)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(change.validate(data)["pack"], 1)
        net = Packed([cold_scan._loop(path)]).eval()
        for j, width in enumerate((12, 38)):
            with torch.inference_mode():
                ref, _ = cold_scan._measure(net, seed, batch, 75, width, False, "cpu")
            y = data["trace"][0, j, 0]
            live = ~np.maximum.accumulate(y == 2, axis=1)
            stable = ((y == 1) & live)[:, 50:]
            np.testing.assert_array_equal(live.sum(1), ref[0, :, 1])
            np.testing.assert_array_equal(stable.sum(1), ref[0, :, 2])
            queued, steady = sent[3 * j]
            for k, (old, new) in enumerate(sent[3 * j : 3 * j + 3]):
                self.assertTrue(torch.equal(old, queued))
                sign = torch.ones_like(steady).scatter_(1, torch.from_numpy(data["ports"][:, :k]), -1)
                self.assertTrue(torch.equal(new, steady * sign))


if __name__ == "__main__":
    unittest.main()
