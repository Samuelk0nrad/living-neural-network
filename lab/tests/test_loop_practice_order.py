"""Pairing, optimizer continuity and held-out worlds in the order diagnostic."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, coverage, lifetime
from lab.continual.loop import practice_order as p


def fixture():
    axes = (len(p.FITS), len(p.STARTS), 2, 3)
    scores = np.zeros((*axes, len(p.RIG), p.ROWS), np.float32)
    states = np.full(axes, "f" * 64)
    for j in range(len(p.STARTS)):
        scores[:, j, :, 0] = j / 16
        scores[:, j, 0, 1] = (j + 2) / 16
        scores[:, j, 0, 2] = (j + 1) / 16
        scores[:, j, 1, 1] = (j - 1) / 16
        scores[:, j, 1, 2] = (j + 3) / 16
    scores[..., ~p.RIG, :] *= -0.5
    return scores, states


class Design(TestCase):
    def test_schedule_and_held_out_draws(self):
        meta = p.metadata()
        self.assertEqual(len(meta["probe_seeds"]), 4)
        used = set()
        for i in coverage.FITS:
            base = 100000 * coverage.schedule("lag", i).stream
            used.update((base + j) % 2**32 for j in range(4096))
        for i in lifetime.FITS:
            base = 100000 * lifetime.schedule("varied", i).stream
            used.update((base + j + k) % 2**32 for j in range(lifetime.UPDATES) for k in (0, 50000, 70000))
        probes = np.asarray(meta["probe_seeds"]).ravel() % 2**32
        self.assertEqual(len(set(probes)), len(probes))
        self.assertFalse(used.intersection(probes))
        for j, (normal, reverse) in zip(p.STARTS, meta["draws"], strict=True):
            self.assertEqual(normal, tuple(range(j, j + 8)))
            self.assertEqual(reverse, normal[4:] + normal[:4])
        self.assertLess(meta["rates"][0] - meta["rates"][-1], 0.000002)
        self.assertTrue(np.all(np.diff(meta["rates"]) < 0))
        with self.assertRaises(ValueError):
            p.draws(4, "ordinary-first")

    def test_masks_and_conditional_differences(self):
        scores, states = fixture()
        p.check(scores, states)
        summary = p.summary(scores)
        self.assertEqual(summary["rig"]["rig_first"]["mean"], 2 / 16)
        self.assertEqual(summary["rig"]["ordinary_first"]["mean"], -1 / 16)
        self.assertEqual(summary["rig"]["ordinary_after_rig"]["mean"], -1 / 16)
        self.assertEqual(summary["rig"]["rig_after_ordinary"]["mean"], 4 / 16)
        self.assertEqual(summary["rig"]["order"]["mean"], -2 / 16)
        self.assertEqual(summary["ordinary"]["order"]["mean"], 1 / 16)
        self.assertEqual(summary["ordinary"]["order"]["up"], 4)
        self.assertEqual(summary["rig"]["paired"], {"gained": 16, "reduced": 16, "erased": 0})
        self.assertEqual(summary["ordinary"]["paired"], {"gained": 16, "reduced": 16, "erased": 16})
        self.assertIn("0.062500", p.results(summary))
        self.assertEqual(p.results(summary), p.results(dict(reversed(summary.items()))))
        scores[0, 0, 0, 1, p.RIG] = 0
        self.assertEqual(p.summary(scores)["rig"]["paired"], {"gained": 15, "reduced": 15, "erased": 0})

    def test_separates_first_update_from_all_later_forks(self):
        scores, _ = fixture()
        scores[:, 0, 0, 1, ~p.RIG] -= 0.125
        x = p.summary(scores)["ordinary"]["rig_first"]
        self.assertAlmostEqual(x["by_start"][0], x["later_mean"] - 0.125)
        self.assertAlmostEqual(x["later_sd"], 0.0)
        self.assertAlmostEqual(x["mean"], x["later_mean"] - 0.125 / 4)

    def test_archive_rejects_mismatched_drivers_and_broken_branches(self):
        scores, states = fixture()
        data = {**p.metadata(), "scores": scores, "states": states}
        with TemporaryDirectory() as d:
            file = Path(d) / "probe.npz"
            archive.output(file, **data)
            np.testing.assert_array_equal(p.read(file)[0], scores)
            for name, index, value in (
                ("parents", 0, "0" * 64),
                ("recipes", 1, "other"),
                ("draws", (1, 0, 1), 40),
                ("probe_seeds", (0, 0), 77),
                ("scores", (0, 1, 0, 0, 0, 0), np.nan),
                ("scores", (0, 1, 0, 2, 0, 0), 0.11),
                ("states", (0, 0, 1, 0), "0" * 64),
                ("states", (0, 0, 0, 1), "x" * 64),
            ):
                with self.subTest(key=name):
                    changed = np.array(data[name], copy=True)
                    changed[index] = value
                    archive.output(file, **{**data, name: changed})
                    with self.assertRaises(ValueError):
                        p.read(file)


@skipUnless(find_spec("torch"), "Training environment required")
class TinyReplay(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(p, "ROWS", 3))
        self.enterContext(patch.object(p, "PROBE_STREAM", 1788224))
        self.cfg = replace(coverage.schedule("lag", 1240), stream=1765137, batch=3, steps=8)

    def test_collection_replays_scores_and_moments_and_keeps_smoke_separate(self):
        scores, states = (a[0, :1].copy() for a in fixture())
        self.enterContext(patch("torch.set_num_threads"))
        self.enterContext(patch("torch.set_flush_denormal"))
        self.enterContext(patch.object(p, "run", return_value=(scores, states)))
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            file = Path(d) / "probe.npz"
            with self.assertRaises(ValueError):
                p.collect(smoke=True)
            p.collect(file, smoke=True)
            with self.assertRaises(FileExistsError):
                p.collect(file, smoke=True)
            with self.assertRaises(ValueError):
                p.read(file)
            p.collect(file, smoke=True, replay=True)
            states[0, 0, 1] = "1" * 64
            with self.assertRaises(AssertionError):
                p.collect(file, smoke=True, replay=True)
            states[0, 0, 1] = "f" * 64
            scores[0, 0, 1, 0, 0] += 0.1
            with self.assertRaises(AssertionError):
                p.collect(file, smoke=True, replay=True)

    def test_normal_branch_matches_training_including_moments_across_both_layout_groups(self):
        import torch

        from lab.continual.loop import train

        cfg = self.cfg
        scores, states = p.run(cfg, (0, 8))
        np.testing.assert_array_equal(scores[0, 0, 2], scores[1, 1, 0])
        self.assertEqual(states[0, 0, 2], states[1, 1, 0])
        self.assertNotEqual(states[1, 0, 2], states[1, 1, 2])
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            net, _ = train.fit(
                cfg,
                Path(d),
                device="cpu",
                graph=False,
                initial=coverage.path("parent", 1240),
                stop=16,
                report=8,
                record_clipping=True,
                resume=True,
                coverage=coverage.setting("lag"),
            )
            state = torch.load(Path(d) / "progress.pt", map_location="cpu", weights_only=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, fused=False)
        optimizer.load_state_dict(state["optimizer"])
        self.assertEqual(p.fingerprint(net, optimizer), states[1, 0, 2])
        np.testing.assert_array_equal(p.probe(net, cfg), scores[1, 0, 2])

    def test_reversal_changes_layout_order_preserves_optimizer_and_leaves_probe_rng_untouched(self):
        import torch

        from lab.continual.loop.rigs import Windows

        net, optimizer = p.initialize(self.cfg)
        p.branch(net, optimizer, self.cfg, 0, p.ORDERS[0])
        before = p.fingerprint(net, optimizer)
        clone, copied = deepcopy((net, optimizer))
        self.assertEqual(before, p.fingerprint(clone, copied))
        rng = torch.get_rng_state()
        first = p.probe(net, self.cfg)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        seen = []
        original = Windows.__call__

        def watch(batch, j):
            seen.append((j, batch.cfg.sensors, batch.cfg.motors))
            return original(batch, j)

        with patch.object(Windows, "__call__", watch):
            p.branch(clone, copied, self.cfg, 8, p.ORDERS[1])
        self.assertEqual(seen, [(j, *self.cfg.shapes()[j]) for j in (12, 13, 14, 15, 8, 9, 10, 11)])
        self.assertEqual(before, p.fingerprint(net, optimizer))
        self.assertTrue(all(v["step"].item() == 16 for v in copied.state.values()))
        self.assertEqual(copied.param_groups[0]["lr"], p.rate(self.cfg, 15))
        np.testing.assert_array_equal(first, p.probe(net, self.cfg))
