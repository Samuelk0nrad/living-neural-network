"""An online refit may change learning rate and packet delivery only."""

from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import archive, cadence, capacity, policy, refit
from lab.tests.test_loop_ablation import weights


class Refit(TestCase):
    def test_only_declared_axes_change_across_all_blocks(self):
        for i in refit.FITS:
            old = capacity.schedule("expanded", i, "online")
            self.assertEqual(
                (old.clock, old.width, old.updates, old.lr, old.availability), ("online", 256, 12288, 0.0007, 0.8)
            )
            self.assertEqual(refit.study.initial(i), capacity.path("expanded", i, "goals"))
            for k in refit.ORIGINAL:
                self.assertEqual(refit.study.path(k, i), capacity.path(k, i, "online"))
                with self.assertRaises(ValueError):
                    refit.study.fit(k, i, resume=True)
            for k, lr, delivery in (
                ("expanded", 0.0007, 0.8),
                ("half", 0.00035, 0.8),
                ("reliable", 0.0007, 1),
                ("both", 0.00035, 1),
            ):
                cfg = refit.schedule(k, i)
                self.assertEqual(cfg, replace(old, lr=lr, availability=delivery))
                cfg.shapes()
        with self.assertRaises(ValueError):
            refit.schedule("both", 1249)

    def test_checks_reject_wrong_parent_or_step_or_treatment(self):
        cfg = refit.schedule("half", 1240)
        history = np.zeros((24, 7))
        history[:, 0] = np.arange(512, 12289, 512)
        src = {"sha256": "matched", "step": 32768, "seed": 1240}
        meta = {"history": history, "source": src, "recipe": asdict(cfg), "step": 12288}
        with patch.object(archive, "digest", return_value="matched"), patch.object(policy, "load") as load:
            load.return_value = weights(), meta
            refit.study.model("half", 1240)
            for v in (
                {"source": dict(src, seed=1241)},
                {"history": history[:-1]},
                {"step": 3072},
                {"recipe": asdict(refit.schedule("both", 1240))},
            ):
                load.return_value = weights(), {**meta, **v}
                with self.assertRaises(ValueError):
                    refit.study.model("half", 1240)

    def test_interaction_is_a_difference_of_paired_changes(self):
        rng = np.random.default_rng(1284)
        scores = {k: rng.uniform(-1, 1, 8) for k in refit.CASES}
        data = {k: {"requested": {"blocks": v}} for k, v in scores.items()}
        tests = refit.comparisons(data)
        self.assertEqual(set(tests), set(refit.TESTS))
        diff = scores["both"] - scores["reliable"] - scores["half"] + scores["expanded"]
        np.testing.assert_allclose(diff, tests["interaction"]["blocks"])
        np.testing.assert_allclose(scores["both"] - scores["longer"], tests["smaller"]["blocks"])

    def test_same_files_cannot_reuse_timing_visits(self):
        self.assertEqual([x for i in refit.FITS for x in refit.study.starts(i)], list(range(1180000, 1180064)))

        class Serial:
            map = staticmethod(map)

        with (
            TemporaryDirectory() as folder,
            patch.object(cadence, "ROOT", Path(folder) / "clock"),
            patch.object(refit.study, "root", Path(folder) / "refit"),
            patch.object(cadence, "WINDOWS", 4),
            patch.object(archive, "digest", return_value="matching"),
        ):
            key = ("longer", 1245)
            net = weights()
            trial = refit.study.trial(*key)
            ident = refit.study.identity(*key)
            cadence.collect(Serial(), net, trial, ident, resume=False, replay=False)
            with self.assertRaises(ValueError):
                cadence.read_trial(trial, cadence.identity(*key))
            row = refit.study.read(*key)
            expected = streaming_visit(net, key[1])
            np.testing.assert_array_equal(expected, row[0][0, 0, 0])
            rec = {k: cadence.describe([row] * 8)[0] for k in refit.CASES}
            text = refit.results({"records": rec, "tests": refit.comparisons(rec), "traded": dict.fromkeys(rec, 0.2)})
            self.assertIn("0 of 5", text)
            self.assertIn("20.0%", text)

    @skipUnless(find_spec("torch"), "Training environment required")
    def test_rate_leaves_first_trajectory_identical_and_delivery_preserves_draws(self):
        import torch

        from lab.continual.loop import train
        from lab.continual.loop.cell import Loop

        with TemporaryDirectory() as f:
            root = Path(f)
            initial = root / "initial.npz"
            torch.manual_seed(619)
            net = Loop(12, change=40, attention=True)
            train.save(initial, net, replace(capacity.schedule("expanded", 1240, "goals"), width=12), 32768, [])
            runs = {}
            for k in ("expanded", *refit.TRAIN):
                cfg = replace(refit.schedule(k, 1240), batch=16, layouts="4x2", steps=16, width=12, updates=1)
                dest = root / k
                train.fit(cfg, dest, device="cpu", graph=False, report=1, initial=initial)
                out, meta = policy.load(dest / "step-1.npz")
                runs[k] = out, meta["history"], torch.get_rng_state()
                self.assertEqual(meta["source"]["sha256"], archive.digest(initial))
                torch.testing.assert_close(runs["expanded"][2], runs[k][2], rtol=0, atol=0)
            for full, half in (("expanded", "half"), ("reliable", "both")):
                self.assertEqual(runs[full][1], runs[half][1])
                self.assertFalse(np.array_equal(runs[full][0].mix, runs[half][0].mix))
            self.assertNotEqual(runs["expanded"][1], runs["reliable"][1])


def streaming_visit(net, i):
    return cadence.streaming.rollout(net, archive.BODIES[0], refit.study.starts(i), archive.DELAYS[0], length=4)[0]
