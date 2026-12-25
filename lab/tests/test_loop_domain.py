"""Distinguish learning on the training distribution from transfer to new simulators."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from lab.continual.loop import domain, effects


class Registry(TestCase):
    def test_registered_comparisons_and_horizons(self):
        from lab.continual.loop import development, joint

        self.assertEqual(len(domain.PILOTS), len(set(domain.PILOTS)))
        self.assertEqual(domain.PILOTS[0], "w3072")
        self.assertEqual(domain.CHECKS[-1], 56)
        self.assertEqual(len(domain.STARTS) * domain.CFG.batch * len(domain.CHECKS), 3072)
        for key in ("credit", "order"):
            trial = development.plan()[key]
            self.assertTrue(set(trial.models).issubset(domain.PILOTS))
            self.assertEqual(trial.program, "joint")
        for table in (joint.MEMORY, joint.ORDER):
            for name, mode in table.items():
                if name != "w":
                    effects.schedule(mode).shapes()


@skipUnless(find_spec("torch"), "Practice worlds need PyTorch")
class RealVisits(TestCase):
    def test_actor_packets_and_rewards_independent_of_reader(self):
        import torch

        from lab.continual.loop import interference, online, train
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.practice import Practice

        def schedule(clock):
            return replace(effects.schedule(clock), width=12, steps=16, batch=6, layouts="4x2")

        with (
            TemporaryDirectory() as folder,
            patch.multiple(domain, LAYOUTS=((4, 2),), STARTS=(73463,), CHECKS=(0, 8), CFG=schedule("later_effect")),
        ):
            paths = {}
            torch.manual_seed(666)
            for name, clock in (("w3072", "later_effect"), ("test", "history_joint_amplify")):
                path = Path(folder) / f"{name}.npz"
                net = Loop(12, change=40, attention=True)
                train.save(path, net, schedule(clock), 1, [])
                paths[name] = path

            from concurrent.futures import ThreadPoolExecutor

            # Use a single in-process worker so patched constants and CPU RNG agree.
            with patch.object(domain, "ProcessPoolExecutor", ThreadPoolExecutor):
                data = domain.collect(paths, 1, domain.STARTS)
            rows = domain.summary(data, paths, domain.STARTS)
            self.assertEqual(rows["w3072"]["own"], rows["w3072"]["common"])
            self.assertEqual(rows["test"]["common"]["reward"], rows["w3072"]["common"]["reward"])
            self.assertNotEqual(rows["test"]["own"]["reward"], rows["w3072"]["own"]["reward"])
            self.assertFalse(np.array_equal(data["forecast"][1, 0], data["forecast"][1, 1]))
            for name, clock in (("w3072", "later_effect"), ("test", "history_joint_amplify")):
                torch.manual_seed(domain.STARTS[0])
                # Network construction consumes random numbers. Seed the statement of the
                # reference tape separately from loading the network.
                reader = interference.network(paths[name])
                torch.manual_seed(domain.STARTS[0])
                env = Practice(6, 16, 4, 2, "cpu", variety=4, fast=1)
                with torch.no_grad():
                    _, stats = online.live(reader, env, schedule(clock))
                self.assertAlmostEqual(rows[name]["own"]["reward"], float(stats[0]), places=6)

            for field in ("seeds", "trace", "stationary", "reward", "sensor", "forecast"):
                bad = dict(data)
                bad[field] = data[field].copy()
                bad[field].flat[0] += 1
                with self.assertRaises((ValueError, AssertionError)):
                    domain.validate(bad, paths, domain.STARTS)
            with self.assertRaises(ValueError):
                domain.validate(data, dict(reversed(list(paths.items()))), domain.STARTS)
            with self.assertRaises(ValueError):
                domain.validate(data, paths, [123])
